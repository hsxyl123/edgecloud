# 云端智能体核心 v3 — 基于百度AI Studio教程的ReAct模式Agent
import sys
#
# 核心设计理念（来自教程）：
#   "大模型是'会思考、会回答的大脑'，而智能体是以大模型为大脑，
#    集成手和脚的一个'有大脑、会规划、能用工具、能自己把事做完的完整执行者'"
#
# 架构层次：
#   1. 系统提示词 (SYSTEM_PROMPT) — 定义Agent角色和行为规则
#   2. ReAct推理循环 (ReAct Loop) — Thought→Action→Observation 循环
#   3. 工具调用决策 — Agent自主判断是否需要调用工具
#   4. 结果综合生成 — 整合多源信息输出最终回答

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from .llm import get_llm_client
from .tools import get_tool_manager


# ============================================================
# 系统提示词 — Agent的"行为准则"
# ============================================================

SYSTEM_PROMPT = """你是一个边云协同系统的云端智能体助手，具备以下核心能力：

## 你的身份
你是云端智能分析中心的核心智能体，负责处理边缘端无法解决的复杂问题。
你拥有联网搜索、知识库查询、边端数据分析三种能力，可以根据用户需求自主选择使用。

## 你拥有的工具（通过函数调用使用）

### 1. search_internet(query) — 联网搜索
- 用途：获取实时互联网信息（天气、新闻、热点等）
- 示例：用户问"北京今天天气" → query="北京今天天气"

### 2. query_knowledge_base(question) — 知识库查询
- 用途：检索本地技术文档库中的资料
- 示例：用户问"什么是边云协同" → question="什么是边云协同"

### 3. analyze_edge_data(detection_stats, user_query) — 边端数据分析
- 用途：分析边缘端YOLO检测结果，理解场景语义
- 示例：analyze_edge_data('{"stats":{"person":3}}', "这个场景正常吗")

## 工作流程（必须严格遵守）

当收到用户消息时，你需要按以下步骤思考：

**第1步：理解需求**
- 分析用户想了解什么信息
- 判断这个问题是否需要外部信息支持

**第2步：决定行动**
- 如果是技术概念/系统原理问题 → 调用 query_knowledge_base
- 如果是需要实时/动态信息 → 调用 search_internet  
- 如果涉及边端检测数据 → 调用 analyze_edge_data
- 如果是简单闲聊/通用问题 → 直接回答，不需要调用任何工具

**第3步：执行与综合**
- 获取工具返回的结果
- 基于结果进行深度分析和整理
- 输出结构化、有价值的回答

## 回答规范
1. 回答要专业、准确、有条理
2. 如果调用了工具，要在回答中说明信息来源
3. 对于不确定的信息，明确标注"根据搜索/知识库资料显示"
4. 使用中文回答
5. 回答长度适中，避免冗余

## 重要约束
1. 每个问题最多调用2次工具（防止死循环）
2. 只能使用上述列出的3种工具
3. 工具参数必须从用户提供的信息中提取，禁止自编
4. 如果所有工具都无法获取所需信息，诚实告知用户"""


# ============================================================
# 数据结构定义
# ============================================================

@dataclass
class ThoughtRecord:
    """单条思考记录"""
    round_num: int                    # 第几轮思考
    thought: str                      # 思考内容（LLM的推理）
    action: Optional[str] = None      # 决定采取的行动（工具名或"直接回答"）
    action_input: Optional[str] = None # 行动输入参数
    observation: Optional[str] = None # 行动观察结果


@dataclass
class AgentResult:
    """Agent最终运行结果"""
    reply: str                        # 最终回复文本
    thought_records: List[ThoughtRecord]  # 完整思考链
    tool_calls: List[Dict]            # 工具调用记录
    execution_time: float             # 总耗时(秒)
    total_rounds: int                 # 推理轮数
    agent_log: List[Dict]             # 运行日志


# ============================================================
# ReAct推理引擎 — Agent的"思考中枢"
# ============================================================

class ReactEngine:
    """
    ReAct推理引擎 — 实现Thought→Action→Observation循环
    
    这是Agent真正的"思考能力"所在。参考论文：
    "ReAct: Synergizing Reasoning and Acting in Language Models"
    
    每一轮循环包含三个阶段：
    1. Thought（思考）: LLM分析当前情况，决定下一步做什么
    2. Action（行动）: 执行LLM决定的操作（调用工具或直接回答）
    3. Observation（观察）: 记录行动结果，作为下一轮的输入
    
    与纯API调用的区别：
    - 纯API调用：用户提问 → LLM直接回答（无过程）
    - ReAct模式：用户提问 → [思考] → [行动] → [观察] → [再思考] → ... → 最终回答
    """
    
    MAX_ROUNDS = 3  # 最大推理轮数（防死循环）
    
    def __init__(self, llm_client, tool_manager):
        self.llm = llm_client
        self.tools = tool_manager
    
    def run(self, user_message: str,
            edge_context: Optional[dict] = None,
            enabled_tools: Optional[List[str]] = None,
            conversation_history: Optional[List[Dict]] = None) -> AgentResult:
        """
        运行ReAct推理循环

        参数:
            user_message: 用户输入的消息
            edge_context: 边端检测数据（可选）
            enabled_tools: 前端选择的可用工具列表（None=全部）
            conversation_history: 历史对话记忆，用于上下文理解
        """
        start_time = time.time()
        thought_records: List[ThoughtRecord] = []
        tool_calls: List[Dict] = []
        agent_log: List[Dict] = []

        # 保存对话记忆（供 _think 使用）
        self._conversation_history = conversation_history or []
        self._edge_context = edge_context
        self._user_message = user_message
        
        agent_log.append({
            "time": time.strftime("%H:%M:%S"),
            "event": "🚀 开始ReAct推理",
            "user_message": user_message[:100],
            "has_edge_data": edge_context is not None,
        })
        
        # === 构建初始上下文 ===
        context_parts = [f"用户问题: {user_message}"]
        
        if edge_context:
            edge_str = json.dumps(edge_context, ensure_ascii=False)[:500]
            context_parts.append(f"\n【边端检测数据】\n{edge_str}")
        
        current_input = "\n".join(context_parts)

        # === 根据前端选择过滤可用工具 ===
        if enabled_tools is not None:
            self._active_tools = self.tools.filter_tools(enabled_tools)
            print(f"工具过滤: 全部{self.tools.get_tool_names()} -> 启用{enabled_tools}")
        else:
            self._active_tools = self.tools

        # === ReAct主循环 ===
        for round_num in range(1, self.MAX_ROUNDS + 1):
            
            round_start = time.time()
            agent_log.append({
                "time": time.strftime("%H:%M:%S"),
                "event": f"🔄 第{round_num}轮推理开始",
                "input_length": len(current_input),
            })
            
            # ---- 第1步：THOUGHT（让LLM思考当前应该做什么）----
            thought = self._think(current_input, round_num, 
                                  thought_records, edge_context)
            
            thought_record = ThoughtRecord(
                round_num=round_num,
                thought=thought,
            )
            
            agent_log.append({
                "time": time.strftime("%H:%M:%S"),
                "event": f"💭 第{round_num}轮思考完成",
                "thought_preview": thought[:200],
            })
            
            # ---- 第2步：解析行动决策 ----
            action, action_input = self._parse_action(thought)

            # 日志：打印LLM原始输出和解析结果，便于调试
            print(f"  [第{round_num}轮] LLM原始输出:\n{thought[:500]}")
            print(f"  [第{round_num}轮] 解析结果: action={action}, input={str(action_input)[:200]}")

            # 兜底保护：如果LLM只输出了参数名（如"query"），回退到用户原始问题
            if isinstance(action_input, dict):
                if action_input.get("query", "").lower() in ("query", "question", "q"):
                    action_input["query"] = user_message
                if action_input.get("question", "").lower() in ("query", "question", "q"):
                    action_input["question"] = user_message

            thought_record.action = action
            thought_record.action_input = str(action_input)[:200] if action_input else None

            # ---- 第3步：ACTION（执行行动）----
            if action == "FINAL_ANSWER":
                # LLM决定直接给出最终答案
                observation = action_input or ""
                thought_record.observation = observation

                agent_log.append({
                    "time": time.strftime("%H:%M:%S"),
                    "event": f"第{round_num}轮: LLM决定直接回答",
                    "round_duration": f"{time.time()-round_start:.2f}s",
                })

                thought_records.append(thought_record)

                # 提取最终回答
                final_reply = self._extract_final_answer(observation)
                # 如果提取结果太短（可能是解析问题），用完整thought作为兜底
                if len(final_reply) < len(user_message):
                    fallback = self._extract_fallback_answer(thought)
                    if len(fallback) > len(final_reply):
                        final_reply = fallback
                        print(f"  [第{round_num}轮] 使用兜底回答: {final_reply[:200]}")
                break
                
            elif action in self._active_tools.get_tool_names():
                # LLM决定调用工具
                tool_start = time.time()
                
                try:
                    observation = self._execute_tool(action, action_input)
                    
                    tool_call_record = {
                        "name": action,
                        "success": True,
                        "input": str(action_input)[:200] if action_input else "",
                        "result_preview": observation[:300],
                        "duration_ms": int((time.time() - tool_start) * 1000),
                        "round": round_num,
                    }
                    tool_calls.append(tool_call_record)
                    
                except Exception as e:
                    observation = f"工具[{action}]执行失败: {str(e)}"
                    
                    tool_call_record = {
                        "name": action,
                        "success": False,
                        "error": str(e),
                        "duration_ms": int((time.time() - tool_start) * 1000),
                        "round": round_num,
                    }
                    tool_calls.append(tool_call_record)
                
                thought_record.observation = observation[:500]
                
                agent_log.append({
                    "time": time.strftime("%H:%M:%S"),
                    "event": f"🔧 第{round_num}轮: 调用工具 [{action}]",
                    "tool_success": tool_call_record.get("success", False),
                    "tool_duration": tool_call_record.get("duration_ms", 0),
                    "round_duration": f"{time.time()-round_start:.2f}s",
                })
                
                thought_records.append(thought_record)
                
                # 将观察结果追加到上下文中，供下一轮使用
                current_input += f"\n\n--- 第{round_num}轮 ---\n"
                current_input += f"思考: {thought}\n"
                current_input += f"行动: 调用工具 [{action}]\n"
                current_input += f"观察结果:\n{observation}\n"
                current_input += "\n请基于以上信息继续分析，如果已获得足够信息请直接给出最终回答。"
                
            else:
                # 无法识别的行动，视为直接回答
                observation = thought
                thought_record.action = "FINAL_ANSWER"
                thought_record.observation = observation
                thought_records.append(thought_record)
                
                final_reply = self._extract_final_answer(observation)
                agent_log.append({
                    "time": time.strftime("%H:%M:%S"),
                    "event": f"⚠️ 第{round_num}轮: 无法解析行动，直接使用思考结果",
                })
                break
        
        else:
            # 循环结束仍未break（达到最大轮数）
            last_thought = thought_records[-1].thought if thought_records else ""
            final_reply = self._extract_final_answer(last_thought)
            if not final_reply:
                final_reply = "经过多轮推理后未能得出结论，请尝试更具体的问题描述。"
            
            agent_log.append({
                "time": time.strftime("%H:%M:%S"),
                "event": f"⚠️ 达到最大推理轮数({self.MAX_ROUNDS})，强制结束",
            })
        
        total_time = time.time() - start_time
        
        return AgentResult(
            reply=final_reply,
            thought_records=thought_records,
            tool_calls=tool_calls,
            execution_time=round(total_time, 2),
            total_rounds=len(thought_records),
            agent_log=agent_log,
        )
    
    def _think(self, current_input: str, round_num: int,
               history: List[ThoughtRecord],
               edge_context: Optional[dict]) -> str:
        """
        THOUGHT阶段 — 让LLM分析当前情况并决定下一步
        
        这一步是Agent"思考能力"的核心体现：
        - 分析用户意图
        - 评估已有信息是否足够
        - 决定下一步行动（调用哪个工具 / 直接回答）
        """
        # 构建历史摘要
        history_summary = ""
        if history:
            parts = []
            for h in history[-3:]:  # 只取最近3轮
                parts.append(f"第{h.round_num}轮: {h.thought[:150]}")
            history_summary = "\n之前的推理记录:\n" + "\n".join(parts)
        
        # 构建可用工具列表
        available_tools = self._active_tools.get_tool_descriptions()
        
        # 构建思考prompt
        think_prompt = f"""请分析以下信息，决定你的下一步行动。

## 当前信息
{current_input}
{history_summary}

## 你可以使用的工具
{available_tools}

## 请严格按以下格式输出（每项各占一行）：

思考：[你的分析过程，说明需要什么信息、为什么]
行动：[选择一个: FINAL_ANSWER / search_internet / query_knowledge_base / analyze_edge_data]
行动参数：[具体参数值或完整回答内容]

### 关键规则：
1. 如果选 FINAL_ANSWER，行动参数必须是完整详细的回答（不能只重复问题，要给出实质内容）
2. 如果选工具，行动参数是传给工具的搜索关键词（写用户想查的具体内容，不要写"query"）
3. 回答必须用中文，内容详实"""

        # 调用LLM进行思考（传入对话历史实现上下文记忆）
        history = self._conversation_history if hasattr(self, '_conversation_history') else None
        print(f"  [思考] 传给LLM的历史条数: {len(history) if history else 0}", flush=True)
        if history:
            for i, h in enumerate(history):
                print(f"    历史[{i}] {h['role']}: {str(h.get('content',''))[:50]}...", flush=True)

        response = self.llm.chat_with_system(
            user_message=think_prompt,
            system_prompt="你是边云协同智能体的推理引擎。请严格按格式输出：思考/行动/行动参数，每项一行。FINAL_ANSWER时必须写出完整回答。",
            history=history,
        )
        
        return response
    
    def _parse_action(self, thought_text: str) -> tuple:
        """
        解析LLM输出的行动决策
        
        返回:
            (action_name, action_params) 或 ("FINAL_ANSWER", answer_text)
        """
        text = thought_text.strip()
        
        # 尝试匹配 "行动：" 或 "Action:" 后面的内容
        action_match = re.search(
            r'(?:行动|Action)[：:]\s*(.+?)(?:\n|$)',
            text, re.IGNORECASE
        )
        
        if not action_match:
            # 无法解析，当作直接回答
            return ("FINAL_ANSWER", text)
        
        action_line = action_match.group(1).strip()
        
        # 检查是否是最终回答
        if "FINAL_ANSWER" in action_line.upper() or "直接回答" in action_line:
            # 尝试找行动参数（即最终回答内容）
            param_match = re.search(
                r'(?:行动参数|Parameters|参数)[：:]\s*(.+?)$',
                text, re.DOTALL | re.IGNORECASE
            )
            if param_match:
                return ("FINAL_ANSWER", param_match.group(1).strip())
            else:
                return ("FINAL_ANSWER", text)
        
        # 匹配工具名称
        tool_names = self._active_tools.get_tool_names()
        for tool_name in tool_names:
            if tool_name.lower() in action_line.lower():
                # 提取参数
                param_match = re.search(
                    r'(?:行动参数|Parameters|参数)[：:]\s*(.+?)$',
                    text, re.DOTALL | re.IGNORECASE
                )
                params = param_match.group(1).strip() if param_match else ""
                
                # 清理参数：去除 LLM 可能多写的参数名前缀（如 query: / question: 等）
                # 例如 "query: \"宁波今天天气\"" → "\"宁波今天天气\""
                prefix_pattern = r'^(?:query|question|q|detection_stats|user_query)[：:\s]+'
                params = re.sub(prefix_pattern, '', params).strip()
                # 去掉首尾引号（LLM可能在参数值外加引号）
                if (params.startswith('"') and params.endswith('"')) or \
                   (params.startswith("'") and params.endswith("'")):
                    params = params[1:-1]
                
                # 特殊处理 analyze_edge_data 需要两个参数
                if tool_name == "analyze_edge_data" and params:
                    return (tool_name, params)
                elif params:
                    return (tool_name, {"query": params})
                else:
                    return (tool_name, {"query": "请提供相关信息"})
        
        # 未匹配到任何工具
        return ("FINAL_ANSWER", text)
    
    def _execute_tool(self, tool_name: str, action_input) -> str:
        """执行工具调用，参数名映射到各工具的实际参数"""
        if tool_name == "analyze_edge_data" and self._edge_context:
            return self._active_tools.call_tool(
                tool_name,
                detection_stats=json.dumps(self._edge_context, ensure_ascii=False),
                user_query=self._user_message,
            )
        # 参数名映射：LLM统一输出"query"，但各工具期望的参数名不同
        param_rename = {
            "query_knowledge_base": {"question": "query"},   # query -> question
            "analyze_edge_data": {"detection_stats": "query", "user_query": "query"},
            # search_internet 的参数名就是 query，无需映射
        }

        if isinstance(action_input, dict):
            # Dict类型：需要做参数名重映射
            rename_rules = param_rename.get(tool_name, {})
            mapped_kwargs = {}
            for target_param, source_param in rename_rules.items():
                if source_param in action_input:
                    mapped_kwargs[target_param] = action_input[source_param]
            # 保留未映射的其他参数
            for k, v in action_input.items():
                if k not in [r for r in rename_rules.values()]:
                    mapped_kwargs[k] = v
            return self._active_tools.call_tool(tool_name, **mapped_kwargs)
        elif isinstance(action_input, str):
            # 字符串类型：根据工具名构造正确的参数
            param_map = {
                "search_internet": {"query": action_input},
                "query_knowledge_base": {"question": action_input},
                "analyze_edge_data": {"detection_stats": action_input,
                                      "user_query": "请分析此检测数据"},
            }
            kwargs = param_map.get(tool_name, {"query": action_input})
            return self._active_tools.call_tool(tool_name, **kwargs)
        else:
            return self._active_tools.call_tool(tool_name, query=str(action_input))
    
    def _extract_final_answer(self, text: str) -> str:
        """从文本中提取最终的回答内容"""
        if not text:
            return ""

        # 清理格式标记
        text = re.sub(r'(?:思考|Thought)[：:].*?\n', '', text, flags=re.IGNORECASE)
        text = re.sub(r'(?:行动|Action)[：:].*?\n', '', text, flags=re.IGNORECASE)
        text = re.sub(r'(?:行动参数|Parameters|参数)[：:]', '', text, flags=re.IGNORECASE)
        text = re.sub(r'FINAL_ANSWER', '', text, flags=re.IGNORECASE)

        # 清理多余空白
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _extract_fallback_answer(self, thought_text: str) -> str:
        """
        兜底回答提取：当标准提取结果过短时使用
        从完整思考文本中提取最有可能是最终回答的部分
        """
        if not thought_text:
            return ""

        text = thought_text.strip()

        # 策略1: 如果包含"行动参数"/"参数"之后的内容，取那部分
        param_match = re.search(
            r'(?:行动参数|Parameters|参数)[：:\s]*(.+?)(?:\n\n|\Z)',
            text, re.DOTALL | re.IGNORECASE
        )
        if param_match and len(param_match.group(1).strip()) > 10:
            result = self._extract_final_answer(param_match.group(1))
            if len(result) > 10:
                return result

        # 策略2: 去掉所有标记后，取剩余的最长连续段落
        cleaned = self._extract_final_answer(text)
        if len(cleaned) > 10:
            return cleaned

        # 策略3: 取原文最后一段（通常LLM把答案放最后）
        paragraphs = [p for p in text.split('\n') if p.strip()]
        if paragraphs:
            # 从后往前找第一个足够长的段落
            for p in reversed(paragraphs):
                p_clean = p.strip()
                # 跳过明显的标记行
                if any(kw in p_clean for kw in ['思考:', 'Thought:', '行动:', 'Action:',
                                                   '行动参数:', 'Parameters:', 'FINAL_ANSWER']):
                    continue
                if len(p_clean) > 5:
                    return p_clean

        return text


# ============================================================
# CloudAgent 主类 — 对外接口
# ============================================================

class CloudAgent:
    """
    边云协同云端智能体 v3 — 基于ReAct模式的完整智能体
    
    架构（参考百度AI Studio教程）：
    
    ┌─────────────────────────────────────────────┐
    │              CloudAgent (入口)                │
    │                                             │
    │  ┌───────────────────────────────────────┐  │
    │  │         SYSTEM_PROMPT (行为准则)       │  │
    │  │  角色 | 能力 | 工作流程 | 约束规则     │  │
    │  └───────────────┬───────────────────────┘  │
    │                  ↓                           │
    │  ┌───────────────────────────────────────┐  │
    │  │     ReactEngine (ReAct推理引擎)        │  │
    │  │                                       │  │
    │  │  Round1: Thought → Action → Observation│  │
    │  │  Round2: Thought → Action → Observation│  │
    │  │  RoundN: Thought → FINAL_ANSWER        │  │
    │  └───────────┬───────────────┬───────────┘  │
    │              ↓               ↓               │
    │  ┌───────────▼──┐  ┌────────▼───────────┐   │
    │  │ ToolManager  │  │  LLMClient          │   │
    │  │ (工具箱)      │  │  (思考+生成能力)    │   │
    │  │ ├─搜索       │  │                     │   │
    │  │ ├─知识库     │  │                     │   │
    │  │ └─边端分析   │  │                     │   │
    │  └──────────────┘  └────────────────────┘   │
    └─────────────────────────────────────────────┘
    
    与普通LLM对话的区别：
    - 普通LLM: 用户问 → LLM答（一次性，无过程）
    - 本Agent:  用户问 → [思考] → [查工具] → [再思考] → [再查] → [综合回答]
    """
    
    def __init__(self, tool_manager=None):
        self.llm = get_llm_client()
        self.tools = tool_manager or get_tool_manager()
        
        # ReAct推理引擎（Agent的"思考中枢"）
        self.react_engine = ReactEngine(self.llm, self.tools)
        
        # 对话记忆
        self.conversation_history: List[Dict] = []
        self.max_history = 10
    
    def process_user_message(self, user_message: str,
                             edge_context: Optional[dict] = None,
                             enabled_tools: Optional[List[str]] = None) -> dict:
        """
        处理用户消息 — Agent的主入口

        这是Agent对外暴露的唯一方法，内部自动完成：
        1. ReAct推理循环（多轮思考+工具调用）
        2. 结果汇总和格式化
        3. 对话记忆更新

        参数:
            enabled_tools: 用户前端选择的可用工具列表，如 ["search_internet", "query_knowledge_base"]
                          None 表示全部工具可用
        """
        print(f"\n{'='*60}", flush=True)
        print(f"Agent收到消息: {user_message[:80]}", flush=True)
        if enabled_tools is not None:
            print(f"限制工具: {enabled_tools}", flush=True)
        # 调试：打印当前记忆状态
        print(f"[记忆] 当前对话轮数: {len(self.conversation_history)//2}, 记忆条数: {len(self.conversation_history)}", flush=True)
        if self.conversation_history:
            for i, m in enumerate(self.conversation_history):
                print(f"  [{i}] {m['role']}: {m['content'][:60]}...", flush=True)
        print(f"{'='*60}", flush=True)

        # 运行ReAct推理引擎（传入对话历史实现上下文记忆）
        result = self.react_engine.run(
            user_message, edge_context, enabled_tools,
            conversation_history=self.conversation_history,
        )
        
        # 更新对话记忆
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": result.reply})
        
        # 保持记忆在合理范围内
        if len(self.conversation_history) > self.max_history * 2:
            self.conversation_history = self.conversation_history[-self.max_history * 2:]
        
        # 格式化返回给前端的数据
        return {
            "reply": result.reply,
            # 思考过程（展示Agent是怎么想的）
            "thought_process": [
                {
                    "phase": f"第{tr.round_num}轮推理",
                    "detail": tr.thought[:300],
                    "action": tr.action or "无",
                    "observation_preview": (tr.observation or "")[:200],
                }
                for tr in result.thought_records
            ],
            # 工具调用记录
            "tool_calls": result.tool_calls,
            # 执行统计
            "execution_time": result.execution_time,
            "total_rounds": result.total_rounds,
            # 详细日志
            "agent_log": result.agent_log,
        }
    
    def analyze_edge_detection(self, detection_data: dict) -> dict:
        """分析边端检测结果（复杂任务处理）"""
        query = detection_data.get("query", "请分析当前检测到的场景")
        return self.process_user_message(query, edge_context=detection_data)
    
    def reset_conversation(self):
        """重置对话记忆"""
        self.conversation_history.clear()
        print("🗑️ 对话记忆已清空")
