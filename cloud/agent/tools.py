# 云端智能体 - 工具集（基于LangChain @tool 模式）
#
# 设计思路（参考百度AI Studio智能体教程）：
#   1. 每个@tool装饰的函数就是一个"能力"，Agent可以自主决定是否调用
#   2. 工具函数有明确的输入参数、返回值和文档说明
#   3. Agent通过观察用户意图，自主选择合适的工具组合来完成任务

import time
import requests
from typing import Optional
from langchain_core.tools import tool


# ============================================================
# 工具1: 联网搜索 — 获取实时互联网信息
# ============================================================

@tool
def search_internet(query: str) -> str:
    """
    【联网搜索】搜索互联网获取实时信息
    
    适用场景：当需要获取最新新闻、天气、时事热点、实时数据等互联网上的动态信息时调用此工具。
    例如："今天天气如何"、"最新的AI技术进展"、"当前股价"等问题。
    
    参数:
        query: 要搜索的关键词或问题，如"2024年AI发展现状"、"北京今天天气"
    
    返回:
        str: 搜索结果摘要，包含标题、来源和关键信息
    """
    tool_start = time.time()
    print(f"\n{'='*50} 开始调用【联网搜索】工具 {'='*50}")
    print(f"📌 搜索关键词: {query}")
    
    try:
        # 使用国内 Bing (cn.bing.com) 直接搜索
        search_url = "https://cn.bing.com/search"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        resp = requests.get(
            search_url,
            params={"q": query, "count": 5, "setmkt": "zh-CN"},
            headers=headers,
            timeout=20,
        )
        resp.raise_for_status()

        # 用正则从 Bing HTML 中提取搜索结果
        html = resp.text
        results = []

        # Bing 结果条目特征：<li class="b_algo">...</li>
        import re
        algo_blocks = re.findall(
            r'<li class="b_algo"[^>]*>(.*?)</li>',
            html,
            re.DOTALL | re.IGNORECASE,
        )

        for block in algo_blocks[:5]:
            # 跳过不含 <h2> 的块（避免匹配到 CSS 等非结果内容）
            if '<h2' not in block:
                continue

            # 提取标题和链接：真正的标题在 <h2> 标签内的 <a> 中
            title_match = re.search(
                r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?</h2>',
                block,
                re.DOTALL | re.IGNORECASE,
            )
            if not title_match:
                continue
            href = title_match.group(1)
            if href.startswith("/"):
                href = "https://cn.bing.com" + href

            title_raw = title_match.group(2)
            title = re.sub(r'<[^>]+>', '', title_raw).strip()

            # 提取摘要（在 class="b_caption" 的 div 内的 <p> 中）
            body_match = re.search(
                r'<div class="b_caption"[^>]*>.*?<p[^>]*>(.*?)</p>.*?</div>',
                block,
                re.DOTALL | re.IGNORECASE,
            )
            if body_match:
                body_raw = body_match.group(1)
                body = re.sub(r'<[^>]+>', '', body_raw).strip()[:200]
            else:
                # 备用：直接提取任意 <p>
                body_match = re.search(
                    r'<p[^>]*>(.*?)</p>',
                    block,
                    re.DOTALL | re.IGNORECASE,
                )
                if body_match:
                    body_raw = body_match.group(1)
                    body = re.sub(r'<[^>]+>', '', body_raw).strip()[:200]
                else:
                    body = ""

            results.append({"title": title, "href": href, "body": body})

        if not results:
            return f"未找到关于「{query}」的相关搜索结果。"

        lines = [f"=== 联网搜索结果（共{len(results)}条） ==="]
        for i, r in enumerate(results, 1):
            lines.append(
                f"\n[{i}] {r['title']}\n"
                f"    摘要: {r['body']}\n"
                f"    来源: {r['href']}"
            )

        result = "\n".join(lines)

        tool_cost = time.time() - tool_start
        print(f"✅ 搜索完成（耗时: {tool_cost:.2f}秒），找到{len(results)}条结果")
        return result

    except Exception as e:
        tool_cost = time.time() - tool_start
        error_msg = f"❌ 联网搜索失败: {str(e)}"
        print(f"{error_msg}（耗时: {tool_cost:.2f}秒）")
        return error_msg


# ============================================================
# 工具2: 知识库查询 — RAG检索本地文档
# ============================================================

@tool
def query_knowledge_base(question: str) -> str:
    """
    【知识库查询】在本地向量知识库中检索相关技术文档
    
    适用场景：当用户询问系统架构、算法原理、部署配置等技术性问题时调用。
    例如："什么是边云协同"、"YOLO的工作原理"、"MQTT协议是什么"、"RAG技术介绍"等。
    本工具会从预置的技术文档库中找到最相关的段落并返回。
    
    参数:
        question: 用户的问题，如"边云协同系统的架构是怎样的"
    
    返回:
        str: 从知识库中检索到的相关文档片段，包含来源和匹配度
    """
    tool_start = time.time()
    print(f"\n{'='*50} 开始调用【知识库查询】工具 {'='*50}")
    print(f"📌 查询问题: {question}")
    
    try:
        # 延迟导入，避免循环依赖
        from cloud.knowledge_base.rag import get_knowledge_base
        
        kb = get_knowledge_base()
        results = kb.search(question, top_k=5)
        
        if not results:
            return f"知识库中未找到与「{question}」相关的资料。"
        
        # 格式化检索结果
        lines = [f"=== 知识库检索结果（共{len(results)}条匹配） ==="]
        for i, r in enumerate(results, 1):
            content = r.get("content", "")[:400]
            score = r.get("score", 0)
            source = r.get("source", "未知")
            lines.append(f"\n[{i}] 相关度: {score:.2%} | 来源: {source}")
            lines.append(f"    内容: {content}")
        
        result = "\n".join(lines)
        
        tool_cost = time.time() - tool_start
        print(f"✅ 检索完成（耗时: {tool_cost:.2f}秒），找到{len(results)}条匹配")
        return result
        
    except Exception as e:
        tool_cost = time.time() - tool_start
        error_msg = f"❌ 知识库查询失败: {str(e)}"
        print(f"{error_msg}（耗时: {tool_cost:.2f}秒）")
        return error_msg


# ============================================================
# 工具3: 边端数据分析 — 分析边缘设备上传的检测结果
# ============================================================

@tool
def analyze_edge_data(detection_stats: str, user_query: str) -> str:
    """
    【边端数据分析】对边缘端YOLO检测到的目标数据进行语义分析
    
    适用场景：当收到边缘端上传的目标检测结果时调用，用于分析场景含义、判断异常情况、生成决策建议。
    此工具会将原始检测数据转换为结构化的分析描述供LLM进一步推理。
    
    参数:
        detection_stats: 边缘端传来的检测统计信息JSON字符串，
                        如 '{"person_count": 3, "car_count": 2, "objects": [{"class":"person","conf":0.92}]}' 
        user_query: 用户对这个检测结果的疑问或分析要求，
                    如"分析这个场景是否正常"、"这些人行为是否异常"
    
    返回:
        str: 结构化的数据分析报告摘要
    """
    tool_start = time.time()
    print(f"\n{'='*50} 开始调用【边端数据分析】工具 {'='*50}")
    print(f"📌 检测数据: {detection_stats[:200]}")
    print(f"📌 用户问题: {user_query}")
    
    try:
        import json
        data = json.loads(detection_stats) if isinstance(detection_stats, str) else detection_stats
        
        # 构建结构化分析报告
        lines = ["=== 边端检测结果分析报告 ===\n"]
        
        # 统计信息
        stats = data.get("stats", {})
        if stats:
            lines.append("【目标统计】")
            for k, v in stats.items():
                lines.append(f"  - {k}: {v}")
            lines.append("")
        
        # 检测详情
        detections = data.get("detections", [])
        if detections:
            lines.append(f"【检测详情（共{len(detections)}个目标）】")
            for i, det in enumerate(detections[:10], 1):  # 最多显示10个
                cls = det.get("class", "unknown")
                conf = det.get("confidence", det.get("conf", 0))
                bbox = det.get("bbox", {})
                lines.append(f"  {i}. 类别={cls}, 置信度={conf:.2%}, "
                           f"位置=({bbox.get('x',0)}, {bbox.get('y',0)})")
            lines.append("")
        
        # 时间戳
        timestamp = data.get("timestamp", "")
        device_id = data.get("device_id", "unknown")
        lines.append(f"【元数据】设备ID={device_id}, 时间={timestamp}")
        
        # 结合用户问题生成分析方向建议
        lines.append(f"\n【分析需求】{user_query}")
        
        result = "\n".join(lines)
        
        tool_cost = time.time() - tool_start
        print(f"✅ 数据分析完成（耗时: {tool_cost:.2f}秒）")
        return result
        
    except json.JSONDecodeError:
        return f"检测数据格式错误，无法解析JSON: {detection_stats[:100]}"
    except Exception as e:
        tool_cost = time.time() - tool_start
        error_msg = f"❌ 边端数据分析失败: {str(e)}"
        print(f"{error_msg}（耗时: {tool_cost:.2f}秒）")
        return error_msg


# ============================================================
# 工具管理器 — 注册和管理所有可用工具
# ============================================================

class ToolManager:
    """
    工具管理器 — Agent的"工具箱"
    
    参考 LangChain 的 Tool/Agent 模式：
    - 将所有@tool注册为可用工具列表
    - 提供工具描述供Agent选择
    - 统一的工具调用接口
    """
    
    def __init__(self):
        # 注册所有工具实例
        self._tools = {
            "search_internet": search_internet,
            "query_knowledge_base": query_knowledge_base,
            "analyze_edge_data": analyze_edge_data,
        }
    
    @property
    def tools(self) -> list:
        """返回所有已注册的工具对象列表"""
        return list(self._tools.values())
    
    def get_tool_names(self) -> list[str]:
        """获取所有工具名称"""
        return list(self._tools.keys())
    
    def get_tool_descriptions(self) -> str:
        """
        获取所有工具的描述文本（用于注入到Agent的系统提示词中）
        这是Agent"知道有哪些工具可以用"的信息来源
        """
        descriptions = []
        for name, tool_obj in self._tools.items():
            desc = tool_obj.description if hasattr(tool_obj, 'description') else str(tool_obj)
            descriptions.append(f"- {name}: {desc}")
        return "\n".join(descriptions)
    
    def call_tool(self, tool_name: str, **kwargs) -> str:
        """
        调用指定工具

        参数:
            tool_name: 工具名称
            **kwargs: 工具参数

        返回:
            str: 工具执行结果
        """
        if tool_name not in self._tools:
            available = ", ".join(self._tools.keys())
            raise ValueError(f"未知工具 '{tool_name}'。可用工具: {available}")

        tool_fn = self._tools[tool_name]
        print(f"正在执行工具 [{tool_name}]，参数: {kwargs}")

        # LangChain @tool 使用 .invoke() 方法调用
        result = tool_fn.invoke(kwargs)
        return result

    def filter_tools(self, enabled_names: list[str]) -> "ToolManager":
        """
        返回一个只包含指定工具的新ToolManager实例

        参数:
            enabled_names: 要保留的工具名称列表，如 ["search_internet", "query_knowledge_base"]

        返回:
            ToolManager: 过滤后的新实例
        """
        filtered = ToolManager()
        filtered._tools = {
            name: self._tools[name]
            for name in enabled_names
            if name in self._tools
        }
        return filtered


# 便捷函数：获取全局ToolManager单例
_tool_manager_instance: Optional[ToolManager] = None

def get_tool_manager() -> ToolManager:
    global _tool_manager_instance
    if _tool_manager_instance is None:
        _tool_manager_instance = ToolManager()
    return _tool_manager_instance
