# 云端智能体 - LLM大模型接口
#
# 设计思路（参考百度AI Studio智能体教程）：
#   使用 LangChain 的 ChatOpenAI 统一接口，兼容所有OpenAI格式的API
#   硅基流动API完全兼容OpenAI接口格式，可直接使用

import os
from typing import Optional, List, Dict, Any


class LLMClient:
    """
    LLM客户端 — Agent的"大脑"
    
    基于 LangChain ChatOpenAI 接口封装，兼容硅基流动等OpenAI格式API。
    
    教程中的用法：
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model="ernie-4.5-vl-28b-a3b-thinking",
            temperature=0.7,
            api_key="xxx",
            base_url="https://aistudio.baidu.com/llm/lmapi/v3"
        )
    """
    
    def __init__(self):
        # 优先读取 DeepSeek API Key，兼容旧版硅基流动 Key
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "") or os.getenv("SILICONFLOW_API_KEY", "")
        self.base_url = os.getenv(
            "LLM_BASE_URL",
            "https://api.deepseek.com/v1"          # 默认使用 DeepSeek
        )
        self.model = os.getenv(
            "LLM_MODEL",
            "deepseek-chat"                         # DeepSeek-V3 通用对话模型
        )

        # LangChain ChatOpenAI 实例（延迟初始化）
        self._chat_model = None

        # 验证配置
        if not self.api_key:
            print("⚠️ 警告: 未设置 DEEPSEEK_API_KEY 环境变量")
    
    @property
    def chat_model(self):
        """延迟初始化ChatOpenAI实例"""
        if self._chat_model is None:
            try:
                from langchain_openai import ChatOpenAI
                
                self._chat_model = ChatOpenAI(
                    model=self.model,
                    temperature=0.7,
                    api_key=self.api_key,
                    base_url=self.base_url,
                )
                
                print(f"✅ LLM已初始化: {self.model} @ {self.base_url}")
                
            except ImportError:
                raise ImportError(
                    "请先安装 langchain-openai: "
                    "pip install langchain-openai"
                )
        
        return self._chat_model
    
    def chat(self, messages: List[Dict[str, str]], 
             temperature: float = 0.7) -> str:
        """
        同步对话（非流式）
        
        参数:
            messages: 对话消息列表，格式：
                [{"role": "system/user/assistant", "content": "..."}]
            temperature: 温度参数（0-1），越高越有创造性
            
        返回:
            str: 模型生成的回复文本
        """
        # 将消息转换为LangChain消息格式
        from langchain_core.messages import (
            SystemMessage, HumanMessage, AIMessage
        )
        
        lc_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))
        
        # 调用LLM
        response = self.chat_model.invoke(lc_messages)
        return response.content
    
    def chat_stream(self, messages: List[Dict[str, str]], 
                     temperature: float = 0.7):
        """
        流式对话（逐字返回）
        
        参数:
            messages: 对话消息列表
            temperature: 温度参数
            
        返回:
            生成器: 逐块yield文本内容
        """
        from langchain_core.messages import (
            SystemMessage, HumanMessage, AIMessage
        )
        
        lc_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))
        
        # 流式调用
        for chunk in self.chat_model.stream(lc_messages):
            if chunk.content:
                yield chunk.content
    
    def chat_with_system(self, user_message: str, 
                         system_prompt: str,
                         history: Optional[List[Dict]] = None) -> str:
        """
        带系统提示词的对话（最常用的方式）
        
        参数:
            user_message: 用户输入
            system_prompt: 系统提示词（定义Agent角色和行为规则）
            history: 可选的对话历史
            
        返回:
            str: 模型回复
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        # 追加历史对话
        if history:
            messages.extend(history)
        
        # 追加当前用户消息
        messages.append({"role": "user", "content": user_message})
        
        return self.chat(messages)
    
    def get_info(self) -> Dict[str, str]:
        """获取LLM配置信息"""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "api_key_status": "已配置" if self.api_key else "未配置",
        }


# ==================== 全局单例 ====================

_llm_instance: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """获取全局LLM客户端单例"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMClient()
    return _llm_instance
