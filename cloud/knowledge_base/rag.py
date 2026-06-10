# 本地知识库 - 基于ChromaDB的RAG实现（完整版）
#
# 功能：
#   1. 文档存入：支持TXT、MD文件上传，自动分块+向量化存储
#   2. 语义检索：基于向量相似度的语义搜索
#   3. 文档管理：列出/删除文档，按来源分类
#   4. 持久化：数据自动保存到磁盘，重启不丢失

import os
import re
import json
import hashlib
import chromadb
from chromadb.config import Settings
from typing import Optional


class KnowledgeBase:
    """向量知识库 — 真正的RAG系统，支持文件存入、持久化、语义检索"""

    def __init__(self, persist_dir: str = "./chroma_data"):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        # 初始化ChromaDB客户端（持久化模式，数据存磁盘）
        self.client = chromadb.PersistentClient(path=persist_dir)

        # 获取或创建集合（使用余弦相似度）
        self.collection = self.client.get_or_create_collection(
            name="edge_cloud_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

        # 文档计数
        self._doc_count = self.collection.count()

        # 文档注册表（记录已入库的文件来源，用于管理）
        self._registry_path = os.path.join(persist_dir, "doc_registry.json")
        self._registry = self._load_registry()

        print(f"[KnowledgeBase] 就绪 | 持久化目录: {persist_dir} | 文档数: {self._doc_count} | 已注册源: {len(self._registry)}")

    # ================================================================
    # 属性
    # ================================================================

    @property
    def doc_count(self) -> int:
        """当前知识库中的文档分块总数"""
        return self.collection.count()

    @property
    def sources(self) -> list[str]:
        """已注册的文档来源列表"""
        return list(self._registry.keys())

    # ================================================================
    # 核心功能：文档存入
    # ================================================================

    def add_text(
        self,
        text: str,
        source: str = "manual_input",
        category: str = "通用",
        chunk_size: int = 500,
        overlap: int = 80,
    ) -> dict:
        """
        将一段文本存入知识库（自动分块+向量化）

        参数:
            text: 要存入的文本内容
            source: 来源标识（如文件名、URL），用于去重和管理
            category: 分类标签（如"算法"、"架构"、"教程"）
            chunk_size: 分块大小（字符数）
            overlap: 相邻块之间的重叠字符数

        返回:
            dict: {"chunks": 分块数, "source": 来源, "total_docs": 总文档数}
        """
        if not text or not text.strip():
            return {"chunks": 0, "source": source, "total_docs": self.doc_count}

        # 同一来源采用替换语义，避免 ChromaDB ID 冲突和重复内容。
        if source in self._registry:
            self.delete_by_source(source)

        # 智能分块
        chunks = self._smart_split(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return {"chunks": 0, "source": source, "total_docs": self.doc_count}

        # 构造元数据和ID
        base_id = self._make_doc_id(source)
        ids = [f"{base_id}_chunk{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": source,
                "category": category,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]

        # 写入ChromaDB
        self.collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids,
        )

        # 更新注册表
        self._register_source(source, category, len(chunks))

        print(f"[KnowledgeBase] ✅ 已存入: {source} | 分块: {len(chunks)} | 类别: {category}")
        return {
            "chunks": len(chunks),
            "source": source,
            "category": category,
            "total_docs": self.doc_count,
        }

    def add_file(self, file_path: str, category: str = "文件") -> dict:
        """
        将文件内容存入知识库

        支持格式: .txt, .md, .json（纯文本文件）

        参数:
            file_path: 文件路径
            category: 分类标签

        返回:
            dict: 存入结果
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in (".txt", ".md", ".json", ".log", ".csv", ".py", ".yaml", ".yml"):
            # 尝试作为文本读取
            pass

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        source_name = os.path.basename(file_path)
        return self.add_text(content, source=source_name, category=category)

    def add_documents(
        self,
        documents: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> int:
        """批量添加文档（兼容旧接口）"""
        if not documents:
            return 0
        if ids is None:
            ids = [f"doc_{self.doc_count + i}" for i in range(len(documents))]
        self.collection.add(
            documents=documents,
            metadatas=metadatas or [{} for _ in documents],
            ids=ids,
        )
        added = len(documents)
        print(f"[KnowledgeBase] 批量添加 {added} 个文档，总计 {self.doc_count}")
        return added

    # ================================================================
    # 核心功能：语义检索
    # ================================================================

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        语义搜索 — 在向量空间中找到与查询最相关的文档片段

        参数:
            query: 用户的问题/关键词
            top_k: 返回最相关的k条结果
            source_filter: 可选，限定在某个来源内搜索
            min_score: 最低相关度阈值（0~1），低于此值的结果被过滤

        返回:
            list[dict]: [{"content": ..., "source": ..., "score": ..., "category": ...}, ...]
        """
        if self.doc_count == 0:
            return []

        # 构建过滤条件
        where = None
        if source_filter:
            where = {"source": source_filter}

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.doc_count),
            where=where,
        )

        formatted = []
        if results and results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i] if results.get("distances") else 0
                score = round(1 - distance, 4) if results.get("distances") else 1.0

                # 过滤低分结果
                if score < min_score:
                    continue

                meta = results["metadatas"][0][i] if results.get("metadatas") and results["metadatas"][0] else {}
                formatted.append({
                    "content": doc,
                    "source": meta.get("source", "未知"),
                    "category": meta.get("category", ""),
                    "score": score,
                    "distance": round(distance, 4),
                    "chunk_index": meta.get("chunk_index", 0),
                })
        return formatted

    # ================================================================
    # 文档管理
    # ================================================================

    def list_sources(self) -> list[dict]:
        """列出所有已注册的文档来源及其统计信息"""
        result = []
        for source, info in self._registry.items():
            # 统计该来源实际存在的文档数（通过get获取ID列表）
            try:
                doc_ids = self.collection.get(where={"source": source}, include=[])
                actual_count = len(doc_ids["ids"]) if doc_ids and doc_ids.get("ids") else 0
            except Exception:
                actual_count = info.get("chunks", 0)
            result.append({
                "source": source,
                "category": info.get("category", ""),
                "registered_chunks": info.get("chunks", 0),
                "actual_chunks": actual_count,
                "added_at": info.get("added_at", ""),
            })
        return result

    def delete_by_source(self, source: str) -> dict:
        """
        删除指定来源的所有文档

        参数:
            source: 要删除的文档来源标识

        返回:
            dict: {"deleted": 删除数量, "remaining": 剩余数量}
        """
        # 获取该来源的所有文档ID
        results = self.collection.get(where={"source": source}, include=[])
        if not results or not results["ids"]:
            return {"deleted": 0, "remaining": self.doc_count}

        self.collection.delete(ids=results["ids"])

        # 从注册表中移除
        if source in self._registry:
            del self._registry[source]
            self._save_registry()

        remaining = self.doc_count
        print(f"[KnowledgeBase] 🗑️ 已删除: {source} | 删除: {len(results['ids'])} 块 | 剩余: {remaining}")
        return {"deleted": len(results["ids"]), "remaining": remaining}

    def clear_all(self) -> dict:
        """清空所有文档（危险操作）"""
        total = self.doc_count
        self.client.delete_collection("edge_cloud_knowledge")
        self.collection = self.client.create_collection(
            name="edge_cloud_knowledge",
            metadata={"hnsw:space": "cosine"},
        )
        self._registry = {}
        self._save_registry()
        print(f"[KnowledgeBase] ⚠️ 已清空全部文档，共删除 {total} 条")
        return {"deleted": total, "remaining": 0}

    # ================================================================
    # 内部方法
    # ================================================================

    @staticmethod
    def _smart_split(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
        """
        智能文本分块 — 优先按段落分割，避免切断句子

        策略：
          1. 先按双换行（段落）分割
          2. 过长的段落再按句号/问号/感叹号切割
          3. 最终按固定大小截断（带重叠）
        """
        # 预处理：清理多余空白
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        if not text:
            return []

        chunks = []

        # 第一步：按段落分割
        paragraphs = re.split(r"\n\n+", text)

        current_chunk = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 如果当前块加上新段落后仍不超过限制，直接拼接
            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk = (current_chunk + "\n\n" + para).strip() if current_chunk else para
            else:
                # 当前块已有内容，先保存
                if current_chunk:
                    chunks.append(current_chunk)

                # 如果单个段落就超长，需要进一步切分
                if len(para) > chunk_size:
                    sub_chunks = KnowledgeBase._split_long_text(para, chunk_size, overlap)
                    chunks.extend(sub_chunks)
                    current_chunk = ""  # 最后一个sub_chunk已经加入chunks
                else:
                    current_chunk = para

        # 处理最后剩余的内容
        if current_chunk:
            chunks.append(current_chunk)

        return [c.strip() for c in chunks if c.strip()]

    @staticmethod
    def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        """对超长文本按句子边界切割"""
        # 尝试按句子分割
        sentences = re.split(r"(?<=[。！？\n])", text)
        chunks = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) <= chunk_size:
                current += sent
            else:
                if current:
                    chunks.append(current)
                # 单个句子就超长的情况
                if len(sent) > chunk_size:
                    # 强制按固定大小切分
                    start = 0
                    while start < len(sent):
                        end = start + chunk_size
                        chunks.append(sent[start:end])
                        start += chunk_size - overlap
                    current = ""
                else:
                    current = sent
        if current:
            chunks.append(current)
        return chunks if chunks else [text]

    def _make_doc_id(self, source: str) -> str:
        """生成文档唯一ID前缀"""
        safe = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff\-]", "_", source)[:40]
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:10]
        return f"{safe}_{digest}"

    # ================================================================
    # 注册表（持久化记录已入库的文件来源）
    # ================================================================

    def _load_registry(self) -> dict:
        """从磁盘加载文档注册表"""
        if os.path.exists(self._registry_path):
            try:
                with open(self._registry_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_registry(self) -> None:
        """将注册表保存到磁盘"""
        with open(self._registry_path, "w", encoding="utf-8") as f:
            json.dump(self._registry, f, ensure_ascii=False, indent=2)

    def _register_source(self, source: str, category: str, chunks: int) -> None:
        """在注册表中登记一个文档来源"""
        from datetime import datetime
        self._registry[source] = {
            "category": category,
            "chunks": chunks,
            "added_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_registry()


# ================================================================
# 全局单例
# ================================================================

_kb_instance: Optional[KnowledgeBase] = None


def get_knowledge_base() -> KnowledgeBase:
    """获取知识库单例（懒加载，首次调用时初始化）"""
    global _kb_instance
    if _kb_instance is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
        _kb_instance = KnowledgeBase(persist_dir=persist_dir)
    return _kb_instance


def reset_knowledge_base() -> KnowledgeBase:
    """重置知识库单例（用于测试或重新初始化）"""
    global _kb_instance
    _kb_instance = None
    return get_knowledge_base()
