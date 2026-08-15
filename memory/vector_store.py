"""Chroma 客户端封装：向量存储的写入与按相似度查询。

DESIGN.md 3.3 节：
- Collection 名称：research_memory_vectors
- 向量化文本：f"{topic}\n{summary}"
- Metadata：{"postgres_id": int, "topic": str, "created_at": str}
- 持久化目录：CHROMA_PERSIST_DIR

DESIGN.md 3.5 节关键要求：
- 相似度阈值可配置（默认 0.75）
- 首次运行无历史数据时优雅处理（返回空列表）
- 写入失败不阻塞主流程
"""

import logging
from datetime import datetime
from typing import Any

import chromadb

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    MEMORY_SIMILARITY_THRESHOLD,
)

logger = logging.getLogger(__name__)

_client = None
_collection = None


def _get_embedding_function():
    """获取 Dashscope TextEmbedding 函数（通过 OpenAI 兼容接口）。

    使用 langchain_chroma 的 OpenAIEmbeddingFunction。
    """
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    return OpenAIEmbeddingFunction(
        api_key=EMBEDDING_API_KEY,
        api_base=EMBEDDING_BASE_URL,
        model_name=EMBEDDING_MODEL,
    )


def _get_collection():
    """获取或初始化 Chroma collection（延迟初始化）。"""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            embedding_function=_get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Chroma: 初始化 collection '%s' (persist_dir=%s)",
            CHROMA_COLLECTION_NAME,
            CHROMA_PERSIST_DIR,
        )
    return _collection


def add_research_vector(
    postgres_id: int,
    topic: str,
    summary: str,
    created_at: datetime,
) -> bool:
    """写入一条研究记忆向量。

    向量化文本为 f"{topic}\n{summary}"，metadata 含 postgres_id。

    Args:
        postgres_id: PostgreSQL 记录主键
        topic: 研究主题
        summary: 研究摘要
        created_at: 创建时间

    Returns:
        True 成功，False 失败
    """
    try:
        collection = _get_collection()
        text = f"{topic}\n{summary}"
        collection.add(
            ids=[str(postgres_id)],
            documents=[text],
            metadatas=[
                {
                    "postgres_id": postgres_id,
                    "topic": topic,
                    "created_at": created_at.isoformat(),
                }
            ],
        )
        logger.info(
            "Chroma: 写入向量 id=%s, topic='%s'", postgres_id, topic[:50]
        )
        return True
    except Exception as e:
        logger.error("Chroma: 写入失败 - %s", e)
        return False


def query_similar_research(
    query_text: str,
    top_k: int = 3,
    similarity_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """按语义相似度检索历史研究记忆。

    DESIGN.md 3.1 节：
    1. 将 query_text 向量化
    2. 在 Chroma 中检索 Top-K（K=3）语义相似的历史研究记录
    3. 过滤：仅保留 cosine similarity > 阈值（默认 0.75）的结果

    Args:
        query_text: 查询文本（通常为 research_topic）
        top_k: 返回的最大结果数
        similarity_threshold: 相似度阈值，None 则使用配置默认值

    Returns:
        匹配结果列表，每项含 {document, metadata, similarity_score}
        无匹配时返回空列表
    """
    threshold = similarity_threshold or MEMORY_SIMILARITY_THRESHOLD

    try:
        collection = _get_collection()

        # 检查集合是否为空
        if collection.count() == 0:
            logger.info("Chroma: 集合为空，无历史记忆可检索")
            return []

        # 查询 Top-K 最相似结果
        results = collection.query(
            query_texts=[query_text],
            n_results=top_k,
        )

        # 解析结果
        documents = results.get("documents", [[]])
        metadatas = results.get("metadatas", [[]])
        distances = results.get("distances", [[]])

        if not documents or not documents[0]:
            logger.info("Chroma: 无匹配结果")
            return []

        matched = []
        for i, (doc, meta, dist) in enumerate(
            zip(documents[0], metadatas[0], distances[0])
        ):
            # Chroma cosine distance = 1 - cosine_similarity
            # 所以 similarity = 1 - distance
            similarity = 1.0 - dist

            if similarity >= threshold:
                matched.append(
                    {
                        "document": doc,
                        "metadata": meta,
                        "similarity_score": similarity,
                    }
                )
                logger.info(
                    "Chroma: 匹配 #%d similarity=%.4f (>= %.2f) topic='%s'",
                    i + 1,
                    similarity,
                    threshold,
                    meta.get("topic", "")[:50],
                )
            else:
                logger.info(
                    "Chroma: 过滤 #%d similarity=%.4f (< %.2f)",
                    i + 1,
                    similarity,
                    threshold,
                )

        logger.info(
            "Chroma: 检索到 %d 条匹配结果（阈值 %.2f）",
            len(matched),
            threshold,
        )
        return matched

    except Exception as e:
        logger.error("Chroma: 检索失败 - %s", e)
        return []
