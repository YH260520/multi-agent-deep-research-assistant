"""MemoryRetriever 节点：检索历史研究记忆作为先验知识。

DESIGN.md 3.1 节：
1. 将 research_topic 向量化
2. 在 Chroma 中检索 Top-K（K=3）语义相似的历史研究记录
3. 过滤：仅保留 cosine similarity > 0.75 的结果
4. 根据 Chroma 返回的 postgres_id，从 PostgreSQL 查询完整 summary
5. 将结果结构化为 prior_research_context 写入 state
   （无匹配结果时 prior_research_context 为空列表，不影响后续流程）
"""

import logging

from memory.postgres_store import get_research_by_id
from memory.schema import PriorResearchItem
from memory.vector_store import query_similar_research

logger = logging.getLogger(__name__)


async def memory_retriever_node(state: dict) -> dict:
    """MemoryRetriever 节点：检索历史研究记忆。

    在流程最前端执行，结果写入 prior_research_context 供 Planner 使用。
    首次运行（无历史数据）时优雅返回空列表。
    """
    research_topic = state.get("research_topic", "")

    logger.info("MemoryRetriever: 检索历史记忆 (topic='%s')", research_topic[:50])

    # 在 Chroma 中检索相似历史研究
    matched_results = query_similar_research(
        query_text=research_topic,
        top_k=3,
    )

    if not matched_results:
        logger.info("MemoryRetriever: 无匹配历史记忆，prior_research_context 为空")
        return {"prior_research_context": []}

    # 根据 postgres_id 从 PostgreSQL 查询完整 summary
    prior_research_context: list[PriorResearchItem] = []

    for result in matched_results:
        meta = result.get("metadata", {})
        postgres_id = meta.get("postgres_id")
        similarity = result.get("similarity_score", 0.0)

        if postgres_id is None:
            continue

        # 从 PostgreSQL 查询完整记录
        record = get_research_by_id(postgres_id)
        if record is None:
            logger.warning(
                "MemoryRetriever: PostgreSQL 查询失败 (id=%d)，跳过",
                postgres_id,
            )
            continue

        # 构造 PriorResearchItem
        created_at = record.get("created_at")
        if isinstance(created_at, str):
            from datetime import datetime

            created_at = datetime.fromisoformat(created_at)

        prior_research_context.append(
            PriorResearchItem(
                topic=record.get("topic", ""),
                summary=record.get("summary", ""),
                similarity_score=similarity,
                created_at=created_at,
                postgres_id=postgres_id,
            )
        )

    logger.info(
        "MemoryRetriever: 检索到 %d 条历史记忆",
        len(prior_research_context),
    )
    for i, item in enumerate(prior_research_context, 1):
        logger.info(
            "  历史 %d: similarity=%.2f topic='%s' (date=%s)",
            i,
            item.similarity_score,
            item.topic[:50],
            item.created_at.strftime("%Y-%m-%d") if item.created_at else "unknown",
        )

    return {"prior_research_context": prior_research_context}
