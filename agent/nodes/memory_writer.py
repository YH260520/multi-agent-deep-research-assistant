"""MemoryWriter 节点：将研究摘要沉淀为长期记忆。

DESIGN.md 3.1 节：
1. 将 {topic, summary, created_at} 写入 PostgreSQL research_memory 表
2. 将 (topic + summary) 拼接文本向量化，连同 metadata 写入 Chroma
3. 记录写入日志（成功/失败均需日志，失败不阻塞最终报告输出）

DESIGN.md 3.5 节关键要求：
- 写入失败不阻塞主流程
- Postgres 与 Chroma 数据一致性：先写 Postgres 拿到自增 id，
  再写 Chroma 附带该 id 作为 metadata
"""

import logging
from datetime import datetime

from memory.postgres_store import save_research
from memory.vector_store import add_research_vector

logger = logging.getLogger(__name__)


async def memory_writer_node(state: dict) -> dict:
    """MemoryWriter 节点：将研究记忆持久化到 PostgreSQL + Chroma。

    写入顺序：先写 PostgreSQL 获取自增 id，再写 Chroma 附带该 id。
    任何写入失败仅记录日志，不抛异常中断报告输出。
    """
    topic = state.get("research_topic", "")
    summary = state.get("research_summary", "")
    final_report = state.get("final_report", "")

    if not topic or not summary:
        logger.warning("MemoryWriter: topic 或 summary 为空，跳过写入")
        return {}

    logger.info(
        "MemoryWriter: 开始持久化研究记忆 (topic='%s')", topic[:50]
    )

    # 截取报告摘录（前 500 字符）
    full_report_excerpt = final_report[:500] if final_report else None

    # Step 1: 写入 PostgreSQL，获取自增 id
    postgres_id = None
    try:
        postgres_id = save_research(
            topic=topic,
            summary=summary,
            full_report_excerpt=full_report_excerpt,
        )
    except Exception as e:
        # 写入失败不阻塞主流程
        logger.error(
            "MemoryWriter: PostgreSQL 写入失败（不阻塞报告输出）- %s", e
        )

    if postgres_id is None:
        logger.warning(
            "MemoryWriter: PostgreSQL 写入失败，跳过 Chroma 写入"
        )
        return {}

    # Step 2: 写入 Chroma，附带 postgres_id 作为 metadata
    created_at = datetime.now()
    try:
        success = add_research_vector(
            postgres_id=postgres_id,
            topic=topic,
            summary=summary,
            created_at=created_at,
        )
        if not success:
            logger.warning(
                "MemoryWriter: Chroma 写入返回失败（PostgreSQL id=%d 已写入）",
                postgres_id,
            )
    except Exception as e:
        # 写入失败不阻塞主流程
        logger.error(
            "MemoryWriter: Chroma 写入失败（不阻塞报告输出）- %s", e
        )

    logger.info(
        "MemoryWriter: 记忆持久化完成 (postgres_id=%d)", postgres_id
    )

    return {}
