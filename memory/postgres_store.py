"""PostgreSQL 连接与 CRUD：research_memory 表。

DESIGN.md 3.2 节表结构：
    id SERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    full_report_excerpt TEXT,
    created_at TIMESTAMP DEFAULT NOW()

DESIGN.md 3.5 节关键要求：
- 写入顺序为先写 Postgres 拿到自增 id，再写 Chroma 附带该 id
- 写入失败不阻塞主流程（仅记录日志）
"""

import logging
from datetime import datetime
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from config import (
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)

logger = logging.getLogger(__name__)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS research_memory (
    id SERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    full_report_excerpt TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);
"""


def _get_connection():
    """获取 PostgreSQL 连接。"""
    return psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def init_db():
    """初始化数据库表（幂等操作）。"""
    try:
        conn = _get_connection()
        conn.autocommit = True
        cursor = conn.cursor()
        cursor.execute(_CREATE_TABLE_SQL)
        cursor.close()
        conn.close()
        logger.info("PostgreSQL: 表 research_memory 初始化成功")
    except Exception as e:
        logger.error("PostgreSQL: 初始化失败 - %s", e)
        raise


def save_research(
    topic: str,
    summary: str,
    full_report_excerpt: str | None = None,
) -> int | None:
    """写入一条研究记忆记录。

    Args:
        topic: 研究主题
        summary: 研究摘要
        full_report_excerpt: 报告摘录（可选）

    Returns:
        自增 id（写入 Chroma 时作为 metadata），失败返回 None
    """
    try:
        conn = _get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            "INSERT INTO research_memory (topic, summary, full_report_excerpt) "
            "VALUES (%s, %s, %s) RETURNING id, created_at",
            (topic, summary, full_report_excerpt),
        )
        row = cursor.fetchone()
        conn.commit()
        cursor.close()
        conn.close()
        postgres_id = row["id"]
        created_at = row["created_at"]
        logger.info(
            "PostgreSQL: 写入研究记忆 id=%d, topic='%s'", postgres_id, topic[:50]
        )
        return postgres_id
    except Exception as e:
        logger.error("PostgreSQL: 写入失败 - %s", e)
        return None


def get_research_by_id(postgres_id: int) -> dict[str, Any] | None:
    """根据 id 查询研究记忆完整记录。"""
    try:
        conn = _get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            "SELECT id, topic, summary, full_report_excerpt, created_at "
            "FROM research_memory WHERE id = %s",
            (postgres_id,),
        )
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        return dict(row) if row else None
    except Exception as e:
        logger.error("PostgreSQL: 查询失败 - %s", e)
        return None
