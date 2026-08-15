"""Tavily Search API 工具封装。

DESIGN.md 要求：网络检索使用 Tavily Search API。
提供 LangChain 兼容的工具函数，供 Researcher 子智能体调用。
"""

import logging
import os
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_tavily_client = None


def _get_tavily_client():
    """延迟初始化 TavilyClient，避免未配置 key 时报错。"""
    global _tavily_client
    if _tavily_client is None:
        from tavily import TavilyClient

        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY 未配置，请在 .env 中设置 Tavily API Key"
            )
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
) -> dict[str, Any]:
    """运行网络搜索，返回检索结果。

    Args:
        query: 搜索查询词
        max_results: 最大返回结果数（默认 5）
        topic: 搜索类型 - general / news / finance
        include_raw_content: 是否包含原始网页内容

    Returns:
        包含 results 列表的字典，每项含 title/url/content/score
    """
    client = _get_tavily_client()
    logger.info("Tavily 检索: query='%s', max_results=%d", query, max_results)
    results = client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )
    logger.info(
        "Tavily 返回 %d 条结果", len(results.get("results", []))
    )
    return results
