"""集成测试：记忆闭环"写入->检索->注入"逻辑。

使用 mock 模拟 LLM 和数据库调用，验证记忆写入和检索的完整闭环。
"""

import asyncio
import os
import sys
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestMemoryLoop:
    """测试"写入->检索->注入"记忆闭环。"""

    @pytest.mark.asyncio
    async def test_write_then_retrieve_returns_matching_memory(self):
        """写入研究记忆后，检索相同主题应返回该记忆。"""
        from agent.nodes.memory_writer import memory_writer_node
        from agent.nodes.memory_retriever import memory_retriever_node

        topic = "2025年国产大模型推理成本对比"
        summary = "国产大模型推理成本对比研究发现Qwen3性价比最高。"

        # Step 1: 写入记忆
        with patch("agent.nodes.memory_writer.save_research", return_value=1) as mock_pg:
            with patch("agent.nodes.memory_writer.add_research_vector", return_value=True):
                write_result = await memory_writer_node(
                    {
                        "research_topic": topic,
                        "research_summary": summary,
                        "final_report": "报告内容",
                    }
                )

        assert mock_pg.called, "应调用 PostgreSQL 写入"
        mock_pg.assert_called_once_with(
            topic=topic, summary=summary, full_report_excerpt="报告内容"
        )

        # Step 2: 检索记忆（mock Chroma 返回匹配结果）
        mock_chroma_result = [
            {
                "document": f"{topic}\n{summary}",
                "metadata": {"postgres_id": 1, "topic": topic, "created_at": "2025-08-14T16:00:00"},
                "similarity_score": 0.85,
            }
        ]

        with patch("agent.nodes.memory_retriever.query_similar_research", return_value=mock_chroma_result):
            with patch("agent.nodes.memory_retriever.get_research_by_id") as mock_pg_get:
                mock_pg_get.return_value = {
                    "id": 1,
                    "topic": topic,
                    "summary": summary,
                    "full_report_excerpt": None,
                    "created_at": datetime(2025, 8, 14, 16, 0, 0),
                }
                retrieve_result = await memory_retriever_node(
                    {"research_topic": topic}
                )

        prior_context = retrieve_result.get("prior_research_context", [])
        assert len(prior_context) == 1, "应检索到 1 条历史记忆"
        assert prior_context[0].topic == topic
        assert prior_context[0].summary == summary
        assert prior_context[0].similarity_score == 0.85
        assert prior_context[0].postgres_id == 1

    @pytest.mark.asyncio
    async def test_first_run_no_history_returns_empty(self):
        """首次运行（无历史数据）应返回空列表，不报错。"""
        from agent.nodes.memory_retriever import memory_retriever_node

        with patch("memory.vector_store.query_similar_research", return_value=[]):
            result = await memory_retriever_node(
                {"research_topic": "全新研究主题"}
            )

        prior_context = result.get("prior_research_context", [])
        assert prior_context == [], "首次运行应返回空列表"

    @pytest.mark.asyncio
    async def test_low_similarity_filtered_out(self):
        """低相似度结果不应注入 prior_research_context。"""
        from agent.nodes.memory_retriever import memory_retriever_node

        # query_similar_research 已过滤低相似度，返回空
        with patch("memory.vector_store.query_similar_research", return_value=[]):
            result = await memory_retriever_node(
                {"research_topic": "完全不相关的主题"}
            )

        prior_context = result.get("prior_research_context", [])
        assert prior_context == [], "低相似度结果应被过滤"

    @pytest.mark.asyncio
    async def test_pg_query_failure_graceful_degradation(self):
        """PostgreSQL 查询失败时应优雅跳过该条记忆。"""
        from agent.nodes.memory_retriever import memory_retriever_node

        mock_chroma_result = [
            {
                "document": "历史研究",
                "metadata": {"postgres_id": 999, "topic": "历史", "created_at": "2025-01-01"},
                "similarity_score": 0.9,
            }
        ]

        with patch("memory.vector_store.query_similar_research", return_value=mock_chroma_result):
            with patch(
                "memory.postgres_store.get_research_by_id", return_value=None
            ):
                result = await memory_retriever_node(
                    {"research_topic": "测试"}
                )

        prior_context = result.get("prior_research_context", [])
        assert len(prior_context) == 0, "PG 查询失败时应跳过该条"
