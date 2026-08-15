"""单元测试：MemoryWriter 写入失败容错逻辑。

DESIGN.md 3.5 节要求：
- 写入失败不阻塞主流程（仅记录日志）
- Postgres 与 Chroma 数据一致性
"""

import asyncio
import os
import sys
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestMemoryWriterErrorHandling:
    """测试 MemoryWriter 的错误处理。"""

    @pytest.mark.asyncio
    async def test_postgres_failure_does_not_block(self):
        """PostgreSQL 写入失败时不应抛异常。"""
        with patch(
            "agent.nodes.memory_writer.save_research", side_effect=Exception("PG 连接失败")
        ):
            from agent.nodes.memory_writer import memory_writer_node

            state = {
                "research_topic": "测试主题",
                "research_summary": "测试摘要",
                "final_report": "测试报告",
            }
            # 不应抛异常
            result = await memory_writer_node(state)
            assert result == {}, "PG 写入失败时应返回空字典"

    @pytest.mark.asyncio
    async def test_chroma_failure_does_not_block(self):
        """Chroma 写入失败时不应抛异常（PostgreSQL 已写入）。"""
        with patch("agent.nodes.memory_writer.save_research", return_value=42):
            with patch(
                "agent.nodes.memory_writer.add_research_vector",
                side_effect=Exception("Chroma 连接失败"),
            ):
                from agent.nodes.memory_writer import memory_writer_node

                state = {
                    "research_topic": "测试主题",
                    "research_summary": "测试摘要",
                    "final_report": "测试报告",
                }
                # 不应抛异常
                result = await memory_writer_node(state)
                assert result == {}, "Chroma 写入失败时应返回空字典"

    @pytest.mark.asyncio
    async def test_empty_topic_skips_write(self):
        """topic 为空时应跳过写入。"""
        from agent.nodes.memory_writer import memory_writer_node

        state = {
            "research_topic": "",
            "research_summary": "摘要",
            "final_report": "报告",
        }
        result = await memory_writer_node(state)
        assert result == {}, "空 topic 应跳过写入"

    @pytest.mark.asyncio
    async def test_empty_summary_skips_write(self):
        """summary 为空时应跳过写入。"""
        from agent.nodes.memory_writer import memory_writer_node

        state = {
            "research_topic": "主题",
            "research_summary": "",
            "final_report": "报告",
        }
        result = await memory_writer_node(state)
        assert result == {}, "空 summary 应跳过写入"

    @pytest.mark.asyncio
    async def test_successful_write_calls_pg_then_chroma(self):
        """成功写入时应先写 PostgreSQL 再写 Chroma（顺序一致性）。"""
        with patch(
            "agent.nodes.memory_writer.save_research", return_value=99
        ) as mock_pg:
            with patch(
                "agent.nodes.memory_writer.add_research_vector", return_value=True
            ) as mock_chroma:
                from agent.nodes.memory_writer import memory_writer_node

                state = {
                    "research_topic": "主题",
                    "research_summary": "摘要",
                    "final_report": "报告内容",
                }
                await memory_writer_node(state)

                # 验证 PostgreSQL 先写入
                mock_pg.assert_called_once()
                # 验证 Chroma 后写入，且附带 postgres_id
                mock_chroma.assert_called_once()
                call_args = mock_chroma.call_args
                assert call_args.kwargs.get("postgres_id") == 99 or call_args[1].get("postgres_id") == 99
