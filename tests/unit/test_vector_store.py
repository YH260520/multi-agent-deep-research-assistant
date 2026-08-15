"""单元测试：向量存储相似度过滤逻辑。

DESIGN.md 3.5 节要求：
- 相似度阈值可配置（默认 0.75），低于阈值的历史记录不注入上下文
- 首次运行无历史数据时优雅处理（返回空列表）
"""

import os
import sys
import tempfile
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.vector_store import add_research_vector, query_similar_research


class TestSimilarityFiltering:
    """测试相似度阈值过滤逻辑。"""

    def test_empty_collection_returns_empty_list(self):
        """空集合应返回空列表，不报错。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 0
            mock_get.return_value = mock_collection

            results = query_similar_research("任何主题")
            assert results == [], f"空集合应返回空列表，得到 {results}"

    def test_high_similarity_passes_threshold(self):
        """相似度 >= 阈值的结果应保留。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 1
            # Chroma distance = 1 - similarity，所以 similarity=0.9 -> distance=0.1
            mock_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"postgres_id": 1, "topic": "test", "created_at": "2025-01-01"}]],
                "distances": [[0.1]],  # similarity = 0.9
            }
            mock_get.return_value = mock_collection

            results = query_similar_research("test query", similarity_threshold=0.75)
            assert len(results) == 1, f"应保留 1 条结果，得到 {len(results)}"
            assert results[0]["similarity_score"] == pytest.approx(0.9)

    def test_low_similarity_filtered_out(self):
        """相似度 < 阈值的结果应被过滤。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 1
            # similarity = 0.5 < 0.75 阈值
            mock_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"postgres_id": 1, "topic": "test", "created_at": "2025-01-01"}]],
                "distances": [[0.5]],  # similarity = 0.5
            }
            mock_get.return_value = mock_collection

            results = query_similar_research("test query", similarity_threshold=0.75)
            assert len(results) == 0, f"应过滤掉低相似度结果，得到 {len(results)}"

    def test_mixed_similarity_results(self):
        """混合相似度结果：只保留 >= 阈值的。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 3
            mock_collection.query.return_value = {
                "documents": [["doc1", "doc2", "doc3"]],
                "metadatas": [
                    [
                        {"postgres_id": 1, "topic": "t1", "created_at": "2025-01-01"},
                        {"postgres_id": 2, "topic": "t2", "created_at": "2025-02-01"},
                        {"postgres_id": 3, "topic": "t3", "created_at": "2025-03-01"},
                    ]
                ],
                "distances": [[0.05, 0.3, 0.8]],  # similarities: 0.95, 0.7, 0.2
            }
            mock_get.return_value = mock_collection

            results = query_similar_research("test query", similarity_threshold=0.75)
            assert len(results) == 1, f"应只保留 1 条 (sim=0.95)，得到 {len(results)}"
            assert results[0]["metadata"]["postgres_id"] == 1

    def test_custom_threshold(self):
        """自定义阈值应生效。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 1
            mock_collection.query.return_value = {
                "documents": [["doc1"]],
                "metadatas": [[{"postgres_id": 1, "topic": "test", "created_at": "2025-01-01"}]],
                "distances": [[0.4]],  # similarity = 0.6
            }
            mock_get.return_value = mock_collection

            # 阈值 0.5 时应保留
            results = query_similar_research("test", similarity_threshold=0.5)
            assert len(results) == 1

            # 阈值 0.7 时应过滤
            results = query_similar_research("test", similarity_threshold=0.7)
            assert len(results) == 0

    def test_query_error_returns_empty_list(self):
        """查询出错时应返回空列表，不抛异常。"""
        with patch("memory.vector_store._get_collection") as mock_get:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 1
            mock_collection.query.side_effect = Exception("模拟错误")
            mock_get.return_value = mock_collection

            results = query_similar_research("test")
            assert results == [], "查询出错应返回空列表"
