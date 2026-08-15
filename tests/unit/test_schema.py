"""单元测试：Pydantic 状态模型和数据结构。"""

import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.schema import (
    CriticFeedback,
    PriorResearchItem,
    ResearchNote,
    TaskType,
    TodoItem,
    TodoStatus,
)


class TestTaskType:
    """测试任务类型枚举。"""

    def test_new_type(self):
        assert TaskType.NEW.value == "NEW"

    def test_verify_existing_type(self):
        assert TaskType.VERIFY_EXISTING.value == "VERIFY_EXISTING"

    def test_from_string(self):
        assert TaskType("NEW") == TaskType.NEW
        assert TaskType("VERIFY_EXISTING") == TaskType.VERIFY_EXISTING


class TestTodoStatus:
    """测试任务状态枚举。"""

    def test_pending(self):
        assert TodoStatus.PENDING.value == "pending"

    def test_in_progress(self):
        assert TodoStatus.IN_PROGRESS.value == "in_progress"

    def test_completed(self):
        assert TodoStatus.COMPLETED.value == "completed"


class TestTodoItem:
    """测试子任务条目模型。"""

    def test_default_values(self):
        item = TodoItem(content="测试任务")
        assert item.content == "测试任务"
        assert item.task_type == TaskType.NEW
        assert item.status == TodoStatus.PENDING

    def test_verify_existing_type(self):
        item = TodoItem(
            content="验证历史结论",
            task_type=TaskType.VERIFY_EXISTING,
        )
        assert item.task_type == TaskType.VERIFY_EXISTING

    def test_status_transition(self):
        item = TodoItem(content="测试任务")
        assert item.status == TodoStatus.PENDING

        updated = item.model_copy(update={"status": TodoStatus.COMPLETED})
        assert updated.status == TodoStatus.COMPLETED
        assert item.status == TodoStatus.PENDING  # 原始不变


class TestResearchNote:
    """测试研究笔记模型。"""

    def test_basic_note(self):
        note = ResearchNote(
            task_index=0,
            content="研究发现...",
            sources=["https://example.com"],
        )
        assert note.task_index == 0
        assert note.content == "研究发现..."
        assert len(note.sources) == 1

    def test_empty_sources(self):
        note = ResearchNote(task_index=1, content="无来源")
        assert note.sources == []


class TestCriticFeedback:
    """测试审校反馈模型。"""

    def test_sufficient(self):
        feedback = CriticFeedback(sufficient=True, gaps=[])
        assert feedback.sufficient is True
        assert feedback.gaps == []

    def test_insufficient_with_gaps(self):
        feedback = CriticFeedback(
            sufficient=False,
            gaps=["缺口1", "缺口2"],
        )
        assert feedback.sufficient is False
        assert len(feedback.gaps) == 2


class TestPriorResearchItem:
    """测试历史研究记忆条目模型。"""

    def test_basic_item(self):
        item = PriorResearchItem(
            topic="历史研究主题",
            summary="历史研究摘要",
            similarity_score=0.85,
            created_at=datetime(2025, 1, 15),
            postgres_id=42,
        )
        assert item.topic == "历史研究主题"
        assert item.similarity_score == 0.85
        assert item.postgres_id == 42

    def test_optional_postgres_id(self):
        item = PriorResearchItem(
            topic="测试",
            summary="摘要",
            similarity_score=0.9,
            created_at=datetime(2025, 1, 1),
        )
        assert item.postgres_id is None
