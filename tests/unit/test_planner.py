"""单元测试：Planner 任务类型解析工具函数。"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.nodes.planner import _parse_task_type, _parse_todos_to_items
from memory.schema import TaskType, TodoStatus


class TestParseTaskType:
    """测试任务描述中的 task_type 标记解析。"""

    def test_new_type_parsed(self):
        task_type, desc = _parse_task_type("[NEW] 调研大模型定价")
        assert task_type == TaskType.NEW
        assert desc == "调研大模型定价"

    def test_verify_existing_type_parsed(self):
        task_type, desc = _parse_task_type(
            "[VERIFY_EXISTING] 验证历史结论是否成立"
        )
        assert task_type == TaskType.VERIFY_EXISTING
        assert desc == "验证历史结论是否成立"

    def test_no_marker_defaults_to_new(self):
        task_type, desc = _parse_task_type("没有标记的任务描述")
        assert task_type == TaskType.NEW
        assert desc == "没有标记的任务描述"

    def test_whitespace_handled(self):
        task_type, desc = _parse_task_type("  [NEW]  带空格的任务  ")
        assert task_type == TaskType.NEW
        assert desc == "带空格的任务"

    def test_invalid_marker_defaults_to_new(self):
        task_type, desc = _parse_task_type("[UNKNOWN] 未知标记")
        assert task_type == TaskType.NEW
        assert desc == "[UNKNOWN] 未知标记"


class TestParseTodosToItems:
    """测试 todo 字典列表到 TodoItem 列表的转换。"""

    def test_parse_mixed_todos(self):
        raw_todos = [
            {"content": "[NEW] 任务1"},
            {"content": "[VERIFY_EXISTING] 任务2"},
            {"description": "[NEW] 任务3"},  # 兼容 description 键
        ]
        items = _parse_todos_to_items(raw_todos)
        assert len(items) == 3
        assert items[0].task_type == TaskType.NEW
        assert items[0].content == "任务1"
        assert items[1].task_type == TaskType.VERIFY_EXISTING
        assert items[1].content == "任务2"
        assert items[2].content == "任务3"

    def test_empty_list(self):
        items = _parse_todos_to_items([])
        assert items == []

    def test_all_default_to_new_without_markers(self):
        raw_todos = [{"content": "无标记任务1"}, {"content": "无标记任务2"}]
        items = _parse_todos_to_items(raw_todos)
        assert all(item.task_type == TaskType.NEW for item in items)

    def test_all_start_pending(self):
        raw_todos = [{"content": "[NEW] 任务"}]
        items = _parse_todos_to_items(raw_todos)
        assert all(item.status == TodoStatus.PENDING for item in items)
