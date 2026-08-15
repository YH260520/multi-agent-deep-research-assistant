"""Pydantic models for memory and shared data structures."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """子任务类型：全新领域调研 vs 基于历史结论的验证"""

    NEW = "NEW"
    VERIFY_EXISTING = "VERIFY_EXISTING"


class TodoStatus(str, Enum):
    """子任务执行状态"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class PriorResearchItem(BaseModel):
    """历史研究记忆条目（从 Chroma + PostgreSQL 检索）"""

    topic: str = Field(description="历史研究主题")
    summary: str = Field(description="历史研究摘要结论")
    similarity_score: float = Field(description="与当前主题的语义相似度")
    created_at: datetime = Field(description="历史研究创建时间")
    postgres_id: Optional[int] = Field(
        default=None, description="PostgreSQL 记录主键"
    )


class TodoItem(BaseModel):
    """子任务清单条目"""

    content: str = Field(description="子任务描述")
    task_type: TaskType = Field(
        default=TaskType.NEW, description="任务类型：NEW / VERIFY_EXISTING"
    )
    status: TodoStatus = Field(
        default=TodoStatus.PENDING, description="执行状态"
    )


class ResearchNote(BaseModel):
    """单个子任务的检索产出"""

    task_index: int = Field(description="对应 todo_list 中的索引")
    content: str = Field(description="提取的关键信息")
    sources: list[str] = Field(
        default_factory=list, description="来源 URL 列表"
    )


class CriticFeedback(BaseModel):
    """审校节点结构化输出"""

    sufficient: bool = Field(description="信息是否充分")
    gaps: list[str] = Field(
        default_factory=list, description="信息缺口描述列表"
    )
