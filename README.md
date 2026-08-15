# Multi-Agent Deep Research Assistant

多智能体深度研究系统 —— 自主任务规划、多智能体并行协作、自我反思纠错循环、跨会话长期记忆复用。

## 项目概述

用户输入一个研究主题（如"2025年国产大模型推理成本对比"），系统自主完成：检索历史相关研究作为先验知识 → 拆解子任务（识别哪些内容已有历史结论、哪些是全新领域）→ 并行检索多源信息 → 交叉验证事实 → 撰写结构化报告（带引用）→ 人工审核关键结论 → 将本次研究摘要沉淀为新的长期记忆 → 输出最终报告。

核心设计理念：系统"越用越聪明"——不是每次任务都从零开始，而是自动复用历史研究成果，避免重复劳动，并能在新任务中主动提示"哪些内容此前已有结论、哪些是全新领域"。

### 核心能力

| 能力 | 说明 |
|------|------|
| **自主任务规划** | Planner 使用 DeepAgents `write_todos` 工具将研究主题拆解为结构化子任务 |
| **多智能体并行协作** | Supervisor 通过 `asyncio.gather` 并行调度多个 Researcher 子智能体（隔离上下文） |
| **自我反思纠错循环** | Critic 审校信息完整性，不充分时自动生成补充检索任务打回 Supervisor（最多2轮） |
| **引用溯源强制约束** | 每条研究结论必须附带来源 URL，报告需标注引用编号 |
| **HITL 人机协同** | 报告定稿前 `interrupt()` 暂停，人工可批准或携带修改意见拒绝重新生成 |
| **跨会话长期记忆** | 研究摘要写入 PostgreSQL + Chroma，后续相同主题自动检索历史结论复用 |
| **流式思考过程展示** | `astream` 实时展示当前处于哪个阶段（检索历史记忆/规划中/检索中/审校中/写作中） |

## 技术栈

| 类别 | 技术选型 | 说明 |
|------|----------|------|
| 编排框架 | LangGraph + DeepAgents | DeepAgents 作为智能体脚手架（write_todos 规划工具、虚拟文件系统、子智能体生成） |
| LLM | LangChain OpenAI 兼容接口 | 预留 `base_url` / `api_key` 配置，默认接入 Qwen（DashScope 兼容模式） |
| 网络检索 | Tavily Search API | 提供 `internet_search` 工具供 Researcher 子智能体调用 |
| 结构化输出 | Pydantic v2 | 研究计划、检索结果、审校结论、记忆摘要均需结构化 schema 约束 |
| 长期记忆存储 | PostgreSQL | 结构化存储 topic / summary / 时间戳等全量数据 |
| 长期记忆检索 | Chroma | 向量存储，仅存 embedding + 指向 Postgres 记录的主键 |
| 文本向量化 | DashScope TextEmbedding | `text-embedding-v3` 模型，与 LLM 可使用同一 base_url |
| 可观测性 | LangSmith 追踪 | 预留环境变量，不要求默认开启 |
| 测试 | pytest + pytest-asyncio | 分层测试：单元测试 / 集成测试 |
| Python | 3.12+ | 异步优先（async/await），环境变量用 python-dotenv 管理 |

## 架构设计

### 完整流程图

```
用户输入研究主题
      ↓
[MemoryRetriever 节点]
      1. 将 research_topic 向量化
      2. 在 Chroma 中检索 Top-K（K=3）语义相似的历史研究记录
      3. 过滤：仅保留 cosine similarity > 0.75 的结果
      4. 根据 Chroma 返回的 postgres_id，从 PostgreSQL 查询完整 summary
      5. 将结果结构化为 prior_research_context 写入 state
      ↓
[Planner 节点]
      使用 DeepAgents write_todos 生成子任务清单
      prompt 中注入 prior_research_context，对子任务分类：
        - 历史已有结论 → task_type=VERIFY_EXISTING（轻量验证）
        - 全新领域 → task_type=NEW（完整调研）
      ↓
[Supervisor 节点]
      asyncio.gather 并行分发 N 个 Researcher 子智能体（隔离上下文）
      ↓ (并行)
[Researcher 子智能体 × N]
      - task_type=NEW：完整检索流程
      - task_type=VERIFY_EXISTING：携带历史结论作为参照，验证时效性
      调用 Tavily 检索 → 提取关键信息 → 写入虚拟文件系统 + 来源 URL
      ↓
[Critic 节点]
      读取所有研究产出 → 检查事实矛盾/信息缺口/引用完整性
      → 结构化输出 {sufficient: bool, gaps: list[str]}
      ↓
   sufficient=False → 打回 Supervisor，针对 gaps 生成补充检索任务（最多2轮）
      ↓
   sufficient=True（或达到循环上限，注明局限性）
      ↓
[Writer 节点]
      整合所有研究素材 → 生成 Markdown 报告
      - 每个结论标注引用编号 [N]
      - 参考文献含完整 URL
      - 若信息有局限性，在报告中注明
      ↓
[HITL 检查点]
      LangGraph interrupt() 暂停 → 展示报告草稿
      ↓
   approved=True → Summarizer → MemoryWriter → 输出最终报告
   approved=False → 携带 feedback 打回 Writer 重新生成
      ↓
[Summarizer 节点]
      将 final_report 压缩为 200 字以内摘要
      ↓
[MemoryWriter 节点]
      1. 先写 PostgreSQL research_memory 表，获取自增 id
      2. 再写 Chroma，metadata 附带 postgres_id
      3. 写入失败仅记录日志，不阻塞报告输出
      ↓
输出最终报告
```

### 状态模型（LangGraph State）

系统全局状态基于 `TypedDict`，核心字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `research_topic` | `str` | 原始研究主题 |
| `prior_research_context` | `list[PriorResearchItem]` | 从历史记忆检索到的先验知识 |
| `todo_list` | `list[TodoItem]` | 子任务清单，每项带 `task_type`（NEW / VERIFY_EXISTING） |
| `research_notes` | `list[ResearchNote]` | 每个子任务的检索产出 + 来源列表 |
| `critic_feedback` | `CriticFeedback` | 审校结果（sufficient / gaps） |
| `iteration_count` | `int` | Critic 循环计数（上限 2） |
| `draft_report` / `final_report` | `Optional[str]` | 报告草稿与终稿 |
| `research_summary` | `Optional[str]` | Summarizer 产出的 200 字摘要 |
| `hitl_status` | `str` | 中断状态：pending / approved / rejected |
| `hitl_feedback` | `Optional[str]` | 人工拒绝时提供的修改意见 |

### PostgreSQL 表结构

```sql
CREATE TABLE research_memory (
    id SERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    full_report_excerpt TEXT,           -- 可选：存报告前N字符
    created_at TIMESTAMP DEFAULT NOW()
);
```

### Chroma Collection 设计

- Collection 名称：`research_memory_vectors`
- 向量化文本：`f"{topic}\n{summary}"`（topic 和 summary 拼接后统一向量化）
- Metadata：`{"postgres_id": int, "topic": str, "created_at": str}`
- 持久化目录：`CHROMA_PERSIST_DIR` 环境变量指定（默认 `./chroma_db`）

### 关键设计要求

1. **引用溯源强制约束** — Researcher 产出的每条信息必须附带来源 URL，Writer 每个结论句后必须有引用标记
2. **反思循环有边界** — Critic 打回最多 2 次，超过后即使信息不完整也进入 Writer 并注明"信息局限性"
3. **并行检索** — 多个 Researcher 使用 `asyncio.gather` 真正并行执行，日志中体现并行耗时对比
4. **HITL 完整闭环** — 支持人工拒绝 → 携带修改意见 → Writer 重新生成 → 再次审核
5. **相似度阈值可配置** — 默认 0.75，通过 `MEMORY_SIMILARITY_THRESHOLD` 环境变量调整
6. **写入失败不阻塞主流程** — MemoryWriter 写入失败仅记录日志，不抛异常中断报告输出
7. **Postgres 与 Chroma 数据一致性** — 先写 Postgres 拿到自增 id，再写 Chroma 附带该 id，避免悬空指针
8. **首次运行优雅降级** — MemoryRetriever 在集合为空时返回空列表，不报错

## 环境配置与安装

### 前置要求

- Python 3.12+
- PostgreSQL（用于长期记忆存储）
- DashScope API Key（用于 LLM 和 Embedding，可替换为其他 OpenAI 兼容 API）
- Tavily API Key（用于网络检索）

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/yourname/multi-agent-deep-research-assistant.git
cd multi-agent-deep-research-assistant

# 2. 创建虚拟环境
python -m venv .venv

# 3. 激活虚拟环境
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 4. 安装依赖
pip install langgraph langchain langchain-openai deepagents pydantic python-dotenv \
            tavily-python chromadb psycopg2-binary

# 5. 安装开发依赖（测试用）
pip install pytest pytest-asyncio
```

### 环境变量配置

复制 `.env.example` 为 `.env` 并填写配置：

```bash
cp .env.example .env
```

`.env` 文件内容说明：

```ini
# ===== LLM 配置 =====
OPENAI_API_KEY=sk-your-dashscope-api-key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

# ===== Tavily 搜索 =====
TAVILY_API_KEY=tvly-your-tavily-api-key

# ===== PostgreSQL（长期记忆存储）=====
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=research_memory
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your-password

# ===== Chroma（向量存储）=====
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=research_memory_vectors

# ===== Embedding（DashScope TextEmbedding）=====
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_API_KEY=sk-your-dashscope-api-key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# ===== 记忆配置 =====
MEMORY_SIMILARITY_THRESHOLD=0.75

# ===== LangSmith（可选）=====
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=deep-research-agent
```

### 初始化数据库

首次运行前需在 PostgreSQL 中创建数据库和表：

```sql
CREATE DATABASE research_memory;

\c research_memory;

CREATE TABLE research_memory (
    id SERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    full_report_excerpt TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);
```

也可通过 Python 脚本初始化：

```python
from memory.postgres_store import init_db
init_db()
```

## 使用指南

### CLI 交互式运行

```bash
# 方式1：直接传入研究主题
python main.py "2025年国产大模型推理成本对比"

# 方式2：交互式输入
python main.py
# > 请输入研究主题: 2025年国产大模型推理成本对比
```

运行后系统将依次执行各阶段，终端实时显示当前阶段进度：

```
============================================================
研究主题: 2025年国产大模型推理成本对比
============================================================

[启动] 开始深度研究流程...

============================================================
  >> 当前阶段: 检索历史记忆中（从 Chroma 检索相关历史研究）
============================================================

============================================================
  >> 当前阶段: 规划中（生成子任务清单）
============================================================

============================================================
  >> 当前阶段: 并行检索中（多 Researcher 子智能体并行）
============================================================

============================================================
  >> 当前阶段: 审校中（检查信息完整性）
============================================================

============================================================
  >> 当前阶段: 写作中（整合研究素材生成报告）
============================================================

============================================================
报告草稿待审核（HITL 检查点）:
============================================================
# 2025年国产大模型推理成本对比
...（报告内容）...

请选择操作:
  1. 批准报告 (approved)
  2. 拒绝并要求修改 (rejected)
请输入 1 或 2:
```

### 编程式调用

```python
import asyncio
from langgraph.types import Command
from agent.graph import build_graph
import uuid

async def run_research(topic: str):
    app = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "research_topic": topic,
        "prior_research_context": [],
        "todo_list": [],
        "research_notes": [],
        "critic_feedback": None,
        "iteration_count": 0,
        "draft_report": None,
        "final_report": None,
        "research_summary": None,
        "hitl_status": "pending",
        "hitl_feedback": None,
        "messages": [],
    }

    # 运行到 HITL interrupt 暂停
    result = await app.ainvoke(initial_state, config=config)

    # 获取报告草稿
    draft = result.get("draft_report")

    # 批准报告
    result = await app.ainvoke(
        Command(resume={"approved": True, "feedback": ""}),
        config=config,
    )
    # 或拒绝并要求修改
    # result = await app.ainvoke(
    #     Command(resume={"approved": False, "feedback": "请增加具体价格数据"}),
    #     config=config,
    # )

    return result

# 运行
result = asyncio.run(run_research("2025年国产大模型推理成本对比"))
print(result.get("final_report"))
```

### 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 仅运行单元测试
python -m pytest tests/unit/ -v

# 仅运行集成测试
python -m pytest tests/integration/ -v
```

### 长期记忆验证

**首次运行**（无历史记忆）：
```bash
python main.py "2025年国产大模型推理成本对比"
# 日志显示: MemoryRetriever: 无匹配历史记忆，prior_research_context 为空
# 所有子任务均为 NEW 类型
```

**再次运行相同主题**（有历史记忆）：
```bash
python main.py "2025年国产大模型推理成本对比"
# 日志显示: MemoryRetriever: 检索到 1 条历史记忆
# Planner 生成的 todo_list 中出现 task_type=VERIFY_EXISTING 的任务
```

**完全不相关的新主题**：
```bash
python main.py "日本料理的历史演变"
# prior_research_context 为空，不影响正常研究流程
```

## 目录结构

```
deep-research-agent/
├── agent/
│   ├── graph.py                     # 主图定义（8节点完整链路）
│   ├── state.py                     # LangGraph 状态模型
│   ├── deep_agent_config.py         # DeepAgents + LLM 配置
│   └── nodes/
│       ├── memory_retriever.py      # 历史记忆检索节点
│       ├── planner.py               # 规划节点（write_todos + 历史记忆注入）
│       ├── supervisor.py            # 任务分发与并行调度
│       ├── researcher.py             # 检索子智能体（NEW/VERIFY_EXISTING）
│       ├── critic.py                # 审校与反思循环
│       ├── writer.py                # 报告生成（引用溯源）
│       ├── hitl.py                  # HITL interrupt 检查点
│       ├── summarizer.py            # 研究摘要生成
│       └── memory_writer.py         # 长期记忆持久化
├── memory/
│   ├── postgres_store.py            # PostgreSQL 连接与 CRUD
│   ├── vector_store.py              # Chroma 客户端封装（增/查/相似度过滤）
│   └── schema.py                    # PriorResearchItem 等 Pydantic 模型
├── tools/
│   └── web_search.py                # Tavily 检索工具封装
├── prompt/
│   ├── planner.py                   # 规划提示词模板（含历史记忆注入）
│   ├── researcher.py                # Researcher 提示词
│   ├── critic.py                    # 审校提示词
│   └── writer.py                    # 报告写作提示词
├── tests/
│   ├── unit/
│   │   ├── test_schema.py           # 状态模型单测
│   │   ├── test_planner.py          # 任务类型解析单测
│   │   ├── test_vector_store.py     # 相似度过滤逻辑单测
│   │   └── test_memory_writer.py    # 写入容错单测
│   └── integration/
│       └── test_memory_loop.py      # "写入→检索→注入"闭环测试
├── config.py                        # 全局配置（环境变量读取）
├── main.py                          # CLI 入口
├── .env.example                     # 环境变量模板
├── pyproject.toml                   # 项目元数据与依赖
└── DESIGN.md                        # 设计文档
```

## 配置参数说明

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `OPENAI_API_KEY` | - | LLM API Key（DashScope/OpenAI 兼容） |
| `OPENAI_BASE_URL` | - | LLM API 地址 |
| `LLM_MODEL` | `qwen-plus` | LLM 模型名称 |
| `TAVILY_API_KEY` | - | Tavily 搜索 API Key |
| `POSTGRES_HOST` | `localhost` | PostgreSQL 主机地址 |
| `POSTGRES_PORT` | `5432` | PostgreSQL 端口 |
| `POSTGRES_DB` | `research_memory` | PostgreSQL 数据库名 |
| `POSTGRES_USER` | `postgres` | PostgreSQL 用户名 |
| `POSTGRES_PASSWORD` | - | PostgreSQL 密码 |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Chroma 持久化目录 |
| `CHROMA_COLLECTION_NAME` | `research_memory_vectors` | Chroma Collection 名称 |
| `EMBEDDING_MODEL` | `text-embedding-v3` | Embedding 模型名称 |
| `EMBEDDING_API_KEY` | - | Embedding API Key |
| `EMBEDDING_BASE_URL` | - | Embedding API 地址 |
| `MEMORY_SIMILARITY_THRESHOLD` | `0.75` | 记忆检索相似度阈值 |
| `LANGSMITH_TRACING` | `false` | 是否开启 LangSmith 追踪 |

## 验收标准

### 主流程

- 输入研究主题，终端可见清晰的阶段进度提示（检索历史记忆/规划中/检索中/审校中/写作中）
- 最终报告每个关键结论都能追溯到具体 URL
- 能演示至少一次 Critic 打回重新检索的完整循环
- 能演示 HITL 拒绝报告后携带反馈重新生成的完整闭环
- 代码有类型注解和 docstring，关键节点有日志输出

### 长期记忆

- 首次运行某主题，成功写入 PostgreSQL 和 Chroma
- 再次运行相同主题，todo_list 中出现 `VERIFY_EXISTING` 任务，日志体现"检索到N条历史记忆，相似度X"
- 完全不相关的新主题，`prior_research_context` 为空，不影响正常流程
- 报告中若某结论来自历史记忆更新，有明确标注
- 记忆写入失败不影响报告正常输出（容错场景）

## 测试覆盖

共 39 个测试（35 单元 + 4 集成），全部通过：

| 测试文件 | 数量 | 覆盖内容 |
|----------|------|----------|
| `test_vector_store.py` | 6 | 空集合处理、高/低相似度过滤、混合结果、自定义阈值、错误处理 |
| `test_schema.py` | 14 | 枚举类型、Pydantic 模型字段与默认值 |
| `test_planner.py` | 9 | task_type 标记解析、todo 列表转换、状态初始化 |
| `test_memory_writer.py` | 5 | PG/Chroma 写入失败容错、空值跳过、写入顺序一致性 |
| `test_memory_loop.py` | 4 | 写入→检索闭环、首次运行空历史、低相似度过滤、PG 查询失败降级 |

## 许可证

MIT License
