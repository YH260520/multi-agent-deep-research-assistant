# 项目：Multi Agent Deep Research Assistant（多智能体深度研究系统）

## 一、项目背景与目标

这是我个人求职作品集的第二个 Agent 项目，第一个项目是基于 LangGraph 的电商客服 Agent
（已实现路由子图、RAG混合检索、HITL人机协同、长期记忆）。本项目要与第一个项目形成能力互补，
重点展示：**自主任务规划、多智能体协作、自我反思纠错循环、跨会话长期记忆复用**。

场景：用户输入一个研究主题（如"2025年国产大模型推理成本对比"），Agent 自主完成：
检索历史相关研究作为先验知识 → 拆解子任务（识别哪些内容已有历史结论、哪些是全新领域）→
并行检索多源信息 → 交叉验证事实 → 撰写结构化报告（带引用）→ 人工审核关键结论 →
将本次研究摘要沉淀为新的长期记忆 → 输出最终报告。

核心设计理念：系统"越用越聪明"——不是每次任务都从零开始，而是自动复用历史研究成果，
避免重复劳动，并能在新任务中主动提示"哪些内容此前已有结论、哪些是全新领域"。

## 二、技术栈约束（请严格遵循，不要引入其他框架）

- 编排框架：LangGraph + langchain-ai/deepagents（DeepAgents 作为智能体脚手架，
  复用其内置的 write\_todos 规划工具、虚拟文件系统、子智能体生成机制）
- LLM：通过 LangChain OpenAI 兼容接口调用（预留 base\_url/api\_key 配置，方便接入 Qwen 或其他模型）
- 网络检索：Tavily Search API（预留 TAVILY\_API\_KEY 环境变量）
- 结构化输出：Pydantic v2（研究计划、检索结果、审校结论、记忆摘要均需结构化 schema 约束）
- 长期记忆存储：本地 PostgreSQL（结构化存储 topic/summary/时间戳等全量数据）
- 长期记忆检索：本地 Chroma（向量存储，仅存 embedding + 指向 Postgres 记录的主键）
- 文本向量化：使用 Dashscope  TextEmbedding 接口（预留 EMBEDDING\_MODEL 配置，
  与 LLM 可使用同一 base\_url，保持配置一致性）
- 可观测性：LangSmith 追踪（预留环境变量，不要求默认开启）
- 测试：pytest + pytest-asyncio，参考单元/集成/e2e 分层
- Python 3.12+，异步优先（async/await），环境变量用 python-dotenv 管理

## 三、架构设计

### 3.1 节点与数据流

```
用户输入研究主题
      ↓
[MemoryRetriever 节点]
      1. 将 research_topic 向量化
      2. 在 Chroma 中检索 Top-K（K=3）语义相似的历史研究记录
      3. 过滤：仅保留 cosine similarity > 0.75 的结果
      4. 根据 Chroma 返回的 postgres_id，从 PostgreSQL 查询完整 summary
      5. 将结果结构化为 prior_research_context 写入 state
         （无匹配结果时 prior_research_context 为空列表，不影响后续流程）
      ↓
[Planner 节点]
      使用 DeepAgents 内置 write_todos 生成子任务清单，
      prompt 中必须包含 prior_research_context，并明确指令：
        - 若某子问题历史上已有结论，标注为"复用历史结论，仅做时效性验证"类型任务
          （生成轻量验证任务而非从零调研）
        - 若某子问题是全新领域，正常生成完整调研任务
        - 输出的 todo_list 中每项需带 task_type 字段：NEW / VERIFY_EXISTING
      ↓
[Supervisor 节点]  遍历任务清单，为每个子任务派生一个 Researcher 子智能体（隔离上下文）
      ↓ (并行)
[Researcher 子智能体 × N]
      - task_type=NEW：完整检索流程
      - task_type=VERIFY_EXISTING：检索时携带历史结论作为参照，
        重点验证是否有更新/矛盾信息，而非重新调研全部内容（可减少检索次数，体现效率提升）
      每个子智能体：调用 Tavily 检索 → 提取关键信息 → 写入虚拟文件系统
      （如 research/task_1.md），附带来源URL
      ↓
[Critic 节点]  读取所有子任务产出文件 → 检查：
              (a) 事实是否有矛盾  (b) 信息是否有明显缺口  (c) 引用是否齐全
              → 结构化输出 {sufficient: bool, gaps: list[str]}
      ↓
   sufficient=False → 打回 Supervisor，针对 gaps 生成补充检索任务（限制最多循环2次防止死循环）
      ↓
   sufficient=True
      ↓
[Writer 节点]  整合虚拟文件系统中的所有研究素材，生成结构化报告：
              - 每个结论必须标注来源（引用编号 + URL）
              - 输出 Markdown 格式，包含摘要/正文/参考文献
              - 若某结论复用/更新了历史研究，需在报告中注明
                "（此结论基于 YYYY-MM-DD 历史研究更新）"
      ↓
[HITL 检查点]  使用 LangGraph interrupt() 机制，报告定稿前暂停，
              展示报告草稿 + 关键结论列表，等待人工批准或要求修改
              （resume 时通过 Command(resume={"approved": bool, "feedback": str}) 注入决策）
      ↓
approved=True
      ↓
[Summarizer 节点]
      用 LLM 将 final_report 压缩为 200 字以内摘要（聚焦核心结论，不含引用细节）
      ↓
[MemoryWriter 节点]
      1. 将 {topic, summary, created_at} 写入 PostgreSQL research_memory 表
      2. 将 (topic + summary) 拼接文本向量化，连同 metadata
         {postgres_id, topic, created_at} 写入 Chroma
      3. 记录写入日志（成功/失败均需日志，失败不阻塞最终报告输出）
      ↓
输出最终报告

approved=False → 携带 feedback 打回 Writer 重新生成（不经过 Summarizer/MemoryWriter）
```

### 3.2 PostgreSQL 表结构

```sql
CREATE TABLE research_memory (
    id SERIAL PRIMARY KEY,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    full_report_excerpt TEXT,           -- 可选：存报告前N字符，便于人工回溯
    created_at TIMESTAMP DEFAULT NOW()
);
```

### 3.3 Chroma Collection 设计

- Collection 名称：`research_memory_vectors`
- 向量化文本：`f"{topic}\n{summary}"`（topic 和 summary 拼接后统一向量化）
- Metadata：`{"postgres_id": int, "topic": str, "created_at": str}`
- 持久化目录：本地磁盘（`CHROMA_PERSIST_DIR` 环境变量指定，默认 `./chroma_db`）

### 3.4 状态模型（Pydantic，作为 LangGraph State）

需要包含以下字段：

- `research_topic`：原始研究主题
- `prior_research_context: list[PriorResearchItem]`
  （每项包含 topic、summary、similarity\_score、created\_at）
- `todo_list`：子任务清单，每项带 task\_type（NEW / VERIFY\_EXISTING）及执行状态
- `research_notes`：每个子任务的检索产出 + 来源列表
- `critic_feedback`：审校结果（sufficient / gaps）
- `iteration_count`：Critic 循环计数，防止无限循环
- `draft_report` / `final_report`：报告草稿与终稿
- `research_summary`：Summarizer 节点产出，供 MemoryWriter 使用
- `hitl_status`：中断状态标记

### 3.5 关键设计要求

**主流程相关：**

1. **引用溯源强制约束**：Researcher 产出的每条信息必须附带来源 URL，
   Writer 生成报告时每个结论句后必须有引用标记，Critic 需要检查引用完整性并拒绝无来源的结论。
2. **反思循环有边界**：Critic 打回重新检索的循环最多执行2次，超过后即使信息不完整也进入 Writer，
   并在报告中注明"信息局限性"，避免无限循环消耗成本。
3. **并行检索**：多个 Researcher 子智能体必须真正并行执行（用 asyncio.gather 或
   LangGraph 的并行分支能力），不要串行调用，并在日志/追踪中体现并行耗时对比。
4. **HITL 不是摆设**：需要能真实演示"人工拒绝报告 → 携带修改意见 → Writer 重新生成"
   这个完整闭环，不能只做批准分支。
5. **流式展示思考过程**：用 astream\_events 展示当前处于哪个阶段
   （检索历史记忆/规划中/检索第N个子任务中/审校中/写作中），而不只是流式吐最终答案的 token。

**长期记忆相关：**
6\. **相似度阈值可配置**：默认 0.75，通过环境变量 `MEMORY_SIMILARITY_THRESHOLD` 调整，
低于阈值的历史记录不注入 Planner 上下文，避免无关记忆造成干扰。
7\. **记忆注入必须可追溯**：Planner prompt 中展示历史记忆时，需附带来源研究的日期，
便于模型判断"这个结论是否可能已过时"。
8\. **写入失败不阻塞主流程**：MemoryWriter 写入 Postgres/Chroma 失败时仅记录日志、
不抛异常中断报告输出（记忆功能是增强项，不是关键路径）。
9\. **Postgres 与 Chroma 数据一致性**：写入顺序为先写 Postgres 拿到自增 id，
再写 Chroma 附带该 id 作为 metadata，避免 Chroma 中出现指向不存在记录的悬空指针。
10\. **首次运行无历史数据**：MemoryRetriever 在 Chroma 集合为空或无匹配结果时，
需优雅处理（prior\_research\_context 为空列表），不能报错。

## 四、目录结构

```
deep-research-agent/
├── agent/
│   ├── graph.py                    # 主图定义（含记忆节点的完整链路）
│   ├── state.py                    # Pydantic 状态模型（含记忆相关字段）
│   ├── nodes/
│   │   ├── memory_retriever.py     # 历史记忆检索节点
│   │   ├── planner.py              # 规划节点（prompt 中注入历史记忆上下文）
│   │   ├── supervisor.py           # 任务分发与并行调度
│   │   ├── researcher.py           # 检索子智能体（支持 NEW/VERIFY_EXISTING）
│   │   ├── critic.py                # 审校与反思循环
│   │   ├── writer.py                # 报告生成（标注历史结论更新情况）
│   │   ├── summarizer.py           # 研究摘要生成
│   │   └── memory_writer.py        # 长期记忆持久化节点
│   └── deep_agent_config.py        # DeepAgents 初始化与子智能体配置
├── memory/
│   ├── postgres_store.py           # PostgreSQL 连接与 CRUD
│   ├── vector_store.py             # Chroma 客户端封装（增/查）
│   └── schema.py                   # PriorResearchItem 等 Pydantic 模型
├── tools/
│   └── web_search.py               # Tavily 检索工具封装
├── prompt/
│   ├── planner.py                  # 含历史记忆注入模板
│   ├── researcher.py
│   ├── critic.py
│   ├── writer.py
│   └── summarizer.py
├── api/                             # FastAPI 后端（可选，与项目一风格保持一致）
├── ui/                              # 简单前端展示研究过程（可选，Gradio 或 Streamlit）
├── tests/
│   ├── unit/
│   │   └── test_vector_store.py    # 相似度过滤逻辑单测
│   ├── integration/
│   │   └── test_memory_loop.py     # "写入→检索→注入"闭环测试
│   └── e2e/
├── main.py                          # CLI 入口，方便快速演示
├── run_server.py
├── .env.example                     # 含 TAVILY_API_KEY、POSTGRES_*、
│                                     # CHROMA_PERSIST_DIR、MEMORY_SIMILARITY_THRESHOLD、
│                                     # EMBEDDING_MODEL 等
└── README.md
```

## 五、分阶段开发计划（请按此顺序逐步实现，每阶段完成后我会验收再继续）

**阶段1**：搭建 DeepAgents 基础脚手架，跑通"输入主题 → Planner 生成 todo\_list"的最小链路，
不接检索工具、不接记忆功能，先用 mock 数据验证 write\_todos 机制。

**阶段2**：接入 Tavily 检索工具，实现单个 Researcher 子智能体的完整逻辑
（检索→提取→写入虚拟文件系统+来源记录），先跑通串行单任务版本。

**阶段3**：实现 Supervisor 的并行分发逻辑，验证多个 Researcher 子智能体真正并行执行。

**阶段4**：实现 Critic 节点及反思循环（含循环次数上限、条件边打回逻辑）。

**阶段5**：实现 Writer 节点，重点验证引用溯源机制是否生效。

**阶段6**：接入 HITL interrupt 机制，实现"批准/拒绝携带修改意见重新生成"完整闭环。

**阶段7**：补充 CLI/简单前端展示 + astream\_events 流式思考过程展示。

**阶段8**：搭建记忆基础设施——实现 PostgreSQL `research_memory` 表的连接与 CRUD
（memory/postgres\_store.py），实现 Chroma 客户端封装（写入向量、按相似度查询，
memory/vector\_store.py），编写单元测试验证相似度阈值过滤逻辑是否生效。

**阶段9**：接入记忆功能到主流程——实现 MemoryRetriever 节点接入流程最前端，验证
空历史/有历史两种情况；修改 Planner prompt 支持 task\_type=NEW/VERIFY\_EXISTING 分类；
修改 Researcher 验证 VERIFY\_EXISTING 类型任务确实减少了检索次数；实现 Summarizer +
MemoryWriter 节点接入 HITL 批准后的流程末端；修改 Writer prompt 验证报告中是否正确
标注了"基于历史研究更新"的字样。

**阶段10**：补充完整测试体系——单元测试（状态模型、工具函数、相似度过滤逻辑）、
集成测试（完整主流程 mock LLM 调用、"写入→检索→注入"记忆闭环测试）。

请先阅读并确认理解整体架构（含长期记忆功能），然后从阶段1开始逐步实现，
每完成一个阶段向我汇报进度和关键代码，不要一次性生成全部代码。

## 六、验收标准

**主流程：**

- 输入一个研究主题，能在终端/前端看到清晰的阶段进度提示
  （检索历史记忆/规划中/检索中/审校中/写作中）
- 最终报告每个关键结论都能追溯到具体 URL
- 能演示至少一次 Critic 打回重新检索的完整循环
- 能演示 HITL 拒绝报告后携带反馈重新生成的完整闭环
- 代码有基础类型注解和 docstring，关键节点有日志输出便于调试

**长期记忆：**

- 首次运行某主题研究，能成功写入 PostgreSQL 和 Chroma（可用 SQL 查询和 Chroma 客户端验证）
- 再次运行相同或高度相似的主题，Planner 生成的 todo\_list 中能看到
  task\_type=VERIFY\_EXISTING 的任务，且日志中体现"检索到N条历史记忆，相似度X"
- 完全不相关的新主题研究，prior\_research\_context 应为空，不影响正常研究流程
- 最终报告中，若某结论来自历史记忆更新，需能看到明确标注
- 能演示"记忆写入失败不影响报告正常输出"的容错场景（可用 mock 模拟数据库连接失败）

