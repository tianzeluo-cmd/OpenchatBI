# OpenChatBI Agent 项目学习笔记

> 面向 Agent 初学者的老师版讲解。本文基于当前仓库源码整理，重点解释 LangGraph 图、入口、状态流转、Text2Query 子图、SOP 排障、多工具、Memory、RAG、评测观测和 Skill 改造思路。

## 0. 先给结论

这个项目的核心是一个 **LangGraph 主 Agent 图 + Text2Query 查询子图**：

- 主图在 `openchatbi/agent_graph.py`，负责意图路由、工具调用、SOP 排障分支和最终回答。
- 查询子图在 `openchatbi/text2sql/sql_graph.py`，负责 `information_extraction -> schema_selection -> generate_query/generate_sql -> execute_query/execute_sql -> visualization/retry`。
- 状态定义在 `openchatbi/graph_state.py`。LangGraph 每个节点都接收 state、返回 state 的局部更新，LangGraph 根据 reducer 合并状态。
- 工具主要通过 LangChain/LangGraph 的 tool calling 接入，主图把 `text2sql` 子图包装成一个工具。
- SOP 分支已经有框架：读取 `sop_docs/*.md`、做简单检索、让 LLM 生成排障步骤，并逐步调用查询子图。但当前仓库 `sop_docs/` 只有格式说明，没有实际黑马头条 SOP 文档。
- 多数据源方面，当前源码实际实现了 SQL/MySQL 风格数据源和 Elasticsearch；MongoDB 只在抽象/类型描述里出现，Redis 暂未见实现。
- LangSmith 观测和评测有基础设施：trace metadata、prompt 管理、pytest + LangSmith smoke eval；当前评测是分层 pass/fail，项目描述里的“加权评估”可以在现有 scorecard 上扩展。

---

## 1. LangGraph 图

仓库里已经有两张静态图：

- `assets/agent_graph.png`
- `assets/text2sql_graph.png`

下面用 Mermaid 重新画一版，方便你直接读懂节点和边。

### 1.1 主 Agent 总图

```mermaid
flowchart TD
    START([START]) --> IR[intent_router]

    IR -->|intent = data_asset| LLM[llm_node]
    IR -->|intent = troubleshoot| SOPRAG[sop_rag]

    SOPRAG --> EXEC[troubleshoot_executor]
    EXEC --> SUMMARY[troubleshoot_summary]
    SUMMARY --> END([END])

    LLM -->|no tool_calls, final_answer| END
    LLM -->|AskHuman tool_call| ASK[ask_human]
    LLM -->|normal tool_calls| TOOL[use_tool / ToolNode]

    ASK --> LLM
    TOOL --> LLM

    TOOL -. contains .-> TEXT2SQL[text2sql tool]
    TEXT2SQL -. invokes .-> QUERY[query_graph 子图]

    EXEC -. plan steps call .-> QUERY
```

主图源码位置：

- 构图函数：`openchatbi/agent_graph.py::_build_graph_core`
- 同步入口：`build_agent_graph_sync`
- 异步入口：`build_agent_graph_async`

主图节点含义：

| 节点                      | 作用                                                                    | 关键源码                                 |
| ------------------------- | ----------------------------------------------------------------------- | ---------------------------------------- |
| `intent_router`         | 判断用户请求是普通数据查询还是排障问题                                  | `intent_router_node`、`route_intent` |
| `llm_node`              | 主 Agent LLM，决定是否调用工具或直接回答                                | `agent_llm_call`                       |
| `ask_human`             | 人在回路追问，使用 LangGraph `interrupt`                              | `ask_human`                            |
| `use_tool`              | 执行普通工具，如 `text2sql`、`save_report`、memory tools、MCP tools | `ToolNode(normal_tools)`               |
| `sop_rag`               | 从 `sop_docs/*.md` 里检索匹配 SOP                                     | `sop_rag_node`                         |
| `troubleshoot_executor` | 根据 SOP 生成 1-4 个排障查询步骤，并调用查询子图执行                    | `troubleshoot_executor_node`           |
| `troubleshoot_summary`  | 总结排障过程和结论                                                      | `troubleshoot_summary_node`            |

### 1.2 查询子图：通用结构

```mermaid
flowchart TD
    START([START]) --> INIT[initialize_query_state]
    INIT --> IE[information_extraction]

    IE -->|信息不足: AskHuman| ASK[ask_human]
    ASK --> IE

    IE -->|需要补充知识: search_knowledge| KNOW[search_knowledge]
    KNOW --> IE

    IE -->|抽取成功| SS[schema_selection]
    IE -->|无法继续| END([END])

    SS --> ROUTE{source_type}

    ROUTE -->|sql / mysql| GSQL[generate_sql]
    GSQL -->|has sql| EXSQL[execute_sql]
    GSQL -->|empty sql| END
    EXSQL -->|success| VIZ1[generate_visualization]
    EXSQL -->|failed and retry < 3| RGSQL[regenerate_sql]
    RGSQL -->|has sql| EXSQL
    RGSQL -->|empty / retry exhausted| END
    VIZ1 --> END

    ROUTE -->|elasticsearch| GQ[generate_query]
    GQ -->|has query_dsl| EXQ[execute_query]
    GQ -->|empty query| END
    EXQ -->|success| VIZ2[generate_visualization]
    EXQ -->|failed and retry < 3| RGQ[regenerate_query]
    RGQ -->|has query_dsl| EXQ
    RGQ -->|empty / retry exhausted| END
    VIZ2 --> END
```

查询子图源码位置：

- 构图函数：`openchatbi/text2sql/sql_graph.py::build_sql_graph`
- 信息抽取：`openchatbi/text2sql/extraction.py`
- schema 选择：`openchatbi/text2sql/schema_linking.py`
- SQL/ES 生成和执行：`openchatbi/text2sql/generate_sql.py`

### 1.3 你给出的澄清/补知识流程，在代码里这样体现

```mermaid
flowchart TD
    IE[information_extraction] --> CHECK{LLM response}

    CHECK -->|tool_calls[0] = AskHuman| ASK[ask_human / interrupt]
    ASK --> IE

    CHECK -->|tool_calls[0] = search_knowledge| KNOW[search_knowledge ToolNode]
    KNOW --> IE

    CHECK -->|返回 rewrite_question JSON| SS[schema_selection]
    CHECK -->|无 rewrite_question| END([END])
```

对应源码：

- `information_extraction` 会把 `search_knowledge` 和 `AskHuman` 绑定给 LLM。
- `information_extraction_conditional_edges` 根据 LLM 的 `tool_calls` 决定下一跳：
  - `AskHuman` -> `ask_human` -> 回到 `information_extraction`
  - `search_knowledge` -> `search_knowledge` -> 回到 `information_extraction`
  - 有 `rewrite_question` -> `schema_selection`

---

## 2. 项目入口和重要目录

### 2.1 入口在哪里

常见入口有四类：

| 入口                                                     | 适用场景                  | 说明                                                                      |
| -------------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------- |
| `openchatbi/__init__.py::get_default_graph`            | Python 内部快速调用同步图 | 加载默认配置，使用 `MemorySaver` 和 sync memory store 构建主图          |
| `openchatbi/sdk.py::OpenChatBISDK`                     | 嵌入到别的 Python 项目    | 可注入 catalog、LLM、SOP 文档目录，支持 `invoke/ainvoke/stream/astream` |
| `run_streamlit_ui.py` -> `sample_ui/streamlit_ui.py` | 本地 Web UI               | 启动 Streamlit，异步流式展示 graph 事件                                   |
| `sample_api/async_api.py`                              | API 服务                  | FastAPI `/chat/stream`，异步构建并流式调用 Agent graph                  |

核心构图入口：

```text
openchatbi/agent_graph.py
  build_agent_graph_sync(...)
  build_agent_graph_async(...)
  _build_graph_core(...)

openchatbi/text2sql/sql_graph.py
  build_sql_graph(...)
```

### 2.2 重要目录

| 目录/文件                                         | 为什么重要                                                                  |
| ------------------------------------------------- | --------------------------------------------------------------------------- |
| `openchatbi/agent_graph.py`                     | 主 Agent 图，包含意图路由、工具调用、SOP 分支                               |
| `openchatbi/graph_state.py`                     | LangGraph 状态定义和 reducer，是理解状态流转的钥匙                          |
| `openchatbi/text2sql/`                          | 查询子图，含信息抽取、schema linking、SQL/ES DSL 生成、执行、可视化         |
| `openchatbi/catalog/`                           | 数据目录抽象、注册器、多数据源 catalog store、自动加载元数据                |
| `openchatbi/tool/`                              | Agent 工具：AskHuman、search_knowledge、memory、MCP、save_report 等         |
| `openchatbi/prompts/`                           | Prompt 模板：router、agent、extraction、schema selection、text2sql、text2es |
| `sop_docs/`                                     | SOP 排障文档目录，目前只有格式说明，需要放实际 SOP `.md` 文件             |
| `openchatbi/evaluation/` + `evals/langsmith/` | 分层评测模型、测试集、LangSmith smoke eval                                  |
| `openchatbi/observability.py`                   | LangSmith tags/metadata/trace 更新                                          |
| `sample_ui/`、`sample_api/`                   | UI/API 调用示例，也是学习 graph stream 的好入口                             |
| `example/`                                      | 示例 catalog、配置、SQLite/ES 元数据                                        |

---

## 3. 结合 LangGraph 基础知识理解这个项目

### 3.1 LangGraph 的核心概念

LangGraph 可以理解为“带状态的工作流图”：

- **State**：整条链路共享的数据，比如 messages、路由结果、SQL、查询结果。
- **Node**：一个处理步骤，输入 state，输出 state 的局部更新。
- **Edge**：节点之间的固定流转。
- **Conditional edge**：根据 state 动态决定下一跳。
- **Reducer**：多个节点更新同一个字段时，如何合并。
- **Checkpointer**：把某个 `thread_id` 的短期会话状态持久化，支持多轮对话和 interrupt 恢复。
- **Store**：跨会话或长期记忆存储，比如用户偏好。
- **ToolNode**：执行 LLM 生成的 tool calls，并把工具结果写回 messages。

### 3.2 本项目 State 怎么设计

主图状态：`AgentState`

```text
AgentState(MessagesState)
  messages              对话消息，MessagesState 内置 reducer
  history_messages      单独保存历史 human/assistant 消息
  agent_next_node       llm_node 是否结束或继续
  sends                 并行路由 Send 对象
  final_answer          最终回答
  intent                data_asset / troubleshoot
  parsed_question       router 规范化后的问题
  sop_matches           SOP 检索结果
  troubleshooting_plan  SOP 排障计划
  troubleshooting_results 每一步查询结果
```

查询子图状态：

```text
QueryRuntimeState(MessagesState)
  active_source_type
  query_states          按 source_type 分桶保存查询状态

SQLGraphState
  rewrite_question
  tables
  info_entities
  sql
  sql_retry_count
  sql_execution_result
  schema_info
  data
  previous_sql_errors
  visualization_dsl

ESGraphState
  rewrite_question
  indices
  info_entities
  query_dsl
  query_retry_count
  query_execution_result
  schema_info
  data
  previous_query_errors
  visualization_dsl
```

`query_states` 很关键：同一套查询子图可以兼容不同 source type。比如 ES 查询把状态放到 `query_states["elasticsearch"]`，SQL 查询放到 `query_states["sql"]` 或 `query_states["mysql"]`。

### 3.3 状态怎么流转

以普通数据查询为例：

1. 用户输入进入 `messages`。
2. `intent_router` 调用 router prompt，写入 `intent`、`parsed_question`、`intent_reasoning`。
3. 如果是 `data_asset`，进入 `llm_node`。
4. `llm_node` 绑定工具列表，让模型决定直接答还是调用工具。
5. 如果调用 `text2sql`，`use_tool` 执行 `text2sql` 工具。
6. `text2sql` 工具内部调用 `query_graph`：
   - `information_extraction` 抽取关键词、维度、指标、过滤条件、重写问题。
   - 如果信息不足，AskHuman 中断并追问。
   - 如果缺知识，search_knowledge 搜 catalog/业务知识后再抽取。
   - `schema_selection` 从候选表/索引中选 schema。
   - `generate_sql/generate_query` 生成 SQL 或 ES DSL。
   - `execute_sql/execute_query` 执行。
   - 成功后 `generate_visualization` 生成可视化 DSL；失败则最多重试 3 次。
7. 查询结果作为工具观察结果写回 `messages`。
8. 回到 `llm_node`，LLM 结合工具结果生成最终回答。

以 SOP 排障为例：

1. `intent_router` 识别为 `troubleshoot`。
2. `sop_rag` 从 `sop_docs/*.md` 读取 SOP，并用简单词法打分选 Top SOP。
3. `troubleshoot_executor` 把用户问题、历史对话、SOP 内容交给 LLM，要求生成 1-4 个 text2sql 排障步骤。
4. 每一步选择一个 catalog，比如 `mysql` 或 `elasticsearch`，再调用对应的 `query_graph`。
5. `troubleshoot_summary` 汇总 SOP、检查步骤、证据和结论。

---

## 4. 对项目描述逐点解析

### 4.1 多轮对话 Agent

项目描述：

> 基于 LangGraph 设计并实现 Multi-Agent 工作流，支持多轮意图澄清与追问，并根据用户意图动态路由至数据资产查询子 Agent 或 SOP 排障子 Agent。

源码实现：

- LangGraph 主图：`openchatbi/agent_graph.py::_build_graph_core`
- 路由节点：`intent_router_node`
- 路由 prompt：`openchatbi/prompts/router_prompt.md`
- 追问工具：`openchatbi/tool/ask_human.py::AskHuman`
- 中断机制：`langgraph.types.interrupt`
- 短期记忆：`checkpointer`，比如 `MemorySaver` 或 `SqliteSaver`
- 长期记忆：`openchatbi/tool/memory.py` 里基于 `SqliteStore`/`AsyncSqliteStore` 和 `langmem`

严格说，这里不是多个独立进程 Agent，而是“主 Agent + 查询子图 + SOP 排障子流程 + 工具 Agent 化”的 Multi-Agent 风格架构。它的好处是边界清楚：主图负责决策，查询子图负责数据查询，SOP 分支负责故障定位。

### 4.2 数据资产查询子 Agent

项目描述：

> 支持多数据源 MySQL/ES/MongoDB/Redis 的 Text2Query 检索功能，包含 information_extraction -> schema_selection -> generate_query -> execute_query 流程；基于注册器模式方便增删数据源类型。

源码实现：

- 查询子图：`openchatbi/text2sql/sql_graph.py::build_sql_graph`
- 信息抽取：`openchatbi/text2sql/extraction.py`
- schema linking：`openchatbi/text2sql/schema_linking.py`
- 查询生成/执行：`openchatbi/text2sql/generate_sql.py`
- catalog 抽象：`openchatbi/catalog/catalog_store.py::CatalogStore`
- catalog store 注册器：`openchatbi/catalog/registry.py`

注册器模式体现在四处：

| 注册器                           | 文件                    | 作用                                                    |
| -------------------------------- | ----------------------- | ------------------------------------------------------- |
| `register_query_state`         | `graph_state.py`      | 为不同 source type 注册状态类                           |
| `register_schema_linker`       | `schema_linking.py`   | 为不同 source type 注册 schema 选择节点                 |
| `register_query_nodes_factory` | `generate_sql.py`     | 为不同 source type 注册 generate/execute/retry/viz 节点 |
| `register_catalog_store`       | `catalog/registry.py` | 注册 catalog store 实现                                 |

当前源码实际支持：

- SQL/MySQL 风格：`source_type = "sql"` 或 `"mysql"`，用 SQLAlchemy 执行 SQL。
- Elasticsearch：`source_type = "elasticsearch"`，生成并执行 ES query DSL。

当前源码未完整支持：

- MongoDB：抽象层和评测类型里提到，但 `helper.py` 里明确是 `NotImplementedError`。
- Redis：当前未看到 catalog store、query state、schema linker 或 query nodes 实现。

如果要真正支持 MongoDB/Redis，需要补：

1. `CatalogStore` 实现，比如 `MongoCatalogStore`、`RedisCatalogStore`。
2. `create_engine_instance` 里创建对应 client。
3. `graph_state.py` 注册状态类。
4. `schema_linking.py` 注册 schema linker。
5. `generate_sql.py` 注册 query nodes factory，输出 Mongo aggregation pipeline 或 Redis 命令/查询 DSL。
6. prompt 和 eval case。

### 4.3 SOP 排障子 Agent

项目描述：

> 从知识库中进行 RAG 检索与用户问题匹配的 SOP 文档，并将数据资产查询子 Agent 作为工具调用，执行逐步问题排查。

源码实现：

- SOP 文档目录：`sop_docs/`
- SOP 格式说明：`sop_docs/README.md`
- 加载 SOP：`_load_sop_documents`
- SOP 检索打分：`_score_sop_doc`
- SOP RAG 节点：`sop_rag_node`
- 排障计划执行：`troubleshoot_executor_node`
- 查询子图调用：`_invoke_sql_graph_sync`
- 总结：`troubleshoot_summary_node`

注意：这里的 SOP RAG 是轻量版。它不是向量数据库检索，而是读取 Markdown 文档后做简单词法匹配。对于生产场景，可以把 SOP 文档切 chunk、embedding 入库，再用向量检索 + rerank 替代 `_score_sop_doc`。

### 4.4 LangSmith 评测观测体系

项目描述：

> 自建测试数据集，并按设计路由正确性 / schema 选择 / 查询生成 / 最终回答的分层加权评估指标，支持 prompt、架构迭代。

源码实现：

- 观测辅助：`openchatbi/observability.py`
- 评测数据模型：`openchatbi/evaluation/models.py`
- 评测集加载：`openchatbi/evaluation/dataset.py`
- 打分：`openchatbi/evaluation/scoring.py`
- LangSmith pytest：`tests/evals/test_langsmith_smoke_cases.py`
- smoke case：`evals/langsmith/cases/smoke_cases.yaml`
- 运行说明：`evals/langsmith/README.md`

当前已记录的 trace metadata 包括：

- `user_id`
- `thread_id`
- `provider`
- `organization`
- `dialect`
- `catalog_source_type`
- `prompt_version`
- `route_intent`
- `selected_schema`
- `generated_query`
- `generated_query_kind`
- `query_execution_status`

当前 `evaluate_case` 是分层 pass/fail，并不是数值加权。要变成加权分数，可以在 route/text2sql/answer 三层增加权重，例如：

```text
总分 = 0.25 * 路由正确性 + 0.25 * schema 选择 + 0.30 * 查询生成 + 0.20 * 最终回答
```

---

## 5. 黑马头条“文章搜索不到”场景：SOP 子 Agent 怎么跑

问题：

> 客户问：为什么文章搜不到？

目标 SOP：

1. 先查 MySQL `article` 表。
2. 再查 ES 文章索引。
3. 判断问题发生在发布入库、同步索引、索引字段、搜索查询哪个阶段。

### 5.1 需要先准备 SOP 文档

当前仓库没有实际 SOP 文件。你可以新增类似 `sop_docs/article_search_missing.md`：

```md
# Article Search Missing SOP
Description: 排查文章搜不到、文章搜索不到、发布后搜索无结果、MySQL 与 Elasticsearch 文章数据不一致。
Applies To: mysql, elasticsearch
Issue Types: missing_data, index_sync, article_search

## Scenario
用于排查黑马头条文章发布后在搜索中查不到的问题。

## Investigation Principles
- 先查 MySQL article 主表，确认文章是否存在、是否已发布、是否被删除、审核状态是否正常。
- 再查 Elasticsearch 文章索引，确认文档是否已同步到索引。
- 如果 MySQL 有而 ES 没有，优先判断同步链路或索引写入失败。
- 如果 ES 有但搜索不到，继续检查搜索字段、分词、状态过滤、查询条件。

## Suggested Steps
1. 查询 MySQL article 表。
2. 查询 Elasticsearch article 索引。
3. 对比 article_id、title、status、publish_time 等关键字段。
```

### 5.2 运行过程

```mermaid
sequenceDiagram
    participant U as 用户
    participant R as intent_router
    participant S as sop_rag
    participant E as troubleshoot_executor
    participant M as MySQL query_graph
    participant ES as ES query_graph
    participant SUM as troubleshoot_summary

    U->>R: 为什么文章搜不到？
    R-->>S: intent = troubleshoot
    S-->>E: 命中 article_search_missing SOP
    E->>M: Step 1 查 MySQL article 表
    M-->>E: 返回文章是否存在、发布/审核/删除状态
    E->>ES: Step 2 查 ES article 索引
    ES-->>E: 返回索引文档是否存在和字段状态
    E->>SUM: 汇总两步证据
    SUM-->>U: 判断问题阶段和下一步建议
```

### 5.3 可能结论

| MySQL article                                    | ES 索引            | 判断                                                        |
| ------------------------------------------------ | ------------------ | ----------------------------------------------------------- |
| 查不到                                           | 不必查或查不到     | 文章未入库、ID/标题不对、发布流程未成功                     |
| 查得到，但 `status` 不是已发布或 `deleted=1` | 查不到             | 文章状态不满足进入搜索条件，问题在发布/审核阶段             |
| 查得到且状态正常                                 | 查不到             | MySQL 到 ES 同步失败、消息队列积压、索引写入失败            |
| 查得到且状态正常                                 | 查得到但字段不一致 | 同步字段映射或更新延迟问题                                  |
| 查得到且状态正常                                 | ES 也有            | 可能是搜索 API 查询条件、分词、过滤条件、排序或权限过滤问题 |

### 5.4 这个项目当前如何保证“先 MySQL 再 ES”

当前 `troubleshoot_executor_node` 让 LLM 根据 SOP 生成步骤，所以“先 MySQL 再 ES”主要靠 SOP 文档和 planning prompt 约束。若要生产级强保证，可以改成结构化 SOP：

```yaml
steps:
  - catalog: mysql
    name: check_article_table
    context_template: 查询 article 表中 article_id/title 对应记录
  - catalog: elasticsearch
    name: check_article_index
    context_template: 查询 article 索引中同 article_id/title 的文档
```

然后 executor 按 YAML 顺序执行，不让 LLM 自由改顺序。

---

## 6. 项目中 Agent 怎么使用工具

主图在 `agent_llm_call` 里做工具绑定：

```text
llm_with_tools = llm.bind_tools(tools, strict=True)
```

之后 LLM 不会直接执行工具，而是输出结构化 `tool_calls`：

```text
[
  {
    "name": "text2sql",
    "args": {"reasoning": "...", "context": "..."},
    "id": "call_xxx"
  }
]
```

LangGraph 的 `ToolNode` 负责真正执行工具，并把工具结果作为 ToolMessage 放回 `messages`。然后图回到 `llm_node`，LLM 看到工具观察结果，再决定继续调用工具还是最终回答。

### 多个工具时，Agent 怎么选

工具选择由三部分共同决定：

1. 工具名称和参数 schema，例如 `text2sql(reasoning, context)`。
2. 工具 description，例如 `TEXT2SQL_TOOL_DESCRIPTION` 明确告诉模型它能查 SQL/ES/MongoDB。
3. system prompt 里的 tool usage policy，例如 `agent_prompt.md` 规定什么时候用 `text2sql`、什么时候用 memory、什么时候 AskHuman。

本项目还做了并行路由：

- `AskHuman` tool call 送到 `ask_human`。
- 其他 tool calls 送到 `use_tool`。
- 通过 LangGraph `Send` 可以把不同工具调用分发出去。

### MCP 协议是什么，和这件事有什么关系

MCP 是 Model Context Protocol，可以理解为“Agent 使用外部工具和上下文的一套标准协议”。它规定模型应用如何通过 stdio、SSE、streamable HTTP 等方式连接外部 MCP server，发现工具、读取资源、调用工具。

本项目的关系：

- 本地工具：代码里写死或构造的 LangChain `StructuredTool`，比如 `text2sql`、`save_report`。

- MCP 工具：配置在 `config.yaml` 的 `mcp_servers`，由 `openchatbi/tool/mcp_tools.py` 使用 `MultiServerMCPClient` 拉取，再转换成 LangChain tool。

  它把外部 MCP server 动态发现的工具，转成 [StructuredTool](vscode-file://vscode-app/Applications/Visual Studio Code.app/Contents/Resources/app/out/vs/code/electron-browser/workbench/workbench.html) 并注入到 agent 的 tool 列表，从而让主 agent 直接调用外部服务。

区别：

| 对比       | 本地 Tool 注册     | MCP                                          |
| ---------- | ------------------ | -------------------------------------------- |
| 工具在哪里 | 当前 Python 进程内 | 外部 MCP server                              |
| 发现方式   | 代码里显式注册     | 协议动态发现                                 |
| 通信方式   | 函数调用           | stdio/SSE/HTTP                               |
| 适合场景   | 项目内部稳定能力   | 文件系统、浏览器、数据库、企业系统等外部能力 |

---

## 7. 常见 Agent 框架，以及为什么用 LangGraph

常见框架：

- LangGraph：显式状态图，适合可控工作流、多轮工具调用、human-in-the-loop。
- LangChain Agents：快速搭建 tool-calling agent，但复杂状态流不如 LangGraph 清晰。
- LlamaIndex：更偏 RAG、数据索引和知识库 Agent。
- AutoGen：多智能体对话协作。
- CrewAI：角色分工式多 Agent。
- Semantic Kernel：微软生态，适合 enterprise plugin/function orchestration。
- Haystack：偏搜索、RAG pipeline。
- DSPy：偏 prompt/program 优化和评测。

为什么这个项目适合 LangGraph：

- 有明确流程：路由、查询、重试、可视化、SOP 分支。
- 需要状态持久化：多轮对话、thread_id、interrupt 恢复。
- 需要可观测：每个节点、子图、工具调用都能 trace。
- 需要可控：查询子图不是纯聊天，而是固定 pipeline。
- 需要扩展：以后加 MongoDB/Redis、更多 SOP、更多工具时，图结构更容易维护。

如果创建一个 LangGraph Agent，一般步骤是：

1. 定义 state schema。
2. 写节点函数：每个节点输入 state，输出局部更新。
3. 创建 `StateGraph(StateClass)`。
4. `add_node` 注册节点。
5. `add_edge` 和 `add_conditional_edges` 连边。
6. 配置 tool node、checkpointer、store。
7. `compile(...)`。
8. 用 `invoke/ainvoke/stream/astream` 调用。

---

## 8. Memory 模块、长期记忆、短期记忆和上下文

### 8.1 什么是 Agent memory

Memory 是 Agent 在当前或跨会话中保留信息的能力。常见分三类：

- 短期记忆：当前线程/会话的 messages 和中间状态。
- 长期记忆：跨会话保存的用户偏好、画像、事实。
- 工作记忆：当前任务执行过程里的临时变量，比如 SQL、schema、查询结果。

### 8.2 本项目怎么实现

短期记忆：

- 通过 LangGraph `checkpointer`。
- 示例：`MemorySaver`、`SqliteSaver.from_conn_string("checkpoints.db")`。
- 依赖 `configurable.thread_id` 区分会话。

长期记忆：

- `openchatbi/tool/memory.py`
- 使用 `langgraph.store.sqlite.SqliteStore` 或 `AsyncSqliteStore`。
- 使用 `langmem` 生成两个工具：
  - `manage_memory`
  - `search_memory`
- 命名空间是 `("memories", "{user_id}")`，所以按用户隔离。

上下文管理：

- `openchatbi/context_manager.py`
- 超过 `summary_trigger_tokens` 后：
  - 压缩历史工具输出。
  - 对旧对话做摘要。
  - 保留最近 `keep_recent_messages` 条消息。

### 8.3 什么是上下文，太长有什么坏处

上下文就是每次发给模型的 prompt + 历史 messages + 工具结果 + schema + 业务知识。上下文太长会有这些坏处：

- 成本高、延迟高。
- 超过模型窗口导致失败。
- 重要信息被淹没，模型注意力下降。
- 历史工具结果太长，容易干扰当前任务。
- 引入过期信息，导致回答偏离最新用户意图。

缓解方式：

- 摘要旧对话。
- 裁剪历史工具输出。
- 检索式记忆：只取当前问题相关的长期记忆。
- 结构化保存关键状态，不把所有原始文本塞给模型。
- 分阶段调用：先抽取、再选 schema、再生成查询。
- 对大结果只保留 schema、前几行、统计摘要。

---

## 9. Agent 的 ReAct 模式怎么实现

ReAct = Reason + Act + Observe。

在这个项目里不是手写 `Thought:` 字符串，而是用 tool calling 实现同样的循环：

```text
llm_node 推理
  -> 输出 tool_calls
  -> use_tool 执行工具
  -> 工具结果写回 messages
  -> 回到 llm_node 继续推理
  -> 无工具调用时输出 final_answer
```

对应主图：

```text
llm_node -> use_tool -> llm_node -> ... -> END
```

对于查询子图，也有一种工作流式 ReAct：

```text
information_extraction
  -> search_knowledge 或 AskHuman
  -> 回到 information_extraction
  -> schema_selection
  -> generate
  -> execute
  -> retry 或 answer
```

---

## 10. 意图澄清和追问怎么做

### 10.1 主 Agent 层

`agent_prompt.md` 里规定：

- 问题不清楚或缺信息时，调用 `AskHuman`。
- `ask_human` 节点使用 `interrupt` 暂停图，把问题抛给用户。
- 用户回复后，用 `Command(resume=...)` 恢复图执行。

### 10.2 查询子图层

`information_extraction` 绑定 `search_knowledge` 和 `AskHuman`：

```text
information_extraction
  |
  |-- 情况 A：信息不足
  |     例如作者字段不确定、用户想要“文章记录”但没说筛选条件
  |     -> AskHuman
  |     -> information_extraction
  |
  |-- 情况 B：需要补充知识
  |     例如不确定“文章”对应哪个 index、author 字段名是什么
  |     -> search_knowledge
  |     -> information_extraction
  |
  |-- 信息足够
        -> 输出 rewrite_question/info_entities
        -> schema_selection
```

这就是“澄清”和“补知识”的闭环。

---

## 11. Prompt 优化技巧

这个项目里已经用了不少有效技巧：

1. 明确输出格式：router、extraction、schema selection 都要求 JSON。
2. 限定候选集：schema selection 只能从 Candidate Tables/Indices 里选。
3. 加负约束：Text2SQL 禁止 DELETE/DROP/UPDATE/INSERT。
4. 失败时输出 `NULL`：避免模型编字段、编表。
5. few-shot examples：从 catalog query examples 中取相似例子。
6. 分阶段 prompt：抽取、选表、生成 SQL 分开做，降低单次任务复杂度。
7. 工具 description 写清楚：让模型知道每个工具什么时候该用。
8. 低温度：Text2SQL 配置里通常用 `temperature: 0` 或接近 0。
9. 加实时环境：日期时间统一注入 prompt，避免相对时间混乱。
10. 用评测反推 prompt：LangSmith trace 看错在路由、schema 还是 SQL，再改对应 prompt。

我建议继续优化：

- 给 SOP planner 使用严格 JSON schema，并校验 catalog 是否存在。
- 给每个工具 description 加“不要用的情况”。
- schema selection 加 hard validation：字段必须存在，不存在就重试。
- 查询生成后做静态检查，比如 SQL 只读、表字段白名单。
- 把高频失败样例沉淀到 eval cases 和 few-shot examples。

---

## 12. 什么是 SOP，SOP 排障子 Agent 解决什么问题

SOP 是 Standard Operating Procedure，标准作业流程。在运维排障里，SOP 把“老工程师怎么查问题”写成稳定步骤。

SOP 子 Agent 解决的问题：

- 用户只说“为什么搜不到”，它能知道该按哪些系统顺序查。
- 避免大模型乱查，先 MySQL 后 ES，减少跳步。
- 把经验沉淀成文档，便于持续迭代。
- 多数据源排障时能按证据链总结原因。

在本项目里，SOP 子 Agent = `sop_rag + troubleshoot_executor + troubleshoot_summary`。

---

## 13. 项目哪里用到了 RAG，RAG 怎么实现

项目里有几类 RAG/检索增强：

1. SOP RAG：

   - `sop_rag_node` 读取 `sop_docs/*.md`。
   - `_score_sop_doc` 根据问题 token 和 SOP 名称/描述打分。
   - 把匹配 SOP 内容交给 LLM 生成排障计划。
2. Catalog/schema 检索：

   - `schema_linking.py` 根据关键词、维度、指标过滤候选表/索引。
   - `search_knowledge.py` 搜字段/列描述。
   - `catalog.get_query_selection_examples()` 提供相似选表例子。
3. Prompt 知识注入：

   - `bi.yaml` 中的业务知识、数据仓库说明、表规则进入 prompt。

### RAG 常见切分方式

- 固定长度切分：按 token/字符固定大小切。
- 递归切分：按标题、段落、句子逐级切。
- Markdown 结构切分：按 `#`、`##` 标题切 SOP/文档。
- 语义切分：按 embedding 相似度或主题边界切。
- 表格/代码专用切分：表格整块保留，代码按函数/类切。
- Parent-child chunk：小 chunk 用于检索，大 parent chunk 用于回答。

### chunk 大小怎么确定

经验上：

- SOP 步骤：300-800 tokens，尽量保留一个完整排障步骤。
- API/技术文档：500-1000 tokens。
- 表结构/字段说明：按表或字段组切，避免字段和表描述分离。
- overlap：一般 50-150 tokens，防止边界信息丢失。

最终不是拍脑袋，而是看指标：

- 检索是否命中正确 SOP/schema。
- 召回 chunk 是否足够回答。
- 是否引入太多无关 chunk。
- 最终回答是否 grounded。

### RAG 质量指标

- Recall@K：正确文档是否出现在 Top K。
- Precision@K：Top K 里有多少是相关的。
- MRR/NDCG：正确文档排名是否靠前。
- Context relevance：检索内容和问题是否相关。
- Faithfulness/Groundedness：答案是否被检索内容支持。
- Answer correctness：最终答案是否正确。
- Latency/cost：检索和生成成本。

---

## 14. 怎么评测 Agent 执行是否正确

当前评测链路：

1. 用 YAML 构造测试集：`evals/langsmith/cases/smoke_cases.yaml`
2. 每个 case 定义：
   - `user_message`
   - expected route
   - 是否调用 text2sql
   - catalog store type
   - schema selection
   - generated query
   - final answer
3. `load_eval_cases` 读取成 `EvalCase`。
4. runner 产出 `EvalResult`。
5. `evaluate_case` 分层打分：
   - route layer
   - text2sql layer
   - answer layer
6. `tests/evals/test_langsmith_smoke_cases.py` 用 `langsmith.testing` 记录 input、reference output、actual output、feedback。

当前 smoke case：

```text
用户：检索作者为 Jerry 的文章记录
期望路由：data_retrieval
期望 catalog：elasticsearch
期望 schema：default.article_test
```

当前 `mock_runner.py` 是 mock，不是真实跑完整 Agent。要变成真实评测，需要：

- 调用 `OpenChatBISDK.invoke/ainvoke`。
- 从 trace 或输出 state 捕获 route。
- 捕获 tool calls。
- 捕获 selected_schema、generated_query、execution status。
- 捕获 final_answer。
- 用 LangSmith experiment 比较多轮版本。

---

## 15. Workflow 和 Agent 的区别，在项目里怎么体现

Workflow：

- 步骤更固定。
- 下一步由规则/条件决定。
- 可控、可测、适合生产链路。

Agent：

- LLM 有决策权。
- 可以根据上下文选择工具、追问、继续推理。
- 灵活，但更需要约束和观测。

本项目是混合架构：

- 主图的 `llm_node` 是 Agent：它决定是否调用 `text2sql`、memory、report、MCP tools。
- 查询子图是 Workflow：信息抽取、schema selection、生成、执行、重试是固定 pipeline。
- SOP 分支介于二者之间：图结构固定，但排障计划由 LLM 根据 SOP 生成。

---

## 16. 怎么调试 Agent，可观测性怎么做

本地调试：

- UI 里用 `graph.astream(..., stream_mode=["updates", "messages"], subgraphs=True, debug=True)` 看节点更新。
- 查看 `thinking` 区域：工具调用、重写问题、SQL、执行结果、可视化。
- 对单个模块跑 pytest，例如：
  - `tests/test_text2sql_extraction.py`
  - `tests/test_text2sql_schema_linking.py`
  - `tests/test_es_pipeline.py`
  - `tests/test_observability.py`

LangSmith 观测：

- `observability.py::enrich_run_config` 给每次请求加 tags/metadata。
- `update_current_trace` 在运行中补充路由和查询信息。
- `extract_query_observability` 从子图输出提取：
  - selected schema
  - generated query
  - query kind
  - execution status

推荐 trace 设计：

```text
Root Run: one user request
  tags: openchatbi, env, source_type, provider
  metadata: user_id, thread_id, prompt_version, organization, dialect

  Child: intent_router
    metadata: route_intent, intent_reasoning

  Child: llm_node
    metadata: tool_calls

  Child: text2sql tool / query_graph
    metadata: source_type, selected_schema, generated_query, execution_status

  Child: sop_rag / troubleshoot_executor
    metadata: sop_matches, plan_steps, catalogs

  Feedback:
    route.correct
    schema.correct
    query.correct
    answer.correct
```

---

## 17. 最近的 Skill 是什么，如果项目向 Skill 改造怎么改

截至当前学习笔记整理时，OpenAI Help Center 对 Skills 的说明是：Skills 是可复用、可分享的工作流，可以把说明、例子和代码打包，让 ChatGPT/Codex/API 在合适任务中自动使用。参考：

- https://help.openai.com/en/articles/20001066-skills-in-chatgpt
- https://academy.openai.com/public/resources/skills

在本地 Codex 环境里，Skill 的典型结构是：

```text
skill-name/
  SKILL.md              必需：frontmatter + 使用说明
  agents/openai.yaml    可选：UI 元数据
  scripts/              可选：稳定脚本
  references/           可选：大块参考资料
  assets/               可选：模板、图片等资源
```

如果把本项目改造成 Skill，不是把整个服务塞进 Skill，而是把“重复工作流”抽成 Skill。比如创建一个 `openchatbi-oncall` skill：

```text
openchatbi-oncall/
  SKILL.md
  references/
    architecture.md          主图/查询子图说明
    sop-format.md            SOP 写作规范
    catalog-schema.md        catalog 元数据规范
    prompt-guide.md          prompt 调优规范
    eval-guide.md            LangSmith 评测规范
  scripts/
    run_smoke_eval.sh
    sync_prompts.sh
  assets/
    sop_templates/
      article-search-missing.md
```

`SKILL.md` 里只放高频流程：

- 如何新增一种数据源。
- 如何新增一个 SOP。
- 如何调试 Text2Query。
- 如何构造 LangSmith eval case。
- 如何根据 trace 定位是路由错、schema 错还是 query 错。

这样 Skill 就像“项目专家说明书”，Codex 遇到 OpenChatBI 维护任务时可以自动加载，减少每次重新解释项目规则。

---

## 18. 你了解哪些 Agent 架构模式

常见模式：

| 模式                   | 说明                                   | 本项目对应                           |
| ---------------------- | -------------------------------------- | ------------------------------------ |
| ReAct                  | LLM 推理、调用工具、观察结果、继续推理 | `llm_node -> use_tool -> llm_node` |
| Router                 | 先分类意图，再进入不同链路             | `intent_router`                    |
| Tool-using Agent       | LLM 根据工具 schema 选择工具           | `bind_tools` + `ToolNode`        |
| Workflow Agent         | 用固定图约束执行顺序                   | 查询子图                             |
| Plan-and-Execute       | 先生成计划，再逐步执行                 | `troubleshoot_executor`            |
| RAG Agent              | 检索知识后再回答/执行                  | SOP RAG、catalog 检索                |
| Multi-Agent/Supervisor | 一个主管分发给多个子 Agent             | 主图分发到查询子图/SOP 分支          |
| Reflection/Retry       | 执行失败后反思重试                     | SQL/ES retry 节点                    |
| Human-in-the-loop      | 信息不足时询问人                       | `AskHuman` + `interrupt`         |

---

## 19. Function Calling 原理和 Tool Use 理解

Function Calling 的核心是：

1. 开发者把工具的名称、描述、参数 JSON schema 交给模型。
2. 模型判断需要工具时，不返回自然语言答案，而是返回结构化 tool call。
3. 应用层验证参数并执行真实函数。
4. 函数结果作为 tool message 发回模型。
5. 模型基于观察结果继续调用工具或给最终回答。

Tool Use 是更广义的概念：模型为了完成任务使用外部能力。Function Calling 是当前最常见、最结构化的 Tool Use 实现方式之一。

在本项目中：

- `AskHuman` 是工具，但它不是普通函数执行，而是触发 interrupt。
- `text2sql` 是工具，但内部是一个完整 LangGraph 子图。
- MCP tools 是外部协议发现并包装后的工具。
- memory tools 是长期记忆读写工具。

---

## 20. MCP 和当前框架 Tool 注册机制的区别

当前框架里的 Tool 注册机制是“应用内部注册”：

```text
normal_tools = [text2sql, save_report, memory_tools, timeseries_forecast, mcp_tools...]
tool_node = ToolNode(normal_tools)
llm.bind_tools(normal_tools + [AskHuman])
```

MCP 是“外部工具标准协议”：

- 工具可以不在当前代码仓库。
- Agent 通过 MCP client 连接 server。
- server 提供工具列表、参数 schema、调用能力。
- 本项目再把 MCP tools 转成 LangChain `StructuredTool`。

一句话：

> 本地 Tool 注册是“我把 Python 函数交给模型用”；MCP 是“我通过标准协议连接外部工具市场/工具服务，再把发现到的工具交给模型用”。

---

## 21. 建议学习顺序

如果你是 Agent 初学者，建议按这个顺序读源码：

1. `openchatbi/graph_state.py`：先懂 state。
2. `openchatbi/text2sql/sql_graph.py`：看最清楚的固定 workflow。
3. `openchatbi/text2sql/extraction.py`：看 AskHuman/search_knowledge 闭环。
4. `openchatbi/text2sql/schema_linking.py`：看 schema selection 和注册器。
5. `openchatbi/text2sql/generate_sql.py`：看 SQL/ES 的生成、执行、重试。
6. `openchatbi/agent_graph.py`：回头看主 Agent 如何把子图包装成工具。
7. `openchatbi/tool/memory.py` 和 `context_manager.py`：理解记忆与上下文。
8. `openchatbi/observability.py`、`openchatbi/evaluation/`：理解如何评测和追踪。
9. `sop_docs/README.md`：自己写一个 SOP，然后用黑马头条场景跑一遍。

---

## 22. 面试回答速记版

- 项目本质：LangGraph 主图 + Text2Query 子图 + SOP 排障分支。
- 为什么 LangGraph：状态可控、分支清晰、支持 interrupt、checkpoint、subgraph 和 trace。
- 工具调用：LLM 通过 `bind_tools` 输出 tool_calls，`ToolNode` 执行，结果回写 messages。
- 查询链路：抽取信息、必要时追问/查知识、选 schema、生成 SQL/DSL、执行、失败重试、生成可视化。
- SOP 链路：检索 SOP、生成排障步骤、逐步调用查询子图、汇总结论。
- Memory：checkpointer 是短期会话记忆，SqliteStore/langmem 是长期用户记忆，ContextManager 负责压缩长上下文。
- RAG：SOP 文档检索、catalog/schema 检索、query examples 检索。
- 评测：LangSmith + YAML cases + 分层 scorecard，评路由、schema、query、answer。
- 可观测：每次请求打 tags/metadata，运行中补 route、selected_schema、generated_query、execution_status。
- MCP：外部工具标准协议，和本地工具注册的区别是动态发现、跨进程/跨服务调用。
- 当前实现边界：SQL/MySQL 和 ES 完整度较高；MongoDB/Redis 需要补注册器、catalog、prompt、executor 和 eval。

---

## 23. 调用例子：检索作者为 Jerry 的文章记录

这一节用用户输入：

```text
检索作者为 Jerry 的文章记录
```

来串起一次“数据资产查询子 Agent”的完整流转。当前仓库的 smoke eval 里也有一个非常接近的例子：

```text
case_id: es_article_search_by_author
user_message: 检索作者为Jerry的文章记录
expected route: data_retrieval
expected catalog_store_type: elasticsearch
expected schema_selection: default.article_test
```

下面用 ES 数据源举例。注意：字段名和 index 名要以实际 catalog 为准。当前测试期望里选中的 index 是 `default.article_test`；如果你的真实业务 catalog 叫 `article_index`，流程完全一样，只是 schema 名称不同。

### 23.1 总体调用链路

```text
用户: "检索作者为 Jerry 的文章记录"
  |
  v
agent_graph
START
  |
  v
intent_router
  |  输出:
  |  - intent = "data_asset"
  |  - parsed_question = "检索作者为 Jerry 的文章记录"
  |  - route_intent trace = "data_retrieval"
  |
  v
llm_node
  |  LLM 根据 agent_prompt 和工具列表判断:
  |  - 这是数据检索问题
  |  - 需要调用 text2sql 工具
  |
  v
tool_call:
text2sql(
  reasoning = "Need to query article records by author Jerry",
  context = "History Conversation: ...\nInformation: ...\nUser's latest question: 检索作者为 Jerry 的文章记录"
)
  |
  v
use_tool / ToolNode
  |  执行 text2sql 工具
  |  text2sql 内部调用 query_graph
  |
  v
query_graph (Elasticsearch)
```

在源码里，`text2sql` 不是一个简单函数，而是主图把查询子图包装成了工具：

```text
agent_graph.py
  get_sql_tools(...)
    -> call_sql_graph_sync / call_sql_graph_async
      -> sql_graph.invoke(...) / sql_graph.ainvoke(...)
```

### 23.2 查询子图内部流转

```text
query_graph (ES)
START
  |
  v
initialize_query_state
  |  初始化:
  |  - active_source_type = "elasticsearch"
  |  - query_states["elasticsearch"]["messages"] = 用户问题上下文
  |
  v
information_extraction
  |  目标:
  |  - 把自然语言问题变成结构化检索意图
  |  - 必要时调用 search_knowledge 或 AskHuman
  |
  |-- 如果模型不确定“文章”对应哪个 index，或者作者字段叫什么:
  |     tool_call = search_knowledge(...)
  |     |
  |     v
  |   search_knowledge
  |     可能查到:
  |     - 文章数据在 default.article_test
  |     - 作者字段可能是 author / author.keyword / author_name
  |     - title、publish_time 是可返回字段
  |     |
  |     v
  |   回到 information_extraction
  |
  v
information_extraction
  |  提取结果示例:
  |  {
  |    "reasoning": "User wants article records filtered by author Jerry.",
  |    "keywords": ["article", "author"],
  |    "dimensions": ["author"],
  |    "metrics": [],
  |    "filter": ["author = Jerry"],
  |    "rewrite_question": "Retrieve article records where author is Jerry"
  |  }
  |
  v
schema_selection
  |  输入:
  |  - rewrite_question
  |  - info_entities
  |  - catalog metadata
  |  - query selection examples
  |
  |  选中 index 示例:
  |  [
  |    {
  |      "index": "default.article_test",
  |      "fields": ["title", "author", "publish_time"]
  |    }
  |  ]
  |
  v
generate_query
  |  输入:
  |  - selected index mapping
  |  - ES query examples
  |  - text2es_prompt
  |
  |  生成 ES DSL 示例:
  |  {
  |    "_source": ["title", "author", "publish_time"],
  |    "query": {
  |      "term": {
  |        "author.keyword": "Jerry"
  |      }
  |    },
  |    "size": 10
  |  }
  |
  v
execute_query
  |  执行:
  |  es_client.search(index="article_test", body=<上面的 DSL>)
  |
  |  返回 CSV 示例:
  |  title,author,publish_time
  |  A,Jerry,2026-04-01
  |  B,Jerry,2026-04-05
  |
  v
generate_visualization
  |  对记录检索类问题:
  |  - 如果 visualization_mode 关闭或数据不适合画图，返回空 visualization_dsl
  |  - 如果规则判断适合展示，也可能生成表格/图表 DSL
  |
  v
END
```

这里有两个细节很重要：

- `information_extraction` 不一定每次都会调用 `search_knowledge`。如果基础知识和 catalog 候选足够清楚，它会直接输出 `rewrite_question` 和 `info_entities`。
- `author.keyword` 只是 ES keyword 精确匹配的常见写法。真实生成结果必须服从 `default.article_test` 的 mapping。如果 mapping 里只有 `author`，prompt 要求模型不能编造 `author.keyword`。

### 23.3 子图结果如何回到主图

查询子图结束后，`get_sql_tools` 会把子图输出格式化成工具返回文本。

ES 查询时，当前 `_format_sql_response` 主要格式化这些字段：

```text
sql = sql_graph_response.get("sql", "")
data = sql_graph_response.get("data", "")
visualization_dsl = sql_graph_response.get("visualization_dsl", {})
```

由于 ES 子图输出的查询字段是 `query_dsl`，不是 `sql`，所以当前格式化文本里通常重点展示 `Query Results (CSV format)` 和可视化状态；ES DSL 本身主要会进入 trace metadata，而不一定出现在最终工具文本里。若希望 UI 里也展示 ES DSL，可以扩展 `_format_sql_response`，让它同时读取 `query_dsl`。

主图继续流转：

````text
query_graph END
  |
  v
text2sql tool 返回:
  Query Results (CSV format):
  ```csv
  title,author,publish_time
  A,Jerry,2026-04-01
  B,Jerry,2026-04-05
  ```
  |
  v
use_tool / ToolNode
  |  把工具结果写入 messages
  |
  v
llm_node
  |  LLM 读取工具结果，总结给用户
  |
  v
最终回答:
  已检索到作者为 Jerry 的文章记录，共 2 条：
  1. A，发布时间 2026-04-01
  2. B，发布时间 2026-04-05
  |
  v
END
````

### 23.4 Mermaid 版全流程

```mermaid
flowchart TD
    U[用户: 检索作者为 Jerry 的文章记录] --> START([agent_graph START])
    START --> IR[intent_router]
    IR -->|data_asset| LLM[llm_node]
    LLM -->|tool_call: text2sql| TOOL[use_tool / ToolNode]
    TOOL --> QSTART([query_graph ES START])

    QSTART --> INIT[initialize_query_state]
    INIT --> IE1[information_extraction]
    IE1 -->|可选: 缺字段/index知识| KNOW[search_knowledge]
    KNOW --> IE2[information_extraction]
    IE1 -->|信息足够| SS[schema_selection]
    IE2 --> SS
    SS --> GQ[generate_query]
    GQ --> EXQ[execute_query]
    EXQ --> VIZ[generate_visualization]
    VIZ --> QEND([query_graph END])

    QEND --> TOOLRET[text2sql 工具结果写回 messages]
    TOOLRET --> LLM2[llm_node 总结]
    LLM2 --> END([agent_graph END])
```

### 23.5 LangSmith 会追踪什么

如果设置了：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...
export LANGSMITH_PROJECT=openchatbi-dev
export OPENCHATBI_ENV=dev
export OPENCHATBI_PROMPT_VERSION=router-v3_text2es-v1
```

并通过 SDK/API/UI 调用时传入：

```python
config = {
    "configurable": {
        "thread_id": "demo-thread",
        "user_id": "demo-user"
    }
}
```

LangSmith 里通常会看到一条完整 root trace，包含 LangGraph 节点、LLM 调用、工具调用和子图调用。项目代码会显式补充这些 metadata/tags：

| 阶段              | 记录内容                                                                                                                                                                                                                    | 来源                                                                        |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 请求开始          | `user_id`、`thread_id`、`provider`、`organization`、`dialect`、`catalog_source_type`、`prompt_version`                                                                                                        | `observability.py::enrich_run_config`                                     |
| tags              | `openchatbi`、环境名、source type、provider                                                                                                                                                                               | `get_default_observability_tags`                                          |
| intent_router     | `route_intent = data_retrieval`、`intent_reasoning`、`parsed_question`                                                                                                                                                | `intent_router_node` 调用 `update_current_trace`                        |
| text2sql 子图结束 | `tool_name = text2sql`、`catalog_source_type = elasticsearch`、`selected_schema = ["default.article_test"]`、`generated_query_kind = dsl`、`generated_query = <ES DSL>`、`query_execution_status = SQL_SUCCESS` | `_invoke_sql_graph_sync` / async 版本调用 `extract_query_observability` |
| pytest eval       | `route.*`、`text2sql.*`、`answer.*` feedback 分数                                                                                                                                                                     | `tests/evals/test_langsmith_smoke_cases.py`                               |

一个理想 trace 可以长这样：

```text
Run: agent_graph
  tags:
    - openchatbi
    - dev
    - elasticsearch
    - provider:openai

  metadata:
    user_id: demo-user
    thread_id: demo-thread
    prompt_version: router-v3_text2es-v1
    route_intent: data_retrieval
    parsed_question: 检索作者为 Jerry 的文章记录
    tool_name: text2sql
    catalog_source_type: elasticsearch
    selected_schema:
      - default.article_test
    generated_query_kind: dsl
    generated_query:
      {
        "_source": ["title", "author", "publish_time"],
        "query": {"term": {"author.keyword": "Jerry"}},
        "size": 10
      }
    query_execution_status: SQL_SUCCESS

  child runs:
    - intent_router LLM call
    - llm_node LLM call with tools
    - text2sql tool call
    - query_graph
      - initialize_query_state
      - information_extraction
      - search_knowledge, if used
      - schema_selection
      - generate_query
      - execute_query
      - generate_visualization
    - llm_node final answer
```

### 23.6 输出会怎么展示

#### Streamlit UI 展示

`sample_ui/streamlit_ui.py` 使用：

```text
graph.astream(..., stream_mode=["updates", "messages"], subgraphs=True, debug=True)
```

所以用户侧会看到两类内容：

1. 思考/执行过程区域：

   - `Using tools: text2sql`
   - `Rewriting question: Retrieve article records where author is Jerry`
   - 如果是 SQL 会展示 `Generated SQL`；当前 UI 对 ES 的 `generate_query/execute_query` 展示不如 SQL 完整，可以扩展事件分支显示 `query_dsl`。
   - `Generated visualization`，如果生成了图表。
2. 最终回答区域：

   - LLM 根据工具返回的 CSV 总结自然语言结果。
   - 如果有 `visualization_dsl`，会用 Plotly 展示图表。

#### API 输出

`sample_api/async_api.py` 的 `/chat/stream` 返回纯文本流。它主要把 LLM token 或 final answer 持续 yield 给客户端。中间结构化步骤更适合在 LangSmith trace 或 UI 的 stream updates 里看。

#### 工具返回文本示例

````text
Query Results (CSV format):
```csv
title,author,publish_time
A,Jerry,2026-04-01
B,Jerry,2026-04-05
```
````

最终回答示例：

```text
已检索到作者为 Jerry 的文章记录，共 2 条：

1. A，发布时间：2026-04-01
2. B，发布时间：2026-04-05
```

### 23.7 如果要让这个例子在项目里更“可演示”

建议做三个小增强：

1. 在 `_format_sql_response` 中补充 ES DSL 展示：

```text
query_dsl = sql_graph_response.get("query_dsl", "")
if query_dsl:
    response_parts.append(f"Elasticsearch DSL:\n```json\n{query_dsl}\n```")
```

2. 在 Streamlit UI 中增加 ES 节点展示：

```text
elif event_value.get("generate_query"):
    query_dsl = event_value["generate_query"].get("query_dsl")
    ...
elif event_value.get("execute_query"):
    data_csv = event_value["execute_query"].get("data")
    ...
```

3. 把 `es_article_search_by_author` 从 mock runner 升级为真实 runner，真实捕获：

```text
route = data_retrieval
invoked_tools = ["text2sql"]
catalog_store_type = elasticsearch
schema_selection = ["default.article_test"]
generated_query_kind = dsl
generated_query = {...}
final_answer = ...
```

---

## 24. 如果我是这个项目开发者，使用 LangGraph 开发步骤是什么

如果从 0 到 1 开发这个项目，我会按“先定义状态，再定义节点，再连图，再接工具和存储，再评测观测”的顺序做。LangGraph 项目最忌一上来就写一个巨大 Agent prompt，因为那样状态不可控、排查困难。这个项目现在的结构基本就是这个思路。

### 24.1 第一步：定义 State

先想清楚图运行时要携带什么信息。

主 Agent 需要：

- 用户和助手消息：`messages`
- 路由结果：`intent`
- 标准化问题：`parsed_question`
- 最终回答：`final_answer`
- 工具分发信息：`sends`
- SOP 检索和排障结果：`sop_matches`、`troubleshooting_plan`、`troubleshooting_results`

查询子图需要：

- 重写后的问题：`rewrite_question`
- 抽取出的关键词、维度、指标和过滤条件：`info_entities`
- 选中的 schema：SQL 是 `tables`，ES 是 `indices`
- 生成的查询：SQL 是 `sql`，ES 是 `query_dsl`
- 执行结果：`data`、`schema_info`、`sql_execution_result` / `query_execution_result`
- 重试状态：`sql_retry_count` / `query_retry_count`
- 可视化结果：`visualization_dsl`

源码对应：`openchatbi/graph_state.py`

### 24.2 第二步：定义节点函数

LangGraph 的节点函数都是：

```text
输入: state
输出: dict，表示对 state 的局部更新
```

主图节点：

- `intent_router_node`：判断 `data_asset` 还是 `troubleshoot`
- `agent_llm_call`：主 Agent LLM，决定工具调用或最终回答
- `ask_human`：触发 `interrupt`
- `ToolNode(normal_tools)`：执行工具
- `sop_rag_node`：检索 SOP
- `troubleshoot_executor_node`：生成并执行 SOP 排障计划
- `troubleshoot_summary_node`：总结排障结果

查询子图节点：

- `initialize_query_state`：初始化当前数据源状态
- `information_extraction`：抽取结构化意图，必要时调用工具
- `search_knowledge`：查询字段/业务知识
- `ask_human`：补充缺失信息
- `schema_linking`：选择表或索引
- `generate_sql` / `generate_query`：生成 SQL 或 ES DSL
- `execute_sql` / `execute_query`：执行查询
- `regenerate_sql` / `regenerate_query`：失败后重试
- `generate_visualization`：生成可视化 DSL

### 24.3 第三步：定义条件函数

条件函数决定下一跳。它们通常只读 state，不做复杂业务。

主图条件：

```text
route_intent(state):
  if state.intent == "troubleshoot":
      return "sop_rag"
  return "llm_node"
```

`llm_node` 后的条件：

```text
如果 LLM 有 tool_calls:
  AskHuman -> ask_human
  普通工具 -> use_tool
如果没有 tool_calls:
  END
```

查询子图条件：

```text
information_extraction_conditional_edges:
  tool_call == AskHuman -> ask_human
  tool_call == search_knowledge -> search_knowledge
  有 rewrite_question -> schema_selection
  否则 -> END
```

SQL/ES 执行后的条件：

```text
执行成功 -> generate_visualization
执行失败且 retry_count < 3 -> regenerate_sql/regenerate_query
超时或重试耗尽 -> END
```

### 24.4 第四步：创建 Graph 并连边

主图构建在 `openchatbi/agent_graph.py::_build_graph_core`。

简化后像这样：

```python
graph = StateGraph(AgentState, input_schema=InputState, output_schema=OutputState)

graph.add_node("intent_router", intent_router_node(router_llm))
graph.add_node("llm_node", agent_llm_call(router_llm, normal_tools + [AskHuman], context_manager))
graph.add_node("ask_human", ask_human)
graph.add_node("use_tool", ToolNode(normal_tools))
graph.add_node("sop_rag", sop_rag_node())
graph.add_node("troubleshoot_executor", troubleshoot_executor_node(...))
graph.add_node("troubleshoot_summary", troubleshoot_summary_node(router_llm))

graph.add_edge(START, "intent_router")
graph.add_conditional_edges("intent_router", route_intent, {
    "llm_node": "llm_node",
    "sop_rag": "sop_rag",
})
graph.add_edge("use_tool", "llm_node")
graph.add_edge("ask_human", "llm_node")
graph.add_edge("sop_rag", "troubleshoot_executor")
graph.add_edge("troubleshoot_executor", "troubleshoot_summary")
```

查询子图构建在 `openchatbi/text2sql/sql_graph.py::build_sql_graph`。

简化后像这样：

```python
graph = StateGraph(state_class, input_schema=InputState, output_schema=output_state_class)

graph.add_node("initialize_query_state", initialize_query_state)
graph.add_node("information_extraction", information_extraction(llm_with_tools, source_type))
graph.add_node("search_knowledge", ToolNode([search_knowledge]))
graph.add_node("ask_human", ask_human)
graph.add_node("schema_selection", schema_linking(default_llm, catalog))

graph.add_edge(START, "initialize_query_state")
graph.add_edge("initialize_query_state", "information_extraction")
graph.add_edge("ask_human", "information_extraction")
graph.add_edge("search_knowledge", "information_extraction")
graph.add_conditional_edges("information_extraction", information_extraction_conditional_edges, ...)
```

然后根据 `source_type` 接 SQL 节点或 ES 节点：

```text
source_type = sql/mysql:
  schema_selection -> generate_sql -> execute_sql -> visualization/retry

source_type = elasticsearch:
  schema_selection -> generate_query -> execute_query -> visualization/retry
```

### 24.5 第五步：把子图包装成工具

主 Agent 不直接知道查询子图内部细节。它只知道自己有一个工具叫 `text2sql`。

源码：

```text
get_sql_tools(sql_graph)
  -> StructuredTool.from_function(name="text2sql", ...)
```

这个设计很好，因为：

- 主 Agent 只负责决策。
- 查询子图负责专业 Text2Query。
- 以后查询子图内部改造，不影响主 Agent 的工具接口。

### 24.6 第六步：注册多数据源能力

如果我是开发者，我不会在 `if source_type == ...` 里写越来越多分支，而是用注册器。

本项目已经这样做：

```text
register_query_state("elasticsearch")
register_schema_linker("elasticsearch")
register_query_nodes_factory("elasticsearch")
register_catalog_store("elasticsearch")
```

新增 MongoDB 时，就补四件套：

1. `MongoGraphState`
2. `MongoCatalogStore`
3. `Mongo schema_linker`
4. `Mongo query_nodes_factory`

这样主流程 `build_sql_graph` 不需要大改。

### 24.7 第七步：接入短期记忆、长期记忆和上下文管理

短期记忆：

```text
graph.compile(checkpointer=checkpointer)
```

同一个 `thread_id` 能恢复多轮会话。

长期记忆：

```text
graph.compile(store=memory_store)
```

再把 `manage_memory`、`search_memory` 注册成工具，让模型按需读写用户偏好。

上下文管理：

```text
ContextManager.manage_context_messages(messages)
```

在 `llm_node` 调用模型前，压缩长工具输出和总结旧对话。

### 24.8 第八步：接入 LangSmith 观测和评测

观测：

- 每次请求用 `enrich_run_config` 注入 tags/metadata。
- 路由后写 `route_intent`。
- 查询后写 `selected_schema`、`generated_query`、`query_execution_status`。

评测：

- 用 YAML 写 case。
- 每个 case 标注期望 route/schema/query/answer。
- runner 执行 Agent。
- scorer 分层打分。
- LangSmith 记录 feedback。

### 24.9 第九步：用一个真实样例端到端验证

比如：

```text
检索作者为 Jerry 的文章记录
```

你要验证：

- 是否路由到 `data_asset`
- 是否调用 `text2sql`
- 是否进入 ES query graph
- `information_extraction` 是否抽出 author/Jerry/article
- `schema_selection` 是否选 `default.article_test`
- `generate_query` 是否生成合法 ES DSL
- `execute_query` 是否成功
- 最终回答是否准确总结 CSV
- LangSmith trace 是否能看到完整链路

这才算一个 LangGraph Agent 开发闭环。

---

## 25. 这个项目的 State 都存了什么

本项目的 State 分三层理解最清楚：

1. 主 Agent State：负责整体对话、路由、工具调用、SOP 排障。
2. 查询 Runtime State：负责多数据源查询时的公共状态和分桶。
3. 数据源专用 State：SQL/MySQL 和 ES 各自保存自己的查询字段。

源码都在 `openchatbi/graph_state.py`。

### 25.1 `InputState` 和 `OutputState`

```python
class InputState(MessagesState):
    pass

class OutputState(MessagesState):
    pass
```

它们目前没有额外字段，核心就是 `messages`。

调用图时通常传：

```python
{
  "messages": [
    {"role": "user", "content": "检索作者为 Jerry 的文章记录"}
  ]
}
```

输出时也至少会有 `messages`，通常最后一条是 Agent 的回答。

### 25.2 `AgentState`：主图状态

```python
class AgentState(MessagesState):
    history_messages: Annotated[list[HumanMessage | AIMessage], add_history_messages]
    agent_next_node: str
    sends: list[Send]
    sql: str
    final_answer: str
    intent: str
    parsed_question: str
    intent_reasoning: str
    sop_matches: list[dict[str, Any]]
    troubleshooting_plan: list[dict[str, Any]]
    troubleshooting_results: list[dict[str, Any]]
```

逐项解释：

| 字段                        | 存什么                                                 | 谁写入                                       | 用来干什么                            |
| --------------------------- | ------------------------------------------------------ | -------------------------------------------- | ------------------------------------- |
| `messages`                | LangChain 消息列表，包括用户消息、AI 消息、ToolMessage | 几乎所有节点                                 | LLM 的上下文，也是工具结果回传位置    |
| `history_messages`        | 额外记录用户/助手历史消息                              | `agent_llm_call`、`ask_human`            | 用于 UI 或历史管理                    |
| `agent_next_node`         | 下一跳控制，比如 `END` 或 `llm_node`               | `agent_llm_call`、`troubleshoot_summary` | `route_tools` 条件边读取            |
| `sends`                   | LangGraph `Send` 对象列表                            | `agent_llm_call`                           | 并行/分流执行 AskHuman 和普通工具     |
| `sql`                     | 兼容旧字段，主图里不作为核心字段                       | 部分旧逻辑可能写入                           | 保留兼容                              |
| `final_answer`            | 最终自然语言答案                                       | `agent_llm_call`、`troubleshoot_summary` | 输出给用户                            |
| `intent`                  | `data_asset` 或 `troubleshoot`                     | `intent_router_node`                       | 决定进入普通 Agent 还是 SOP 分支      |
| `parsed_question`         | router 规范化后的用户问题                              | `intent_router_node`                       | SOP 检索、排障计划使用                |
| `intent_reasoning`        | 路由原因                                               | `intent_router_node`                       | 调试和 LangSmith 观测                 |
| `sop_matches`             | 命中的 SOP 文档列表                                    | `sop_rag_node`                             | 给 executor 生成排障计划              |
| `troubleshooting_plan`    | SOP 排障步骤                                           | `troubleshoot_executor_node`               | 记录计划和总结                        |
| `troubleshooting_results` | 每一步排障查询结果                                     | `troubleshoot_executor_node`               | `troubleshoot_summary` 生成最终结论 |

### 25.3 `history_messages` 的 reducer

`history_messages` 使用：

```python
Annotated[list[HumanMessage | AIMessage], add_history_messages]
```

也就是多个节点更新时，不是覆盖，而是追加：

```python
def add_history_messages(left, right):
    if left:
        return left + right
    return right
```

这就是 reducer。LangGraph 里只要一个字段可能被多个节点更新，就要想清楚合并规则。

### 25.4 `QueryRuntimeState`：查询公共状态

```python
class QueryRuntimeState(MessagesState):
    active_source_type: str
    query_states: Annotated[dict[str, dict[str, Any]], merge_query_states]
```

逐项解释：

| 字段                   | 存什么                                                           | 作用                                   |
| ---------------------- | ---------------------------------------------------------------- | -------------------------------------- |
| `active_source_type` | 当前查询的数据源类型，比如 `sql`、`mysql`、`elasticsearch` | 让通用节点知道该读哪个状态桶           |
| `query_states`       | 按 source type 分桶保存的查询状态                                | 同一套图支持多数据源，避免字段互相覆盖 |

举例：

```python
{
  "active_source_type": "elasticsearch",
  "query_states": {
    "elasticsearch": {
      "rewrite_question": "Retrieve article records where author is Jerry",
      "indices": [{"index": "default.article_test", "fields": ["title", "author"]}],
      "query_dsl": "{\"query\": ...}",
      "data": "title,author\nA,Jerry\n"
    }
  }
}
```

`query_states` 的 reducer 是 `merge_query_states`，它会按 source type 合并内部 dict：

```text
旧:
query_states["elasticsearch"] = {"rewrite_question": "..."}

新:
query_states["elasticsearch"] = {"indices": [...]}

合并后:
query_states["elasticsearch"] = {
  "rewrite_question": "...",
  "indices": [...]
}
```

### 25.5 为什么需要 `get_source_state` 和 `build_source_state_update`

查询节点既要兼容新结构 `query_states[source_type]`，也要兼容旧的扁平字段。

所以项目提供两个 helper：

```python
get_source_state(state, source_type)
```

作用：读取当前 source type 的状态桶。

```python
build_source_state_update(state, updates, source_type)
```

作用：把节点输出同时写入：

- 顶层字段，例如 `rewrite_question`
- `query_states[source_type]` 分桶

这样老代码能读顶层，新代码能读分桶。

### 25.6 `SQLGraphState`：SQL/MySQL 查询状态

```python
class SQLGraphState(QueryRuntimeState):
    rewrite_question: str
    tables: list[dict[str, Any]]
    info_entities: dict[str, Any]
    sql: str
    sql_retry_count: int
    sql_execution_result: str
    schema_info: dict[str, Any]
    data: str
    previous_sql_errors: list[dict[str, Any]]
    visualization_dsl: dict[str, Any]
```

逐项解释：

| 字段                     | 示例                                                          | 作用                              |
| ------------------------ | ------------------------------------------------------------- | --------------------------------- |
| `rewrite_question`     | `Retrieve orders created yesterday`                         | 信息抽取后的清晰问题              |
| `tables`               | `[{"table": "db.article", "columns": ["id", "author"]}]`    | schema selection 选中的表和列     |
| `info_entities`        | `{"keywords": [...], "dimensions": [...], "filter": [...]}` | 信息抽取结构化结果                |
| `sql`                  | `SELECT ... FROM ...`                                       | 生成的 SQL                        |
| `sql_retry_count`      | `0/1/2/3`                                                   | SQL 失败重试次数                  |
| `sql_execution_result` | `SQL_SUCCESS`、`SQL_SYNTAX_ERROR`                         | 执行状态                          |
| `schema_info`          | `{"columns": [...], "row_count": 10}`                       | 查询结果 DataFrame 的 schema 摘要 |
| `data`                 | CSV 字符串                                                    | 查询结果，用于最终回答和图表      |
| `previous_sql_errors`  | `[{"sql": "...", "error": "..."}]`                          | 失败重试时给 LLM 纠错             |
| `visualization_dsl`    | `{"chart_type": "bar", ...}`                                | UI 渲染图表                       |

SQL 查询时的状态变化示例：

```text
information_extraction:
  rewrite_question
  info_entities

schema_selection:
  tables

generate_sql:
  sql
  sql_retry_count = 0
  previous_sql_errors = []

execute_sql:
  sql_execution_result
  schema_info
  data

generate_visualization:
  visualization_dsl
```

### 25.7 `ESGraphState`：Elasticsearch 查询状态

```python
class ESGraphState(QueryRuntimeState):
    rewrite_question: str
    indices: list[dict[str, Any]]
    info_entities: dict[str, Any]
    query_dsl: str
    query_retry_count: int
    query_execution_result: str
    schema_info: dict[str, Any]
    data: str
    previous_query_errors: list[dict[str, Any]]
    visualization_dsl: dict[str, Any]
```

逐项解释：

| 字段                       | 示例                                                                   | 作用                                    |
| -------------------------- | ---------------------------------------------------------------------- | --------------------------------------- |
| `rewrite_question`       | `Retrieve article records where author is Jerry`                     | 信息抽取后的英文/清晰问题               |
| `indices`                | `[{"index": "default.article_test", "fields": ["title", "author"]}]` | schema selection 选中的 ES index 和字段 |
| `info_entities`          | `{"keywords": ["article", "author"], "filter": ["author = Jerry"]}`  | 信息抽取结构化结果                      |
| `query_dsl`              | `{"query": {"term": {"author.keyword": "Jerry"}}}`                   | 生成的 ES 查询体                        |
| `query_retry_count`      | `0/1/2/3`                                                            | ES DSL 失败重试次数                     |
| `query_execution_result` | `SQL_SUCCESS`、`SQL_SYNTAX_ERROR`、`SQL_UNKNOWN_ERROR`           | 复用 SQL 状态常量表示执行结果           |
| `schema_info`            | `{"columns": ["title", "author"], "row_count": 2}`                   | ES 结果转 DataFrame 后的 schema 摘要    |
| `data`                   | CSV 字符串                                                             | ES 查询结果                             |
| `previous_query_errors`  | `[{"query_dsl": "...", "error": "..."}]`                             | 失败重试时给 LLM 修正 DSL               |
| `visualization_dsl`      | `{}` 或图表 DSL                                                      | UI 渲染                                 |

ES 查询时的状态变化示例：

```text
information_extraction:
  rewrite_question = "Retrieve article records where author is Jerry"
  info_entities = {"keywords": ["article", "author"], ...}

schema_selection:
  indices = [{"index": "default.article_test", "fields": ["title", "author", "publish_time"]}]

generate_query:
  query_dsl = "{\"_source\": [\"title\", \"author\"], \"query\": ...}"
  query_retry_count = 0
  previous_query_errors = []

execute_query:
  query_execution_result = SQL_SUCCESS
  schema_info = {"columns": ["title", "author", "publish_time"], "row_count": 2}
  data = "title,author,publish_time\nA,Jerry,2026-04-01\n..."

generate_visualization:
  visualization_dsl = {}
```

### 25.8 `SQLOutputState` 和 `ESOutputState`

查询子图有自己的输出 schema。

SQL 输出：

```python
class SQLOutputState(MessagesState):
    rewrite_question: str
    tables: list[dict[str, Any]]
    sql: str
    schema_info: dict[str, Any]
    data: str
    visualization_dsl: dict[str, Any]
```

ES 输出：

```python
class ESOutputState(MessagesState):
    rewrite_question: str
    indices: list[dict[str, Any]]
    query_dsl: str
    schema_info: dict[str, Any]
    data: str
    visualization_dsl: dict[str, Any]
```

也就是说，主图拿到查询子图结果时，最核心的是：

```text
SQL:
  sql + data + visualization_dsl

ES:
  query_dsl + data + visualization_dsl
```

### 25.9 一个 Jerry 查询的 State 快照

用户问题：

```text
检索作者为 Jerry 的文章记录
```

主图 router 后：

```python
{
  "messages": [HumanMessage("检索作者为 Jerry 的文章记录")],
  "intent": "data_asset",
  "parsed_question": "检索作者为 Jerry 的文章记录",
  "intent_reasoning": "The user wants to search records from a data source."
}
```

`llm_node` 决定调用工具后：

```python
{
  "messages": [
    HumanMessage("检索作者为 Jerry 的文章记录"),
    AIMessage(
      content="",
      tool_calls=[
        {
          "name": "text2sql",
          "args": {
            "reasoning": "Need to query article records by author Jerry",
            "context": "History Conversation: ...\nUser's latest question: 检索作者为 Jerry 的文章记录"
          }
        }
      ]
    )
  ],
  "sends": [Send("use_tool", ...)]
}
```

ES 查询子图执行中：

```python
{
  "active_source_type": "elasticsearch",
  "rewrite_question": "Retrieve article records where author is Jerry",
  "info_entities": {
    "keywords": ["article", "author"],
    "dimensions": ["author"],
    "metrics": [],
    "filter": ["author = Jerry"]
  },
  "indices": [
    {
      "index": "default.article_test",
      "fields": ["title", "author", "publish_time"]
    }
  ],
  "query_dsl": "{\"_source\": [\"title\", \"author\", \"publish_time\"], \"query\": {\"term\": {\"author.keyword\": \"Jerry\"}}, \"size\": 10}",
  "query_execution_result": "SQL_SUCCESS",
  "schema_info": {
    "columns": ["title", "author", "publish_time"],
    "row_count": 2
  },
  "data": "title,author,publish_time\nA,Jerry,2026-04-01\nB,Jerry,2026-04-05\n",
  "visualization_dsl": {}
}
```

工具返回主图后：

```python
{
  "messages": [
    ...,
    ToolMessage(
      name="text2sql",
      content="Query Results (CSV format):\n```csv\n..."
    )
  ]
}
```

最终回答后：

```python
{
  "final_answer": "已检索到作者为 Jerry 的文章记录，共 2 条：...",
  "agent_next_node": END
}
```

### 25.10 记住一个核心原则

LangGraph 里的 state 不是“全局变量大杂烩”，而是图执行的合同：

- 节点承诺读取哪些字段。
- 节点承诺写出哪些字段。
- 条件边根据哪些字段决定下一跳。
- reducer 决定并发或多节点更新时怎么合并。
- checkpointer 决定这些字段如何跨轮保存。

理解了 state，就理解了这个项目 70% 的运行机制。
