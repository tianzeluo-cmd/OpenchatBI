# SOP Docs Format

`sop_docs` 目录下的每个 `.md` 文件都代表一类排障 SOP。`agent_graph` 的排障分支会优先读取文档开头的描述信息来做匹配，所以文件开头请尽量简洁、可检索、关键词明确。

建议格式如下：

```md
# SOP Title
Description: 用一句话描述这个 SOP 适用于什么问题，尽量包含用户会说出来的关键词。
Applies To: mysql, elasticsearch
Issue Types: consistency, missing_data, field_mismatch

## Scenario
描述适用场景，例如“用于排查 MySQL 与 Elasticsearch 数据不一致”。

## Investigation Principles
- 先确认主记录是否存在
- 再确认下游索引或缓存是否存在
- 对比关键字段
- 结合结果判断可能原因

## Suggested Steps
1. 查询 MySQL 主表中的记录
2. 查询 Elasticsearch 索引中的对应文档
3. 对比关键字段并分析差异
```

编写建议：

- `Description:` 是最重要的匹配信号，尽量放业务关键词和错误现象。
- `Applies To:` 写可用的 catalog key，比如 `mysql`, `elasticsearch`。
- `Issue Types:` 写问题类型关键词，方便意图和检索命中。
- `Suggested Steps` 不需要完全结构化，B 分支会把 SOP 内容交给大模型生成多步 `text2sql` 排查计划。
- `README.md` 和以下划线开头的 `.md` 文件不会被当成可执行 SOP。
