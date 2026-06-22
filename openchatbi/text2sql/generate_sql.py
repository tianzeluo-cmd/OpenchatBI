"""Query generation, execution, and visualisation nodes.

Supports multiple data source types via :func:`register_query_nodes_factory`.
The public entry-point :func:`create_query_nodes` dispatches to the right
factory based on the catalog's ``source_type``.

Each factory returns a tuple of four node functions:
``(generate, execute, regenerate, visualize)``.
"""

from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Callable
from typing import Any

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from openchatbi.catalog import CatalogStore
from openchatbi.constants import (
    SQL_EXECUTE_TIMEOUT,
    SQL_NA,
    SQL_SUCCESS,
    SQL_SYNTAX_ERROR,
    SQL_UNKNOWN_ERROR,
    datetime_format,
)
from openchatbi.graph_state import ESGraphState, SQLGraphState, build_source_state_update, get_source_state
from openchatbi.prompts.system_prompt import (
    get_basic_knowledge,
    get_organization,
    get_text2sql_dialect_prompt_template,
)
from openchatbi.prompts.manager import get_prompt_text
from openchatbi.text2sql.visualization import VisualizationService
from openchatbi.utils import get_text_from_content, log

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_QUERY_NODES_REGISTRY: dict[str, Callable] = {}


def register_query_nodes_factory(source_type: str):
    """Decorator that registers a query-nodes factory for *source_type*.

    The decorated function must accept ``(llm, catalog, …)`` and return
    ``(generate_node, execute_node, regenerate_node, visualize_node)``.
    """

    def decorator(fn: Callable) -> Callable:
        _QUERY_NODES_REGISTRY[source_type] = fn
        return fn

    return decorator


def create_query_nodes(
    llm: BaseChatModel,
    catalog: CatalogStore,
    dialect: str = "",
    visualization_mode: str | None = "rule",
) -> tuple[Callable, Callable, Callable, Callable]:
    """Create the four query processing nodes for the catalog's source type."""
    source_type = catalog.get_data_warehouse_config().get("source_type", "sql")
    factory = _QUERY_NODES_REGISTRY.get(source_type)
    if factory is None:
        raise ValueError(
            f"No query-nodes factory registered for source type {source_type!r}. "
            f"Available: {list(_QUERY_NODES_REGISTRY.keys())}"
        )
    return factory(llm, catalog, dialect=dialect, visualization_mode=visualization_mode)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _analyze_dataframe_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze DataFrame to understand column types and characteristics."""
    try:
        schema_info: dict[str, Any] = {
            "columns": list(df.columns),
            "column_types": {},
            "row_count": len(df),
            "numeric_columns": [],
            "categorical_columns": [],
            "datetime_columns": [],
        }
        for col in df.columns:
            dtype = str(df[col].dtype)
            schema_info["column_types"][col] = dtype
            if df[col].dtype in ["int64", "float64", "int32", "float32"]:
                schema_info["numeric_columns"].append(col)
            elif df[col].dtype == "object":
                try:
                    pd.to_datetime(df[col].head(10))
                    schema_info["datetime_columns"].append(col)
                except Exception:
                    schema_info["categorical_columns"].append(col)
        schema_info["unique_counts"] = {
            col: df[col].nunique() for col in schema_info["categorical_columns"]
        }
        return schema_info
    except Exception as e:
        return {"error": f"Failed to analyze data schema: {str(e)}"}


def _create_visualization_node(visualization_service: VisualizationService, visualization_mode: str | None):
    """Create a shared visualization node usable by any source type."""

    def generate_visualization_node(state) -> dict:
        source_state = get_source_state(state)
        source_type = state.get("active_source_type")
        execution_result = source_state.get("sql_execution_result", "") or source_state.get("query_execution_result", "")
        if execution_result != SQL_SUCCESS:
            return build_source_state_update(state, {"visualization_dsl": {}}, source_type)

        question = source_state.get("rewrite_question", "")
        schema_info = source_state.get("schema_info", {})
        data = source_state.get("data", "")

        if not question or not schema_info or not data or not visualization_mode:
            return build_source_state_update(state, {"visualization_dsl": {}}, source_type)

        try:
            viz_dsl = visualization_service.generate_visualization(question, schema_info, data)
            if viz_dsl is None:
                return build_source_state_update(state, {"visualization_dsl": {}}, source_type)

            messages = list(source_state.get("messages", []))
            if messages and hasattr(messages[-1], "content"):
                current_content = messages[-1].content
                viz_info = (
                    f"\n\n**Visualization Generated**: "
                    f"{viz_dsl.chart_type.title()} chart with {len(viz_dsl.data_columns)} column(s)"
                )
                messages[-1] = AIMessage(current_content + viz_info)
            return build_source_state_update(
                state,
                {"visualization_dsl": viz_dsl.to_dict(), "messages": messages},
                source_type,
            )
        except Exception as e:
            log(f"Visualization generation error: {str(e)}")
            return build_source_state_update(
                state,
                {"visualization_dsl": {"error": f"Failed to generate visualization: {str(e)}"}},
                source_type,
            )

    return generate_visualization_node


# ===================================================================
# SQL nodes  (registered as "sql")
# ===================================================================

COLUMN_PROMPT_TEMPLATE = """### Columns
Column(Name, Type, Display Name, Description):
[
{}
]
"""


@register_query_nodes_factory("sql")
@register_query_nodes_factory("mysql")
def _create_sql_nodes(
    llm: BaseChatModel,
    catalog: CatalogStore,
    dialect: str = "",
    visualization_mode: str | None = "rule",
) -> tuple[Callable, Callable, Callable, Callable]:
    """Create SQL generation / execution / retry / visualization nodes."""

    from sqlalchemy import text
    from sqlalchemy.exc import DatabaseError, OperationalError, ProgrammingError, TimeoutError

    from openchatbi.text2sql.data import sql_example_dicts, sql_example_retriever

    visualization_service = VisualizationService(llm if visualization_mode == "llm" else None)
    sql_source_type = catalog.get_data_warehouse_config().get("source_type", "sql")

    def _get_column_prompt(column: dict[str, Any]) -> str:
        alias_prompt = f"alias({column['alias']})" if "alias" in column and column["alias"] else ""
        return (
            f"""    Column("{column['column_name']}", {column['type']}, {column['display_name']},"""
            f""" "{alias_prompt}{column['description']}"),"""
        )

    def _get_table_schema_prompt(tables_columns: list[dict[str, Any]]) -> str:
        schema_prompt = []
        for table_dict in tables_columns:
            table_name = table_dict["table"]
            columns = table_dict["columns"]
            table_info = catalog.get_table_information(table_name)
            single = f"## Table {table_name}\n{table_info['description']}\n"
            columns = catalog.get_column_list(table_name)
            single += COLUMN_PROMPT_TEMPLATE.format(
                "\n".join([_get_column_prompt(c) for c in columns])
            )
            single += table_info.get("derived_metric", "")
            single += table_info["sql_rule"]
            schema_prompt.append(single)
        return "\n".join(schema_prompt)

    def _get_relevant_sql_examples_prompt(question: str, tables_columns: list[dict[str, Any]]) -> str:
        tables = [d["table"] for d in tables_columns]
        relevant_questions = sql_example_retriever.invoke(question)
        examples = []
        for doc in relevant_questions:
            q = doc.page_content
            example_sql, used_tables = sql_example_dicts[q]
            if all(t in tables for t in used_tables):
                examples.append(f"<example>\nQ: {q}\nA: {example_sql}\n</example>\n")
        log(f"Examples using selected tables: {examples}")
        return "\n".join(examples)

    def _execute_sql(sql_str: str) -> tuple[dict, str]:
        with catalog.get_engine().connect() as connection:
            result = connection.execute(text(sql_str))
            rows = result.fetchall()
            columns = list(result.keys())
            df = pd.DataFrame(rows, columns=columns)
            schema_info = _analyze_dataframe_schema(df)
            csv_data = df.to_csv(index=False)
            connection.commit()
            return schema_info, csv_data

    # -- nodes --

    def generate_sql_node(state: SQLGraphState) -> dict:
        source_state = get_source_state(state, sql_source_type)
        if "rewrite_question" not in source_state:
            log("Missing rewrite question, skipping SQL generation.")
            return {}
        if "tables" not in source_state or len(source_state["tables"]) == 0:
            log("Missing tables, skipping SQL generation.")
            return {}

        question = source_state["rewrite_question"]
        tables_columns = source_state["tables"]
        system_prompt = (
            get_text2sql_dialect_prompt_template(dialect)
            .replace("[table_schema]", _get_table_schema_prompt(tables_columns))
            .replace("[examples]", _get_relevant_sql_examples_prompt(question, tables_columns))
            .replace("[time_field_placeholder]", datetime.datetime.now().strftime(datetime_format))
        )
        user_prompt = f"Generate a SQL query for the question: {question}"
        messages = [SystemMessage(system_prompt)] + list(source_state["messages"]) + [HumanMessage(user_prompt)]

        response = llm.invoke(messages)
        response_content = get_text_from_content(response.content)
        sql_query = response_content.replace("```sql", "").replace("```", "").strip()

        if not sql_query or sql_query.lower() == "null":
            log(f"Generated SQL query is empty. LLM output: {response.content}")
            return build_source_state_update(state, {
                "messages": [AIMessage(response_content)],
                "sql": sql_query,
                "sql_retry_count": 0,
                "sql_execution_result": "",
                "previous_sql_errors": [],
            }, sql_source_type)
        return build_source_state_update(
            state,
            {"sql": sql_query, "sql_retry_count": 0, "sql_execution_result": "", "previous_sql_errors": []},
            sql_source_type,
        )

    def execute_sql_node(state: SQLGraphState) -> dict:
        source_state = get_source_state(state, sql_source_type)
        sql_query = source_state.get("sql", "").strip()
        if not sql_query:
            return build_source_state_update(
                state,
                {"sql_execution_result": SQL_NA, "messages": [AIMessage("No SQL query to execute")]},
                sql_source_type,
            )
        try:
            schema_info, csv_result = _execute_sql(sql_query)
            result = f"```sql\n{sql_query}\n```\nSQL Result:\n```csv\n{csv_result}\n```"
            return build_source_state_update(state, {
                "sql_execution_result": SQL_SUCCESS,
                "schema_info": schema_info,
                "data": csv_result,
                "messages": [AIMessage(result)],
            }, sql_source_type)
        except (OperationalError, TimeoutError) as e:
            log(f"Database connection/timeout error: {str(e)}")
            error_result = (
                f"```sql\n{sql_query}\n```\nDatabase Connection Timeout: {str(e)}\n"
                "Please check database connectivity."
            )
            return build_source_state_update(
                state,
                {"sql_execution_result": SQL_EXECUTE_TIMEOUT, "messages": [AIMessage(error_result)]},
                sql_source_type,
            )
        except Exception as e:
            error_type = "Unexpected error"
            if isinstance(e, ProgrammingError):
                error_type = "SQL syntax error"
            elif isinstance(e, DatabaseError):
                error_type = "Database error"
            log(f"{error_type}: {str(e)}")
            previous_errors = list(source_state.get("previous_sql_errors", []))
            previous_errors.append({"sql": sql_query, "error": f"{error_type}: {str(e)}", "error_type": error_type})
            return build_source_state_update(state, {
                "sql_execution_result": SQL_UNKNOWN_ERROR if error_type == "Unexpected error" else SQL_SYNTAX_ERROR,
                "previous_sql_errors": previous_errors,
            }, sql_source_type)

    def regenerate_sql_node(state: SQLGraphState) -> dict:
        source_state = get_source_state(state, sql_source_type)
        question = source_state["rewrite_question"]
        tables = source_state["tables"]
        previous_errors = source_state.get("previous_sql_errors", [])
        retry_count = source_state.get("sql_retry_count", 0) + 1

        system_prompt = (
            get_text2sql_dialect_prompt_template(dialect)
            .replace("[table_schema]", _get_table_schema_prompt(tables))
            .replace("[examples]", _get_relevant_sql_examples_prompt(question, tables))
            .replace("[time_field_placeholder]", datetime.datetime.now().strftime(datetime_format))
        )
        user_prompt = f"Generate a SQL query for the question: {question}"
        if previous_errors:
            user_prompt += "\n\nPrevious attempts failed with errors:"
            for i, err in enumerate(previous_errors, 1):
                user_prompt += f"\n\nAttempt {i}:\nSQL: {err['sql']}\nError: {err['error']}"
            user_prompt += "\n\nPlease analyze the errors above and generate a corrected SQL query."

        messages = [SystemMessage(system_prompt)] + list(source_state["messages"]) + [HumanMessage(user_prompt)]
        response = llm.invoke(messages)
        response_content = get_text_from_content(response.content)
        sql_query = response_content.replace("```sql", "").replace("```", "").strip()

        if not sql_query:
            log(f"Generated SQL query is empty. LLM output: {response.content}")
            return build_source_state_update(state, {
                "messages": [AIMessage(f"Failed to regenerate valid SQL after {retry_count} attempts.")],
                "sql": "",
                "sql_retry_count": retry_count,
                "sql_execution_result": SQL_NA,
            }, sql_source_type)
        return build_source_state_update(
            state,
            {"sql": sql_query, "sql_retry_count": retry_count, "sql_execution_result": ""},
            sql_source_type,
        )

    viz_node = _create_visualization_node(visualization_service, visualization_mode)
    return generate_sql_node, execute_sql_node, regenerate_sql_node, viz_node


# ===================================================================
# Elasticsearch nodes  (registered as "elasticsearch")
# ===================================================================

_es_text2es_prompt_cache: str | None = None


def _get_text2es_prompt_template() -> str:
    global _es_text2es_prompt_cache
    if _es_text2es_prompt_cache is None:
        prompt = get_prompt_text("text2es_prompt")
        _es_text2es_prompt_cache = (
            prompt
            .replace("[organization]", get_organization())
            .replace("[basic_knowledge_glossary]", get_basic_knowledge())
        )
    return _es_text2es_prompt_cache


def _flatten_mapping_properties(properties: dict[str, Any], prefix: str = "") -> list[dict[str, str]]:
    """Flatten nested ES mapping properties into a flat field list."""
    fields: list[dict[str, str]] = []
    for name, prop in properties.items():
        full_name = f"{prefix}.{name}" if prefix else name
        if "properties" in prop:
            fields.extend(_flatten_mapping_properties(prop["properties"], full_name))
        else:
            fields.append({"field_name": full_name, "type": prop.get("type", "object")})
    return fields


@register_query_nodes_factory("elasticsearch")
def _create_es_nodes(
    llm: BaseChatModel,
    catalog: CatalogStore,
    dialect: str = "",
    visualization_mode: str | None = "rule",
) -> tuple[Callable, Callable, Callable, Callable]:
    """Create ES DSL generation / execution / retry / visualization nodes."""

    visualization_service = VisualizationService(llm if visualization_mode == "llm" else None)

    # -- helpers --

    def _get_index_schema_prompt(indices_fields: list[dict[str, Any]]) -> str:
        """Build prompt section describing selected indices and their mappings."""
        parts: list[str] = []
        all_meta = catalog.get_metadata()
        for idx_dict in indices_fields:
            index_key = idx_dict["index"]
            meta = all_meta.get(index_key, {})
            mapping = meta.get("mapping", {})
            properties = mapping.get("properties", {})
            flat_fields = _flatten_mapping_properties(properties)

            desc = meta.get("description", "")
            desc_part = f"\n{desc}" if desc else ""
            rule = meta.get("query_rule", "")
            rule_part = f"\n### Query Rule:\n{rule}" if rule else ""

            fields_text = "\n".join(f"- {f['field_name']} ({f['type']})" for f in flat_fields) or "  (no fields)"
            parts.append(
                f"## Index: {index_key}{desc_part}{rule_part}"
                f"\n### Fields:\n{fields_text}"
            )
        return "\n\n".join(parts)

    def _get_relevant_es_examples_prompt(question: str, indices_fields: list[dict[str, Any]]) -> str:
        """Retrieve relevant query examples for the selected indices."""
        index_keys = {d["index"] for d in indices_fields}
        all_examples = catalog.get_query_examples()
        examples: list[str] = []
        for q, answer, idx_list in all_examples:
            if q == "null" or not q:
                continue
            if any(k in index_keys for k in idx_list):
                examples.append(f"<example>\nQ: {q}\nA: {answer}\n</example>\n")
        return "\n".join(examples)

    def _extract_index_name(index_key: str) -> str:
        """Extract the bare index name from a ``database.index`` key."""
        return index_key.rsplit(".", 1)[-1] if "." in index_key else index_key

    def _execute_es_query(query_dsl: str, indices_fields: list[dict[str, Any]]) -> tuple[dict, str]:
        """Execute an ES query DSL and return ``(schema_info, csv_data)``."""
        es_client = catalog.get_engine()
        body = json.loads(query_dsl)

        target_indices = [_extract_index_name(d["index"]) for d in indices_fields]
        index_pattern = ",".join(target_indices)

        response = es_client.search(index=index_pattern, body=body)

        hits = response.get("hits", {}).get("hits", [])
        aggs = response.get("aggregations", {})

        if aggs:
            rows = _flatten_aggregations(aggs)
        elif hits:
            rows = [hit.get("_source", {}) for hit in hits]
        else:
            rows = []

        if not rows:
            return {"columns": [], "row_count": 0}, ""

        df = pd.DataFrame(rows)
        schema_info = _analyze_dataframe_schema(df)
        csv_data = df.to_csv(index=False)
        return schema_info, csv_data

    def _flatten_aggregations(aggs: dict) -> list[dict]:
        """Best-effort flattening of ES aggregation results into tabular rows."""
        rows: list[dict] = []
        for agg_name, agg_data in aggs.items():
            buckets = agg_data.get("buckets", [])
            if buckets:
                for bucket in buckets:
                    row: dict[str, Any] = {agg_name: bucket.get("key", "")}
                    row["doc_count"] = bucket.get("doc_count", 0)
                    for sub_key, sub_val in bucket.items():
                        if isinstance(sub_val, dict) and "value" in sub_val:
                            row[sub_key] = sub_val["value"]
                        elif isinstance(sub_val, dict) and "buckets" in sub_val:
                            pass
                    rows.append(row)
            elif "value" in agg_data:
                rows.append({agg_name: agg_data["value"]})
        return rows

    # -- nodes --

    def generate_query_node(state: ESGraphState) -> dict:
        source_state = get_source_state(state, "elasticsearch")
        if "rewrite_question" not in source_state:
            log("Missing rewrite question, skipping ES query generation.")
            return {}
        if "indices" not in source_state or len(source_state["indices"]) == 0:
            log("Missing indices, skipping ES query generation.")
            return {}

        question = source_state["rewrite_question"]
        indices_fields = source_state["indices"]

        system_prompt = (
            _get_text2es_prompt_template()
            .replace("[index_schema]", _get_index_schema_prompt(indices_fields))
            .replace("[examples]", _get_relevant_es_examples_prompt(question, indices_fields))
            .replace("[time_field_placeholder]", datetime.datetime.now().strftime(datetime_format))
        )
        user_prompt = f"Generate an Elasticsearch query DSL for the question: {question}"
        messages = [SystemMessage(system_prompt)] + list(source_state["messages"]) + [HumanMessage(user_prompt)]

        response = llm.invoke(messages)
        response_content = get_text_from_content(response.content)
        query_dsl = response_content.replace("```json", "").replace("```", "").strip()

        if not query_dsl or query_dsl.lower() == "null":
            log(f"Generated ES query DSL is empty. LLM output: {response.content}")
            return build_source_state_update(state, {
                "messages": [AIMessage(response_content)],
                "query_dsl": "",
                "query_retry_count": 0,
                "query_execution_result": "",
                "previous_query_errors": [],
            }, "elasticsearch")
        return build_source_state_update(state, {
            "query_dsl": query_dsl,
            "query_retry_count": 0,
            "query_execution_result": "",
            "previous_query_errors": [],
        }, "elasticsearch")

    def execute_query_node(state: ESGraphState) -> dict:
        source_state = get_source_state(state, "elasticsearch")
        query_dsl = source_state.get("query_dsl", "").strip()
        if not query_dsl:
            return build_source_state_update(
                state,
                {"query_execution_result": SQL_NA, "messages": [AIMessage("No ES query DSL to execute")]},
                "elasticsearch",
            )

        indices_fields = source_state.get("indices", [])
        try:
            log(f"Executing Elasticsearch DSL:\n{query_dsl}")
            schema_info, csv_result = _execute_es_query(query_dsl, indices_fields)
            result_text = f"```json\n{query_dsl}\n```\nES Result:\n```csv\n{csv_result}\n```"
            return build_source_state_update(state, {
                "query_execution_result": SQL_SUCCESS,
                "schema_info": schema_info,
                "data": csv_result,
                "messages": [AIMessage(result_text)],
            }, "elasticsearch")
        except json.JSONDecodeError as e:
            log(f"Invalid JSON in ES query DSL: {str(e)}")
            previous_errors = list(source_state.get("previous_query_errors", []))
            previous_errors.append({
                "query_dsl": query_dsl,
                "error": f"Invalid JSON: {str(e)}",
                "error_type": "JSON parse error",
            })
            return build_source_state_update(
                state,
                {"query_execution_result": SQL_SYNTAX_ERROR, "previous_query_errors": previous_errors},
                "elasticsearch",
            )
        except Exception as e:
            error_type = "ES query error"
            log(f"{error_type}: {str(e)}")
            previous_errors = list(source_state.get("previous_query_errors", []))
            previous_errors.append({
                "query_dsl": query_dsl,
                "error": f"{error_type}: {str(e)}",
                "error_type": error_type,
            })
            return build_source_state_update(state, {
                "query_execution_result": SQL_UNKNOWN_ERROR,
                "previous_query_errors": previous_errors,
            }, "elasticsearch")

    def regenerate_query_node(state: ESGraphState) -> dict:
        source_state = get_source_state(state, "elasticsearch")
        question = source_state["rewrite_question"]
        indices_fields = source_state["indices"]
        previous_errors = source_state.get("previous_query_errors", [])
        retry_count = source_state.get("query_retry_count", 0) + 1

        system_prompt = (
            _get_text2es_prompt_template()
            .replace("[index_schema]", _get_index_schema_prompt(indices_fields))
            .replace("[examples]", _get_relevant_es_examples_prompt(question, indices_fields))
            .replace("[time_field_placeholder]", datetime.datetime.now().strftime(datetime_format))
        )
        user_prompt = f"Generate an Elasticsearch query DSL for the question: {question}"
        if previous_errors:
            user_prompt += "\n\nPrevious attempts failed with errors:"
            for i, err in enumerate(previous_errors, 1):
                user_prompt += f"\n\nAttempt {i}:\nQuery DSL: {err['query_dsl']}\nError: {err['error']}"
            user_prompt += "\n\nPlease analyze the errors above and generate a corrected ES query DSL."

        messages = [SystemMessage(system_prompt)] + list(source_state["messages"]) + [HumanMessage(user_prompt)]
        response = llm.invoke(messages)
        response_content = get_text_from_content(response.content)
        query_dsl = response_content.replace("```json", "").replace("```", "").strip()

        if not query_dsl:
            log(f"Regenerated ES query DSL is empty. LLM output: {response.content}")
            return build_source_state_update(state, {
                "messages": [AIMessage(f"Failed to regenerate valid ES query after {retry_count} attempts.")],
                "query_dsl": "",
                "query_retry_count": retry_count,
                "query_execution_result": SQL_NA,
            }, "elasticsearch")
        return build_source_state_update(
            state,
            {"query_dsl": query_dsl, "query_retry_count": retry_count, "query_execution_result": ""},
            "elasticsearch",
        )

    viz_node = _create_visualization_node(visualization_service, visualization_mode)
    return generate_query_node, execute_query_node, regenerate_query_node, viz_node


# ===================================================================
# Conditional edge helpers  (shared / backward-compatible)
# ===================================================================


def should_execute_sql(state: SQLGraphState) -> str:
    """Conditional edge: execute SQL if generated, else end."""
    return "execute_sql" if get_source_state(state, "sql").get("sql", "") else "end"


def should_execute_es_query(state: ESGraphState) -> str:
    """Conditional edge: execute ES query if generated, else end."""
    return "execute_query" if get_source_state(state, "elasticsearch").get("query_dsl", "") else "end"


def should_retry_sql(state: SQLGraphState) -> str:
    """Conditional edge: retry SQL or end."""
    source_state = get_source_state(state, "sql")
    execution_result = source_state.get("sql_execution_result", "")
    retry_count = source_state.get("sql_retry_count", 0)
    if execution_result in (SQL_SUCCESS, SQL_EXECUTE_TIMEOUT):
        return "end"
    elif retry_count < 3:
        return "regenerate_sql"
    else:
        if retry_count >= 3:
            previous_errors = source_state.get("previous_sql_errors", [])
            if previous_errors:
                last = previous_errors[-1]
                msg = f"```sql\n{last['sql']}\n```\n{last['error']}\nFailed after 3 attempts."
            else:
                msg = "Failed to generate valid SQL after 3 attempts."
        return "end"


# Keep backward-compatible alias
create_sql_nodes = _create_sql_nodes
