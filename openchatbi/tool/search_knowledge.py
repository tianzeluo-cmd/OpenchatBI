"""Tools for searching knowledge bases and schema information.

Supports multiple data source types (SQL databases, Elasticsearch, …).
The tool auto-detects the catalog's ``source_type`` and dispatches to
the appropriate rendering logic.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.tools import tool
from pydantic import BaseModel, Field

from openchatbi import config
from openchatbi.utils import log

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool input schemas
# ---------------------------------------------------------------------------


class SearchInput(BaseModel):
    """Input schema for knowledge search tool."""

    reasoning: str = Field(description="Reason for using this search tool")
    query_list: list[str] = Field(description="Query terms to search (max 5, avoid duplicates)")
    knowledge_bases: list[str] = Field(
        description="""Knowledge bases to search, options are:
            - `"columns"`: The description, alias of columns/fields, including dimensions and metrics.
            - `"business"`: The business knowledge."""
    )
    with_table_list: bool = Field(
        description=(
            "Include table/index list for columns/fields "
            "(only set to True when user asks about entity-field relationships)"
        )
    )


class ShowSchemaInput(BaseModel):
    """Input schema for show schema tool."""

    reasoning: str = Field(description="Reason for showing schema")
    tables: list[str] = Field(description="Full entity names (table or index) to show (max 5)")


# ---------------------------------------------------------------------------
# Public tools
# ---------------------------------------------------------------------------


@tool("search_knowledge", args_schema=SearchInput, return_direct=False, infer_schema=True)
def search_knowledge(
    reasoning: str, query_list: list[str], knowledge_bases: list[str], with_table_list: bool = False
) -> dict[str, str]:
    """Search relevant knowledge from knowledge bases.

    Returns:
        Dict[str, str]: Search results for each knowledge base.
    """
    log(f"Search knowledge, query_list={query_list}, knowledge_bases={knowledge_bases}, reasoning={reasoning}")
    source_type = _get_source_type()
    final_results: dict[str, str] = {}
    if "columns" in knowledge_bases:
        if source_type == "elasticsearch":
            field_results = _search_fields_from_es_catalog(query_list, with_table_list)
            final_results["columns"] = f"# Relevant Fields and Description:\n{field_results}"
        else:
            column_results = _search_columns_from_sql_catalog(query_list, with_table_list)
            final_results["columns"] = f"# Relevant Columns and Description:\n{column_results}"
    return final_results


@tool("show_schema", args_schema=ShowSchemaInput, return_direct=False, infer_schema=True)
def show_schema(reasoning: str, tables: list[str]) -> list[str]:
    """Show entity schemas including description, fields/columns, and derived metrics.

    Returns:
        list[str]: Schema information for each entity.
    """
    log(f"Show schema, tables={tables}, reasoning={reasoning}")
    source_type = _get_source_type()
    if source_type == "elasticsearch":
        return _list_indices_from_catalog(tables)
    return _list_tables_from_catalog(tables)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_source_type() -> str:
    try:
        catalog_store = config.get().catalog_store
        return catalog_store.get_data_warehouse_config().get("source_type", "sql")
    except (ValueError, AttributeError):
        return "sql"


# ===================================================================
# SQL-specific logic
# ===================================================================


def _search_columns_from_sql_catalog(query_list: list[str], with_table_list: bool) -> str:
    from openchatbi.catalog.schema_retrival import col_dict, column_tables_mapping, get_relevant_columns

    relevant_column_set: set[str] = set()
    for keywords in query_list:
        parts = keywords.split(" ")
        relevant_columns = get_relevant_columns(parts, parts, parts)
        relevant_column_set.update(relevant_columns)
    column_results = _render_sql_columns(relevant_column_set, with_table_list, col_dict, column_tables_mapping)
    return "\n".join(column_results)


def _list_tables_from_catalog(tables: list[str]) -> list[str]:
    catalog_store = config.get().catalog_store
    from openchatbi.catalog.schema_retrival import col_dict, column_tables_mapping

    result: list[str] = []
    for table_name in tables:
        table_info = catalog_store.get_table_information(table_name)
        if not table_info:
            continue
        table_desc = f"Table: `{table_name}` \n# Description: {table_info['description']}\n"
        columns = catalog_store.get_column_list(table_name)
        column_names = [info["column_name"] for info in columns]
        column_results = _render_sql_columns(column_names, False, col_dict, column_tables_mapping)
        table_desc += "# Columns:\n"
        table_desc += "\n".join(column_results)
        if table_info.get("derived_metric"):
            table_desc += "## Derived metrics:\n"
            table_desc += table_info["derived_metric"]
        result.append(table_desc)
    return result


def _render_sql_columns(
    column_list, with_table_list: bool, col_dict: dict, column_tables_mapping: dict
) -> list[str]:
    column_results: list[str] = []
    for column_name in column_list:
        if column_name not in col_dict:
            continue
        column = col_dict[column_name]
        column_desc = (
            f"## {column['column_name']}"
            f"\n- Column Category: {column['category']}"
            f"\n- Display Name: {column['display_name']} "
            f"\n- Description \"{column['description']}\""
        )
        if with_table_list:
            table_list = column_tables_mapping.get(column_name, [])
            column_desc += f"\n- Related Tables: {table_list}"
        column_results.append(column_desc)
    return column_results

# ===================================================================
# Elasticsearch-specific logic
# ===================================================================


def _flatten_mapping_properties(
    properties: dict[str, Any], prefix: str = ""
) -> list[dict[str, str]]:
    """Flatten nested ES mapping properties into a flat field list."""
    fields: list[dict[str, str]] = []
    for name, prop in properties.items():
        full_name = f"{prefix}.{name}" if prefix else name
        if "properties" in prop:
            fields.extend(_flatten_mapping_properties(prop["properties"], full_name))
        else:
            fields.append({"field_name": full_name, "type": prop.get("type", "object")})
    return fields


def _search_fields_from_es_catalog(query_list: list[str], with_index_list: bool) -> str:
    """Search fields from ES catalog metadata by keyword matching."""
    catalog_store = config.get().catalog_store
    all_meta = catalog_store.get_metadata()
    if not all_meta:
        return "(no ES metadata available)"

    query_tokens = {t.lower() for q in query_list for t in q.split()}

    field_results: list[str] = []
    for index_key, meta in all_meta.items():
        mapping = meta.get("mapping", {})
        properties = mapping.get("properties", {})
        flat_fields = _flatten_mapping_properties(properties)

        # Match against field names
        for f in flat_fields:
            field_name_lower = f["field_name"].lower()
            if any(tok in field_name_lower for tok in query_tokens):
                desc = (
                    f"## {f['field_name']}"
                    f"\n- Type: {f['type']}"
                )
                if with_index_list:
                    desc += f"\n- Index: {index_key}"
                field_results.append(desc)

        # Match against index name
        index_name_lower = index_key.lower()
        if any(tok in index_name_lower for tok in query_tokens):
            fields_summary = ", ".join(f["field_name"] for f in flat_fields)
            desc = meta.get("description", "")
            field_results.append(
                f"## Index: {index_key}"
                f"\n- Description: {desc}"
                f"\n- Fields: [{fields_summary}]"
            )

    if not field_results:
        # No matches at all — return all available indices so the Agent can discover them
        index_summaries: list[str] = []
        for index_key, meta in all_meta.items():
            mapping = meta.get("mapping", {})
            properties = mapping.get("properties", {})
            flat_fields = _flatten_mapping_properties(properties)
            fields_summary = ", ".join(f["field_name"] for f in flat_fields)
            desc = meta.get("description", "")
            index_summaries.append(
                f"## Index: {index_key}"
                f"\n- Description: {desc}"
                f"\n- Fields: [{fields_summary}]"
            )
        return "(no matching fields found, but the following indices are available)\n" + "\n".join(index_summaries)
    return "\n".join(field_results)


def _list_indices_from_catalog(index_keys: list[str]) -> list[str]:
    """Get index information from ES catalog metadata."""
    catalog_store = config.get().catalog_store
    all_meta = catalog_store.get_metadata()
    result: list[str] = []

    for index_key in index_keys:
        meta = all_meta.get(index_key, {})
        if not meta:
            continue
        description = meta.get("description", "")
        mapping = meta.get("mapping", {})
        properties = mapping.get("properties", {})
        flat_fields = _flatten_mapping_properties(properties)

        index_desc = f"Index: `{index_key}`\n# Description: {description}\n"
        index_desc += "# Fields:\n"
        for f in flat_fields:
            index_desc += f"- {f['field_name']} ({f['type']})\n"

        query_rule = meta.get("query_rule", "")
        if query_rule:
            index_desc += f"## Query Rule:\n{query_rule}"

        result.append(index_desc)
    return result


# Backward-compatible aliases (used by existing tests)
search_column_from_catalog = _search_columns_from_sql_catalog
list_table_from_catalog = _list_tables_from_catalog

