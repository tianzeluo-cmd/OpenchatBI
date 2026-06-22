"""LangSmith observability helpers for OpenChatBI."""

from __future__ import annotations

import os
from typing import Any

from openchatbi.config_loader import Config

try:  # pragma: no cover
    from langsmith.run_helpers import get_current_run_tree
except ImportError:  # pragma: no cover
    get_current_run_tree = None


def _get_catalog_source_type(config: Config) -> str | None:
    warehouse_config = getattr(config, "data_warehouse_config", None) or {}
    source_type = warehouse_config.get("source_type")
    if isinstance(source_type, str) and source_type:
        return source_type
    return None


def get_default_observability_tags(
    config: Config,
    *,
    provider: str | None = None,
    extra_tags: list[str] | None = None,
) -> list[str]:
    """Build default LangSmith tags for one request."""
    tags = [
        "openchatbi",
        os.environ.get("OPENCHATBI_ENV", "local"),
        _get_catalog_source_type(config) or "unknown-source",
    ]
    if provider:
        tags.append(f"provider:{provider}")
    if extra_tags:
        tags.extend(extra_tags)
    return list(dict.fromkeys(tag for tag in tags if tag))


def get_default_observability_metadata(
    config: Config,
    *,
    user_id: str,
    thread_id: str,
    provider: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build default LangSmith metadata for one request."""
    metadata = {
        "application": "openchatbi",
        "environment": os.environ.get("OPENCHATBI_ENV", "local"),
        "organization": getattr(config, "organization", None),
        "dialect": getattr(config, "dialect", None),
        "catalog_source_type": _get_catalog_source_type(config),
        "provider": provider or getattr(config, "llm_provider", None),
        "user_id": user_id,
        "thread_id": thread_id,
        "prompt_version": os.environ.get("OPENCHATBI_PROMPT_VERSION", "unknown"),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def enrich_run_config(
    run_config: dict[str, Any] | None,
    *,
    config: Config,
    user_id: str,
    thread_id: str,
    provider: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge OpenChatBI observability tags and metadata into a LangGraph run config."""
    normalized = dict(run_config or {})
    configurable = dict(normalized.get("configurable", {}))
    configurable.setdefault("thread_id", thread_id)
    configurable.setdefault("user_id", user_id)
    normalized["configurable"] = configurable

    merged_tags = get_default_observability_tags(config, provider=provider, extra_tags=normalized.get("tags"))
    if tags:
        merged_tags.extend(tags)
    normalized["tags"] = list(dict.fromkeys(tag for tag in merged_tags if tag))

    merged_metadata = get_default_observability_metadata(
        config,
        user_id=user_id,
        thread_id=thread_id,
        provider=provider,
        extra_metadata=normalized.get("metadata"),
    )
    if metadata:
        merged_metadata.update(metadata)
    normalized["metadata"] = merged_metadata
    return normalized


def update_current_trace(*, metadata: dict[str, Any] | None = None, tags: list[str] | None = None) -> None:
    """Update the active LangSmith run with additional metadata or tags."""
    if get_current_run_tree is None:
        return
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    if metadata:
        run_tree.add_metadata(metadata)
    if tags:
        run_tree.add_tags(tags)
    if metadata or tags:
        try:
            run_tree.patch()
        except Exception:
            pass


def extract_query_observability(sql_graph_response: dict[str, Any], default_source_type: str | None = None) -> dict[str, Any]:
    """Extract text2sql/query execution observability fields from a subgraph response."""
    source_type = (
        sql_graph_response.get("active_source_type")
        or default_source_type
        or ("elasticsearch" if sql_graph_response.get("query_dsl") else "sql")
    )
    selected_schema: list[str] = []
    if isinstance(sql_graph_response.get("tables"), list):
        selected_schema.extend(
            item.get("table") for item in sql_graph_response["tables"] if isinstance(item, dict) and item.get("table")
        )
    if isinstance(sql_graph_response.get("indices"), list):
        selected_schema.extend(
            item.get("index") for item in sql_graph_response["indices"] if isinstance(item, dict) and item.get("index")
        )

    generated_query = sql_graph_response.get("sql") or sql_graph_response.get("query_dsl")
    query_kind = None
    if sql_graph_response.get("sql"):
        query_kind = "sql"
    elif sql_graph_response.get("query_dsl"):
        query_kind = "dsl"

    execution_status = (
        sql_graph_response.get("sql_execution_result")
        or sql_graph_response.get("query_execution_result")
    )
    metadata: dict[str, Any] = {
        "tool_name": "text2sql",
        "catalog_source_type": source_type,
        "selected_schema": selected_schema,
        "generated_query_kind": query_kind,
        "generated_query": generated_query,
        "query_execution_status": execution_status,
    }
    return metadata
