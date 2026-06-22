"""State classes for OpenChatBI graph execution."""
from __future__ import annotations
import logging

from typing import Annotated, Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import MessagesState
from langgraph.types import Send

logger = logging.getLogger(__name__)

def add_history_messages(left: list, right: list):
    if left:
        total_messages = left + right
    else:
        total_messages = right
    return total_messages


def merge_query_states(left: dict[str, dict[str, Any]] | None, right: dict[str, dict[str, Any]] | None):
    """Merge nested per-source query-state buckets."""
    merged: dict[str, dict[str, Any]] = {}
    for source_states in (left or {}, right or {}):
        for source_type, bucket in source_states.items():
            existing = dict(merged.get(source_type, {}))
            existing.update(bucket)
            merged[source_type] = existing
    return merged

# ---------------------------------------------------------------------------
# Query-state registry
# ---------------------------------------------------------------------------
_QUERY_STATE_REGISTRY: dict[str, type[MessagesState]] = {}
def register_query_state(source_type: str):
    """Class decorator that registers a query graph-state class.
    Args:
        source_type: Identifier matching ``data_warehouse_config["source_type"]``
                     (e.g. ``"sql"``, ``"elasticsearch"``).
    """
    def decorator(cls):
        if source_type in _QUERY_STATE_REGISTRY:
            logger.warning(
                "Overwriting query-state registration for %r: %s -> %s",
                source_type,
                _QUERY_STATE_REGISTRY[source_type].__name__,
                cls.__name__,
            )
        _QUERY_STATE_REGISTRY[source_type] = cls
        return cls
    return decorator
def get_query_state_class(source_type: str) -> type[MessagesState]:
    """Return the registered query-state class for *source_type*.
    Raises:
        ValueError: If *source_type* has not been registered.
    """
    cls = _QUERY_STATE_REGISTRY.get(source_type)
    if cls is None:
        raise ValueError(
            f"Unknown query-state source type: {source_type!r}. "
            f"Available: {list(_QUERY_STATE_REGISTRY.keys())}"
        )
    return cls
def get_registered_query_states() -> dict[str, type[MessagesState]]:
    """Return a copy of the full query-state registry."""
    return dict(_QUERY_STATE_REGISTRY)

class AgentState(MessagesState):
    """State for the main agent graph execution.

    Extends MessagesState with additional fields for routing and responses.
    """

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

class QueryRuntimeState(MessagesState):
    """Shared query runtime state with per-source buckets."""

    active_source_type: str
    query_states: Annotated[dict[str, dict[str, Any]], merge_query_states]


@register_query_state("sql")
@register_query_state("mysql")
class SQLGraphState(QueryRuntimeState):
    """State for SQL generation subgraph.

    Contains rewritten question, table selection, extracted entities, and generated SQL.
    """

    rewrite_question: str
    tables: list[dict[str, Any]]
    info_entities: dict[str, Any]
    sql: str
    sql_retry_count: int
    sql_execution_result: str
    schema_info: dict[str, Any]  # Data schema analysis results
    data: str  # CSV data for display
    previous_sql_errors: list[dict[str, Any]]
    visualization_dsl: dict[str, Any]


@register_query_state("elasticsearch")
class ESGraphState(QueryRuntimeState):
    """State for Elasticsearch query generation subgraph.
    Contains rewritten question, index selection, and generated ES query DSL.
    """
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


class InputState(MessagesState):
    """Input state schema for the main graph."""

    pass


class OutputState(MessagesState):
    """Output state schema for the main graph."""

    pass


class SQLOutputState(MessagesState):
    """Output state schema for the SQL generation subgraph."""

    rewrite_question: str
    tables: list[dict[str, Any]]
    sql: str
    schema_info: dict[str, Any]  # Data schema analysis results
    data: str  # CSV data for display
    visualization_dsl: dict[str, Any]


class ESOutputState(MessagesState):
    """Output state schema for the ES query subgraph."""
    rewrite_question: str
    indices: list[dict[str, Any]]
    query_dsl: str
    schema_info: dict[str, Any]
    data: str
    visualization_dsl: dict[str, Any]


def get_source_state(state: dict[str, Any], source_type: str | None = None) -> dict[str, Any]:
    """Return the active per-source bucket, falling back to flat legacy state."""
    resolved_source_type = source_type or state.get("active_source_type")
    query_states = state.get("query_states")
    if isinstance(query_states, dict) and resolved_source_type:
        bucket = dict(query_states.get(resolved_source_type, {}))
        if not bucket and state.get("active_source_type") in query_states:
            bucket = dict(query_states.get(state.get("active_source_type"), {}))
        if "messages" not in bucket and "messages" in state:
            bucket["messages"] = state.get("messages", [])
        return bucket
    return state


def build_source_state_update(
    state: dict[str, Any], updates: dict[str, Any], source_type: str | None = None
) -> dict[str, Any]:
    """Build a state update compatible with both flat and bucketed query states."""
    resolved_source_type = source_type or state.get("active_source_type")
    query_states = state.get("query_states")
    if not isinstance(query_states, dict) or not resolved_source_type:
        return updates

    merged_query_states = dict(query_states)
    bucket = dict(merged_query_states.get(resolved_source_type, {}))
    bucket.update(updates)
    merged_query_states[resolved_source_type] = bucket

    result: dict[str, Any] = {
        "active_source_type": resolved_source_type,
        "query_states": merged_query_states,
    }
    result.update(updates)
    return result
