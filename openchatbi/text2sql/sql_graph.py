"""Query generation graph construction and execution.

Supports multiple data source types (SQL, Elasticsearch, …) via the
graph-state and schema-linker registries.  The ``source_type`` in the
catalog's data-warehouse config determines which state class and linker
are used.
"""

from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, interrupt

from langchain_openai.chat_models.base import BaseChatOpenAI

from openchatbi import config
from openchatbi.catalog import CatalogStore
from openchatbi.constants import SQL_SUCCESS
from openchatbi.graph_state import (
    ESGraphState,
    ESOutputState,
    InputState,
    SQLGraphState,
    SQLOutputState,
    build_source_state_update,
    get_query_state_class,
    get_source_state,
)
from openchatbi.llm.llm import get_llm, get_text2sql_llm
from openchatbi.text2sql.extraction import information_extraction, information_extraction_conditional_edges
from openchatbi.text2sql.generate_sql import (
    create_query_nodes,
    should_execute_es_query,
    should_execute_sql,
)
from openchatbi.text2sql.schema_linking import schema_linking
from openchatbi.tool.ask_human import AskHuman
from openchatbi.tool.search_knowledge import search_knowledge

_OUTPUT_STATE_MAP: dict[str, type] = {
    "sql": SQLOutputState,
    "mysql": SQLOutputState,
    "elasticsearch": ESOutputState,
}


def ask_human(state):
    """Node function to ask human for additional information or clarification."""
    tool_call = state["messages"][-1].tool_calls[0]
    tool_call_id = tool_call["id"]
    args = tool_call["args"]
    user_feedback = interrupt({"text": args["question"], "buttons": args.get("options", None)})
    tool_message = [{"tool_call_id": tool_call_id, "type": "tool", "content": user_feedback}]
    return {"messages": tool_message, "user_input": user_feedback}


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------


def _should_viz_or_retry_sql(state: SQLGraphState) -> str:
    source_state = get_source_state(state, "sql")
    execution_result = source_state.get("sql_execution_result", "")
    retry_count = source_state.get("sql_retry_count", 0)
    if execution_result == SQL_SUCCESS:
        return "generate_visualization"
    elif retry_count < 3 and execution_result not in ("SQL_EXECUTE_TIMEOUT",):
        return "regenerate_sql"
    return "end"


def _should_viz_or_retry_es(state: ESGraphState) -> str:
    source_state = get_source_state(state, "elasticsearch")
    execution_result = source_state.get("query_execution_result", "")
    retry_count = source_state.get("query_retry_count", 0)
    if execution_result == SQL_SUCCESS:
        return "generate_visualization"
    elif retry_count < 3:
        return "regenerate_query"
    return "end"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_sql_graph(
    catalog: CatalogStore, checkpointer: Checkpointer, memory_store: BaseStore, llm_provider: str | None = None
) -> CompiledStateGraph:
    """Build query generation graph with nodes and edges.

    Automatically selects the correct graph state, output state, schema
    linker, and query nodes based on the catalog's ``source_type``.
    """
    source_type = catalog.get_data_warehouse_config().get("source_type", "sql")
    state_class = get_query_state_class(source_type)
    output_state_class = _OUTPUT_STATE_MAP.get(source_type, SQLOutputState)

    tools = [search_knowledge, AskHuman]
    search_tool_node = ToolNode([search_knowledge])
    default_llm = get_llm(llm_provider)
    if isinstance(default_llm, BaseChatOpenAI):
        llm_with_tools = default_llm.bind_tools(tools, strict=True).bind(response_format={"type": "json_object"})
    else:
        llm_with_tools = default_llm.bind_tools(tools)

    generate_node, execute_node, regenerate_node, viz_node = create_query_nodes(
        get_text2sql_llm(llm_provider),
        catalog,
        dialect=config.get().dialect,
        visualization_mode=config.get().visualization_mode,
    )

    graph = StateGraph(state_class, input_schema=InputState, output_schema=output_state_class)

    def initialize_query_state(state):
        source_messages = list(state.get("messages", []))
        return build_source_state_update(
            {
                **state,
                "active_source_type": source_type,
                "query_states": dict(state.get("query_states", {})),
            },
            {"messages": source_messages},
            source_type,
        )

    # — common nodes —
    graph.add_node("initialize_query_state", initialize_query_state)
    graph.add_node("search_knowledge", search_tool_node)
    graph.add_node("ask_human", ask_human)
    graph.add_node("information_extraction", information_extraction(llm_with_tools, source_type))
    graph.add_node("schema_selection", schema_linking(default_llm, catalog))

    graph.add_edge(START, "initialize_query_state")
    graph.add_edge("initialize_query_state", "information_extraction")
    graph.add_edge("ask_human", "information_extraction")
    graph.add_edge("search_knowledge", "information_extraction")

    graph.add_conditional_edges(
        "information_extraction",
        information_extraction_conditional_edges,
        {
            "ask_human": "ask_human",
            "search_knowledge": "search_knowledge",
            "next": "schema_selection",
            "end": END,
        },
    )

    if source_type == "elasticsearch":
        _wire_es_nodes(graph, generate_node, execute_node, regenerate_node, viz_node)
    else:
        _wire_sql_nodes(graph, generate_node, execute_node, regenerate_node, viz_node)

    return graph.compile(name="query_graph", checkpointer=checkpointer, store=memory_store)


# ---------------------------------------------------------------------------
# Source-specific graph wiring
# ---------------------------------------------------------------------------


def _wire_sql_nodes(graph, generate_node, execute_node, regenerate_node, viz_node):
    """Wire SQL-specific nodes: generate → execute → retry / visualise."""
    graph.add_node("generate_sql", generate_node)
    graph.add_node("execute_sql", execute_node)
    graph.add_node("regenerate_sql", regenerate_node)
    graph.add_node("generate_visualization", viz_node)

    graph.add_edge("schema_selection", "generate_sql")
    graph.add_conditional_edges("generate_sql", should_execute_sql, {"execute_sql": "execute_sql", "end": END})
    graph.add_conditional_edges("regenerate_sql", should_execute_sql, {"execute_sql": "execute_sql", "end": END})
    graph.add_conditional_edges(
        "execute_sql",
        _should_viz_or_retry_sql,
        {"generate_visualization": "generate_visualization", "regenerate_sql": "regenerate_sql", "end": END},
    )
    graph.add_edge("generate_visualization", END)


def _wire_es_nodes(graph, generate_node, execute_node, regenerate_node, viz_node):
    """Wire ES-specific nodes: generate → execute → retry / visualise."""
    graph.add_node("generate_query", generate_node)
    graph.add_node("execute_query", execute_node)
    graph.add_node("regenerate_query", regenerate_node)
    graph.add_node("generate_visualization", viz_node)

    graph.add_edge("schema_selection", "generate_query")
    graph.add_conditional_edges(
        "generate_query", should_execute_es_query, {"execute_query": "execute_query", "end": END}
    )
    graph.add_conditional_edges(
        "regenerate_query", should_execute_es_query, {"execute_query": "execute_query", "end": END}
    )
    graph.add_conditional_edges(
        "execute_query",
        _should_viz_or_retry_es,
        {"generate_visualization": "generate_visualization", "regenerate_query": "regenerate_query", "end": END},
    )
    graph.add_edge("generate_visualization", END)
