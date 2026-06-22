"""Main agent graph construction and execution logic."""

import datetime
import json
import logging
import re
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.constants import START
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Send, interrupt
from pydantic import BaseModel, Field

from openchatbi import config
from openchatbi.catalog import CatalogStore
from openchatbi.constants import datetime_format
from openchatbi.context_config import get_context_config
from openchatbi.context_manager import ContextManager
from openchatbi.graph_state import AgentState, InputState, OutputState
from openchatbi.llm.llm import call_llm_chat_model_with_retry, get_llm
from openchatbi.observability import extract_query_observability, update_current_trace
from openchatbi.prompts.system_prompt import get_agent_prompt_template, get_router_prompt_template
from openchatbi.runtime import get_runtime_sop_docs_dir
from openchatbi.text2sql.sql_graph import build_sql_graph
from openchatbi.tool.ask_human import AskHuman
from openchatbi.tool.mcp_tools import create_mcp_tools_sync, get_mcp_tools_async
from openchatbi.tool.memory import get_memory_tools
from openchatbi.tool.run_python_code import run_python_code
from openchatbi.tool.save_report import save_report
from openchatbi.tool.search_knowledge import search_knowledge, show_schema
from openchatbi.tool.timeseries_forecast import check_forecast_service_health, timeseries_forecast
from openchatbi.utils import extract_json_from_answer, get_text_from_content, log, recover_incomplete_tool_calls

logger = logging.getLogger(__name__)
_DEFAULT_SOP_DOCS_DIR = Path(__file__).resolve().parent.parent / "sop_docs"


def _coerce_text2sql_tool_call(response: AIMessage, tools: list) -> AIMessage:
    """Convert plain JSON content into a synthetic text2sql tool call when possible."""
    if response.tool_calls:
        return response

    tool_names = {
        tool.name for tool in tools if isinstance(tool, StructuredTool)
    }
    if "text2sql" not in tool_names:
        return response

    try:
        content_text = get_text_from_content(response.content)
        payload = extract_json_from_answer(content_text)
    except Exception:
        return response

    if not isinstance(payload, dict):
        return response

    context = payload.get("context")
    reasoning = payload.get("reasoning")
    if not isinstance(context, str) or not isinstance(reasoning, str):
        return response

    logger.info("Coercing plain JSON response into synthetic text2sql tool call")
    synthetic_tool_call = {
        "id": "call_text2sql_fallback_001",
        "name": "text2sql",
        "args": {
            "reasoning": reasoning,
            "context": context,
        },
        "type": "tool_call",
    }
    return AIMessage(content=response.content, tool_calls=[synthetic_tool_call])


def _invoke_sql_graph_sync(sql_graph: CompiledStateGraph, reasoning: str, context: str) -> str:
    """Run the query subgraph synchronously and return formatted text."""
    log(f"Call SQL graph (sync) with reasoning: {reasoning}, context: {context}")
    try:
        sql_graph_response = sql_graph.invoke({"messages": context})
        update_current_trace(metadata=extract_query_observability(sql_graph_response))
        return _format_sql_response(sql_graph_response)
    except GraphInterrupt as e:
        log(f"Sql graph interrupted:\n{repr(e)}")
        raise e
    except Exception as e:
        log(f"Run sql graph error:\n{repr(e)}")
        traceback.print_exc()
    return "Error occurred when calling Text2SQL tool."


def _build_troubleshooting_sql_graphs(
    default_catalog: CatalogStore,
    checkpointer: Checkpointer,
    memory_store: BaseStore,
    llm_provider: str | None,
) -> tuple[dict[str, CompiledStateGraph], str]:
    """Build query subgraphs for all configured catalogs, keyed by catalog name."""
    cfg = config.get()
    configured_catalog_stores = getattr(cfg, "catalog_stores", None) or {
        getattr(cfg, "default_catalog_store", "default"): default_catalog
    }
    default_catalog_key = getattr(cfg, "default_catalog_store", None) or next(
        iter(configured_catalog_stores.keys()),
        "default",
    )
    sql_graphs = {
        catalog_key: build_sql_graph(
            catalog_store,
            checkpointer=checkpointer,
            memory_store=memory_store,
            llm_provider=llm_provider,
        )
        for catalog_key, catalog_store in configured_catalog_stores.items()
    }
    return sql_graphs, default_catalog_key


def _load_sop_documents() -> list[dict[str, str]]:
    """Load SOP markdown documents from the repository-level sop_docs directory."""
    docs: list[dict[str, str]] = []
    sop_docs_dir = get_runtime_sop_docs_dir() or _DEFAULT_SOP_DOCS_DIR
    if not sop_docs_dir.exists():
        return docs

    for path in sorted(sop_docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md" or path.name.startswith("_"):
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning("Failed to read SOP doc %s: %s", path, exc)
            continue
        if not content:
            continue
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        description_lines: list[str] = []
        for line in lines:
            if line.startswith("#") and description_lines:
                break
            description_lines.append(line.lstrip("#").strip())
            if len(description_lines) >= 5:
                break
        description = " ".join(description_lines)
        applies_to = ""
        issue_types = ""
        for line in lines[:10]:
            lowered = line.lower()
            if lowered.startswith("description:"):
                description = line.split(":", 1)[1].strip()
            elif lowered.startswith("applies to:"):
                applies_to = line.split(":", 1)[1].strip()
            elif lowered.startswith("issue types:"):
                issue_types = line.split(":", 1)[1].strip()
        docs.append(
            {
                "name": path.stem,
                "path": str(path),
                "description": description,
                "applies_to": applies_to,
                "issue_types": issue_types,
                "content": content,
            }
        )
    return docs


def _score_sop_doc(question: str, doc: dict[str, str]) -> int:
    """Simple lexical scoring using the SOP opening description as the main signal."""
    question_tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]{2,}", question.replace("_", " "))
        if token.strip()
    }
    if not question_tokens:
        return 0
    haystacks = [doc.get("name", ""), doc.get("description", "")]
    score = 0
    for token in question_tokens:
        for haystack in haystacks:
            if token in haystack.lower():
                score += 2 if haystack == doc.get("description", "") else 1
    return score


def intent_router_node(llm: BaseChatModel) -> Callable:
    """Classify requests into data query vs troubleshooting."""

    def _route(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        user_message = messages[-1].content if messages else ""
        system_prompt = get_router_prompt_template()
        response = call_llm_chat_model_with_retry(
            llm,
            [SystemMessage(system_prompt)] + messages,
            streaming_tokens=False,
        )
        parsed = {"intent": "data_asset", "parsed_question": str(user_message), "reasoning": ""}
        if response is not None:
            try:
                parsed = extract_json_from_answer(get_text_from_content(response.content))
            except Exception:
                logger.warning("Failed to parse intent router response, defaulting to data_asset")

        intent = parsed.get("intent", "data_asset")
        if intent not in {"data_asset", "troubleshoot"}:
            intent = "data_asset"
        update_current_trace(
            metadata={
                "route_intent": "troubleshooting" if intent == "troubleshoot" else "data_retrieval",
                "intent_reasoning": parsed.get("reasoning", ""),
                "parsed_question": parsed.get("parsed_question", str(user_message)),
            }
        )
        return {
            "intent": intent,
            "parsed_question": parsed.get("parsed_question", str(user_message)),
            "intent_reasoning": parsed.get("reasoning", ""),
        }

    return _route


def route_intent(state: AgentState) -> str:
    """Route after intent classification."""
    return "sop_rag" if state.get("intent") == "troubleshoot" else "llm_node"


def sop_rag_node() -> Callable:
    """Retrieve SOP docs from sop_docs based on the troubleshooting question."""

    def _retrieve(state: AgentState) -> dict[str, Any]:
        question = state.get("parsed_question") or state["messages"][-1].content
        docs = _load_sop_documents()
        if not docs:
            logger.info("No SOP docs found under %s", get_runtime_sop_docs_dir() or _DEFAULT_SOP_DOCS_DIR)
            return {"sop_matches": []}

        ranked = sorted(
            (
                {
                    "name": doc["name"],
                    "path": doc["path"],
                    "description": doc["description"],
                    "content": doc["content"],
                    "score": _score_sop_doc(str(question), doc),
                }
                for doc in docs
            ),
            key=lambda item: (-item["score"], item["name"]),
        )
        matches = [item for item in ranked[:3] if item["score"] > 0] or ranked[:1]
        logger.info("Matched SOP docs: %s", [item["name"] for item in matches])
        return {"sop_matches": matches}

    return _retrieve


def troubleshoot_executor_node(
    llm: BaseChatModel,
    sql_graphs: dict[str, CompiledStateGraph],
    default_catalog_key: str,
) -> Callable:
    """Generate a troubleshooting plan from SOP docs and execute it via repeated text2sql calls."""

    def _execute(state: AgentState) -> dict[str, Any]:
        question = state.get("parsed_question") or state["messages"][-1].content
        sop_matches = state.get("sop_matches", [])
        available_catalogs = list(sql_graphs.keys())
        history_text = "\n".join(
            f"{type(message).__name__}: {getattr(message, 'content', '')}"
            for message in state.get("messages", [])
        )
        sop_context = "\n\n".join(
            (
                f"SOP: {doc['name']}\n"
                f"Description: {doc.get('description', '')}\n"
                f"Applies To: {doc.get('applies_to', '')}\n"
                f"Issue Types: {doc.get('issue_types', '')}\n"
                f"Content:\n{doc.get('content', '')}"
            )
            for doc in sop_matches
        ) or "No SOP document matched. Create a minimal troubleshooting plan from the user's question."

        planning_prompt = (
            "You are an incident troubleshooting planner. Based on the user's question and the SOP excerpts, "
            "produce a diagnostic plan with 1 to 4 concrete text2sql steps. "
            "Each step must contain `catalog`, `name`, `reasoning`, and `context`. "
            f"The `catalog` must be chosen from: {', '.join(available_catalogs)}. "
            "The `context` must be a complete input for the text2sql tool, using this format:\n"
            "History Conversation: ...\nInformation: ...\nUser's latest question: ...\n"
            "Return strict JSON: {\"reasoning\":\"...\",\"steps\":[...]}"
        )
        response = call_llm_chat_model_with_retry(
            llm,
            [
                SystemMessage(planning_prompt),
                HumanMessage(
                    f"User question:\n{question}\n\nConversation:\n{history_text}\n\nSOP material:\n{sop_context}"
                ),
            ],
            streaming_tokens=False,
        )

        plan_payload: dict[str, Any] = {"reasoning": "", "steps": []}
        if response is not None:
            try:
                plan_payload = extract_json_from_answer(get_text_from_content(response.content))
            except Exception:
                logger.warning("Failed to parse troubleshooting plan; falling back to one-step plan")

        steps = plan_payload.get("steps", [])
        if not isinstance(steps, list) or not steps:
            steps = [
                {
                    "catalog": default_catalog_key,
                    "name": "initial_check",
                    "reasoning": "Run an initial data check related to the troubleshooting question.",
                    "context": (
                        f"History Conversation:\n{history_text}\n\n"
                        f"Information:\n{sop_context}\n\n"
                        f"User's latest question:\n{question}"
                    ),
                }
            ]

        troubleshooting_results: list[dict[str, Any]] = []
        normalized_steps: list[dict[str, Any]] = []
        for idx, step in enumerate(steps[:4], start=1):
            step_catalog = str(step.get("catalog") or default_catalog_key)
            if step_catalog not in sql_graphs:
                logger.warning(
                    "Unknown troubleshooting catalog '%s', falling back to '%s'",
                    step_catalog,
                    default_catalog_key,
                )
                step_catalog = default_catalog_key
            step_name = step.get("name") or f"step_{idx}"
            step_reasoning = step.get("reasoning") or f"Troubleshooting step {idx}"
            step_context = step.get("context") or (
                f"History Conversation:\n{history_text}\n\n"
                f"Information:\n{sop_context}\n\n"
                f"User's latest question:\n{question}"
            )
            normalized_steps.append(
                {
                    "catalog": step_catalog,
                    "name": step_name,
                    "reasoning": step_reasoning,
                    "context": step_context,
                }
            )
            logger.info("Executing troubleshooting step %s on %s: %s", idx, step_catalog, step_name)
            step_result = _invoke_sql_graph_sync(sql_graphs[step_catalog], step_reasoning, step_context)
            troubleshooting_results.append(
                {
                    "catalog": step_catalog,
                    "name": step_name,
                    "reasoning": step_reasoning,
                    "context": step_context,
                    "result": step_result,
                }
            )

        return {
            "troubleshooting_plan": normalized_steps,
            "troubleshooting_results": troubleshooting_results,
        }

    return _execute


def troubleshoot_summary_node(llm: BaseChatModel) -> Callable:
    """Summarize troubleshooting findings into the final answer."""

    def _summarize(state: AgentState) -> dict[str, Any]:
        question = state.get("parsed_question") or state["messages"][-1].content
        sop_matches = state.get("sop_matches", [])
        troubleshooting_results = state.get("troubleshooting_results", [])

        sop_names = ", ".join(doc.get("name", "") for doc in sop_matches) or "(none)"
        results_text = "\n\n".join(
            (
                f"Catalog: {item.get('catalog')}\n"
                f"Step: {item.get('name')}\n"
                f"Reasoning: {item.get('reasoning')}\n"
                f"Result:\n{item.get('result')}"
            )
            for item in troubleshooting_results
        ) or "No troubleshooting steps were executed."

        prompt = (
            "You are a troubleshooting assistant. Summarize the investigation clearly. "
            "State which SOPs were used, what checks were run, the findings, and the likely cause or next steps. "
            "If evidence is insufficient, say so explicitly."
        )
        response = call_llm_chat_model_with_retry(
            llm,
            [
                SystemMessage(prompt),
                HumanMessage(
                    f"User question:\n{question}\n\nMatched SOPs:\n{sop_names}\n\nInvestigation results:\n{results_text}"
                ),
            ],
            streaming_tokens=False,
        )
        summary = get_text_from_content(response.content) if response is not None else "Troubleshooting failed."
        return {
            "messages": [AIMessage(summary)],
            "final_answer": summary,
            "agent_next_node": END,
        }

    return _summarize


def get_mcp_servers():
    """Get MCP servers from config with fallback for tests."""
    try:
        return config.get().mcp_servers
    except ValueError:
        return []


def ask_human(state: AgentState) -> dict[str, Any]:
    """Node function to ask human for additional information or clarification.

    Args:
        state (AgentState): The current graph state containing messages and context.

    Returns:
        dict: Updated state with human feedback as a tool message and user input.
    """
    tool_call = state["messages"][-1].tool_calls[0]
    tool_call_id = tool_call["id"]
    args = tool_call["args"]
    user_feedback = interrupt({"text": args["question"], "buttons": args.get("options", None)})
    tool_message = [{"tool_call_id": tool_call_id, "type": "tool", "content": user_feedback}]
    return {
        "messages": tool_message,
        "history_messages": [AIMessage(args["question"]), HumanMessage(user_feedback)],
        "user_input": user_feedback,
    }


class CallSQLGraphInput(BaseModel):
    reasoning: str = Field(
        description="Explanation of why this data query tool is needed",
    )
    context: str = Field(
        description="""The full context pass to the data query tool, make sure do not miss any potential information that related to user's question.
        Following the format: History Conversation: (user and assistant history dialog)
        Information: (the knowledge you retrival that is relevant, like metrics and dimensions)
        User's latest question:""",
    )


class TroubleshootPlanStep(BaseModel):
    catalog: str = Field(description="Catalog key to query, e.g. mysql or elasticsearch")
    name: str = Field(description="Short step name")
    reasoning: str = Field(description="Why this diagnostic step is needed")
    context: str = Field(
        description=(
            "Complete context for the text2sql tool, including SOP guidance and the user's latest question. "
            "Use the format: History Conversation / Information / User's latest question"
        )
    )


TEXT2SQL_TOOL_DESCRIPTION = """Data query tool that generates and executes queries against the configured data source
(SQL database, Elasticsearch, or MongoDB) based on user's question and context, then builds visualization DSL for UI.

Supports:
- SQL databases: generates and executes SQL queries
- Elasticsearch: generates and executes ES query DSL
- MongoDB: generates and executes MongoDB aggregation pipelines

Returns:
    str: A formatted response containing the query, data results, and visualization status.

Important notes:
- If user wants to change the visualization chart type or style, add the requirement in the question
- Make sure to provide question in English
"""


def _format_sql_response(sql_graph_response: dict) -> str:
    """Format SQL graph response into a standardized string format.

    Args:
        sql_graph_response: The response dictionary from the SQL graph

    Returns:
        str: Formatted response string
    """
    sql = sql_graph_response.get("sql", "")
    data = sql_graph_response.get("data", "")
    visualization_dsl = sql_graph_response.get("visualization_dsl", {})

    response_parts = []
    if sql:
        response_parts.append(f"SQL Query:\n```sql\n{sql}\n```")
    if data:
        response_parts.append(f"\nQuery Results (CSV format):\n```csv\n{data}\n```")

    # Include visualization status
    if visualization_dsl and "error" not in visualization_dsl:
        chart_type = visualization_dsl.get("chart_type", "unknown")
        response_parts.append(
            f"\nVisualization Created: {chart_type} chart has been automatically generated and will be displayed in the UI."
        )
    elif visualization_dsl and "error" in visualization_dsl:
        response_parts.append(f"\nVisualization Error: {visualization_dsl['error']}")

    return "\n\n".join(response_parts) if response_parts else "No results returned."


def get_sql_tools(sql_graph: CompiledStateGraph, sync_mode: bool = False) -> Callable:
    """Create SQL generation tool from compiled SQL graph.

    Args:
        sql_graph (CompiledStateGraph): The compiled SQL generation subgraph.
        sync_mode (bool): Whether to create synchronous or asynchronous tools

    Returns:
        function: Tool function for SQL generation.
    """

    def call_sql_graph_sync(reasoning: str, context: str) -> str:
        """Sync node function for Text2SQL tool"""
        return _invoke_sql_graph_sync(sql_graph, reasoning, context)

    async def call_sql_graph_async(reasoning: str, context: str) -> str:
        """Async node function for Text2SQL tool"""
        log(f"Call SQL graph (async) with reasoning: {reasoning}, context: {context}")
        try:
            sql_graph_response = await sql_graph.ainvoke({"messages": context})
            update_current_trace(metadata=extract_query_observability(sql_graph_response))
            return _format_sql_response(sql_graph_response)
        except GraphInterrupt as e:
            log(f"Sql graph interrupted:\n{repr(e)}")
            raise e
        except Exception as e:
            log(f"Run sql graph error:\n{repr(e)}")
            traceback.print_exc()
        return "Error occurred when calling Text2SQL tool."

    if sync_mode:
        return StructuredTool.from_function(
            func=call_sql_graph_sync,
            name="text2sql",
            description=TEXT2SQL_TOOL_DESCRIPTION,
            args_schema=CallSQLGraphInput,
            return_direct=False,
        )
    else:
        return StructuredTool.from_function(
            coroutine=call_sql_graph_async,
            name="text2sql",
            description=TEXT2SQL_TOOL_DESCRIPTION,
            args_schema=CallSQLGraphInput,
            return_direct=False,
        )


def agent_llm_call(llm: BaseChatModel, tools: list, context_manager: ContextManager = None) -> Callable:
    """Create llm call function to generate reasoning and determine next node based on tool calls in LLM response.

    Args:
        llm (BaseChatModel): The LLM for agent decision-making.
        tools: List of tools.
        context_manager: Optional context manager for handling long conversations.

    Returns:
        function: function that processes state and determines next node.
    """

    # OpenAI models support strict tool calling
    if isinstance(llm, BaseChatOpenAI):
        llm_with_tools = llm.bind_tools(tools, strict=True)
    else:
        llm_with_tools = llm.bind_tools(tools)

    def _call_model(state: AgentState):
        # First, check and recover any incomplete tool calls
        recovery_ops = recover_incomplete_tool_calls(state)
        if recovery_ops:
            return {"messages": recovery_ops, "agent_next_node": "llm_node"}

        messages = state["messages"]
        final_messages = []
        if isinstance(messages[-1], HumanMessage):
            final_messages.append(messages[-1])

        # Apply context management if available (before processing)
        if context_manager:
            original_count = len(messages)
            context_manager.manage_context_messages(messages)
            if len(messages) != original_count:
                logger.info(f"Context management: modified messages from {original_count} to {len(messages)}")

        system_prompt = get_agent_prompt_template().replace(
            "[time_field_placeholder]", datetime.datetime.now().strftime(datetime_format)
        )

        response = call_llm_chat_model_with_retry(
            llm_with_tools,
            ([SystemMessage(system_prompt)] + messages),
            streaming_tokens=True,
            bound_tools=tools,
            parallel_tool_call=True,
        )
        if isinstance(response, AIMessage):
            response = _coerce_text2sql_tool_call(response, tools)
            tool_calls = response.tool_calls
            print("Tool Call:", ", ".join(tool["name"] for tool in tool_calls))
            if tool_calls:
                # Group tool calls by type for parallel routing
                ask_human_calls = [call for call in tool_calls if call["name"] == "AskHuman"]
                normal_tool_calls = [call for call in tool_calls if call["name"] != "AskHuman"]

                # Create Send objects for parallel routing
                sends = []
                if ask_human_calls:
                    # Create message with only AskHuman calls
                    ask_human_msg = AIMessage(content=response.content, tool_calls=ask_human_calls)
                    sends.append(Send("ask_human", {"messages": [ask_human_msg]}))

                if normal_tool_calls:
                    # Create message with only normal tool calls
                    tool_msg = AIMessage(content=response.content, tool_calls=normal_tool_calls)
                    sends.append(Send("use_tool", {"messages": [tool_msg]}))

                return {"messages": [response], "history_messages": final_messages, "sends": sends}
            else:
                final_messages.append(AIMessage(response.content))
                return {
                    "messages": [response],
                    "final_answer": response.content,
                    "history_messages": final_messages,
                    "agent_next_node": END,
                }
        elif response is None:
            return {
                "messages": [AIMessage("Sorry, the LLM service is currently unavailable.")],
                "history_messages": final_messages,
                "agent_next_node": END,
            }
        else:
            return {"messages": [response], "history_messages": final_messages, "agent_next_node": END}

    return _call_model


def _build_graph_core(
    catalog: CatalogStore,
    sync_mode: bool,
    checkpointer: Checkpointer,
    memory_store: BaseStore,
    memory_tools: list[Callable] | None,
    mcp_tools: list,
    enable_context_management: bool = True,
    llm_provider: str | None = None,
) -> CompiledStateGraph:
    """Core graph building logic shared by both sync and async versions.

    Args:
        catalog: Catalog store containing schema information
        sync_mode: Whether to use synchronous mode for tools and operations
        checkpointer: The Checkpointer for state persistence
        memory_store: The BaseStore to use for long-term memory
        memory_tools: List of memory tools (manage_memory_tool, search_memory_tool)
        mcp_tools: Pre-initialized MCP tools
        enable_context_management: Whether to enable context management

    Returns:
        CompiledStateGraph: Compiled agent graph ready for execution
    """
    sql_graph = build_sql_graph(catalog, checkpointer, memory_store, llm_provider=llm_provider)
    troubleshooting_sql_graphs, default_catalog_key = _build_troubleshooting_sql_graphs(
        catalog,
        checkpointer,
        memory_store,
        llm_provider,
    )
    call_sql_graph_tool = get_sql_tools(sql_graph=sql_graph, sync_mode=sync_mode)

    # Use provided memory tools or create them
    if not memory_tools:
        memory_tools = get_memory_tools(get_llm(llm_provider), sync_mode=sync_mode, store=memory_store)

    log(str(mcp_tools))
    normal_tools = [
        # search_knowledge,
        # show_schema,
        call_sql_graph_tool,
        # run_python_code,
        save_report,
    ]
    if memory_tools:
        normal_tools.extend(memory_tools)
    if check_forecast_service_health():
        normal_tools.append(timeseries_forecast)
    else:
        logger.warning("Time series forecasting service is not healthy. Skipping timeseries_forecast tool.")
    normal_tools.extend(mcp_tools)

    # Initialize context manager if enabled
    context_manager = None
    if enable_context_management:
        context_manager = ContextManager(llm=get_llm(llm_provider), config=get_context_config())

    tool_node = ToolNode(normal_tools)
    router_llm = get_llm(llm_provider)

    # Define the agent graph
    graph = StateGraph(AgentState, input_schema=InputState, output_schema=OutputState)

    # Add nodes to the graph
    graph.add_node("intent_router", intent_router_node(router_llm))
    graph.add_node("llm_node", agent_llm_call(router_llm, normal_tools + [AskHuman], context_manager))
    graph.add_node("ask_human", ask_human)
    graph.add_node("use_tool", tool_node)
    graph.add_node("sop_rag", sop_rag_node())
    graph.add_node(
        "troubleshoot_executor",
        troubleshoot_executor_node(router_llm, troubleshooting_sql_graphs, default_catalog_key),
    )
    graph.add_node("troubleshoot_summary", troubleshoot_summary_node(router_llm))

    # Add edges between nodes
    graph.add_edge(START, "intent_router")
    graph.add_edge("sop_rag", "troubleshoot_executor")
    graph.add_edge("troubleshoot_executor", "troubleshoot_summary")
    graph.add_edge("ask_human", "llm_node")
    graph.add_edge("use_tool", "llm_node")

    graph.add_conditional_edges(
        "intent_router",
        route_intent,
        {
            "llm_node": "llm_node",
            "sop_rag": "sop_rag",
        },
    )

    # Add conditional routing from llm node
    def route_tools(state: AgentState):
        # Only use sends if the last message came from the llm node (has tool_calls)
        last_message = state["messages"][-1] if state["messages"] else None
        if (
            last_message
            and isinstance(last_message, AIMessage)
            and last_message.tool_calls
            and "sends" in state
            and state["sends"]
        ):
            return state["sends"]  # Return Send objects for parallel execution
        elif "agent_next_node" in state:
            return state["agent_next_node"]  # Return single node name
        else:
            return END

    graph.add_conditional_edges(
        "llm_node",
        route_tools,
        # mapping of paths to node names (for single routing)
        {
            "llm_node": "llm_node",
            "ask_human": "ask_human",
            "use_tool": "use_tool",
            END: END,
        },
    )

    graph = graph.compile(name="agent_graph", checkpointer=checkpointer, store=memory_store)
    return graph


def build_agent_graph_sync(
    catalog: CatalogStore,
    checkpointer: Checkpointer = None,
    memory_store: BaseStore = None,
    enable_context_management: bool = True,
    llm_provider: str | None = None,
) -> CompiledStateGraph:
    """Build the main agent graph with all nodes and edges (sync version).

    Args:
        catalog: Catalog store containing schema information.
        checkpointer: The Checkpointer for state persistence (short memory). If None, no short memory.
        memory_store: The BaseStore to use for long-term memory. If None, will auto assign according to sync_mode.
        enable_context_management: Whether to enable context management for long conversations.

    Returns:
        CompiledStateGraph: Compiled agent graph ready for execution.
    """
    # Get MCP tools for sync context
    mcp_tools = create_mcp_tools_sync(get_mcp_servers())

    return _build_graph_core(
        catalog=catalog,
        sync_mode=True,
        checkpointer=checkpointer,
        memory_store=memory_store,
        memory_tools=None,  # Always None for sync version - creates its own
        mcp_tools=mcp_tools,
        enable_context_management=enable_context_management,
        llm_provider=llm_provider,
    )


async def build_agent_graph_async(
    catalog: CatalogStore,
    checkpointer: Checkpointer = None,
    memory_store: BaseStore = None,
    memory_tools: list[Callable] = None,
    enable_context_management: bool = True,
    llm_provider: str | None = None,
) -> CompiledStateGraph:
    """Build the main agent graph with all nodes and edges (async version).

    This function is identical to build_agent_graph_sync but properly handles
    async MCP tool initialization when called from async contexts.

    Args:
        catalog: Catalog store containing schema information.
        checkpointer: The Checkpointer for state persistence (short memory). If None, no short memory.
        memory_store: The BaseStore to use for long-term memory. If None, will auto assign according to sync_mode.
        memory_tools: List of memory tools (manage_memory_tool, search_memory_tool). If None, creates async tools.
        enable_context_management: Whether to enable context management for long conversations.

    Returns:
        CompiledStateGraph: Compiled agent graph ready for execution.
    """
    # Get MCP tools for async context
    mcp_tools = await get_mcp_tools_async(get_mcp_servers())

    return _build_graph_core(
        catalog=catalog,
        sync_mode=False,
        checkpointer=checkpointer,
        memory_store=memory_store,
        memory_tools=memory_tools,
        mcp_tools=mcp_tools,
        enable_context_management=enable_context_management,
        llm_provider=llm_provider,
    )
