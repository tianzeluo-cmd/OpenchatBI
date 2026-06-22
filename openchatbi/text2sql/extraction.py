"""Information extraction module for text2sql processing."""

import re
import traceback
from collections.abc import Callable
from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from openchatbi.graph_state import SQLGraphState, build_source_state_update, get_source_state
from openchatbi.llm.llm import call_llm_chat_model_with_retry
from openchatbi.prompts.system_prompt import get_basic_knowledge, get_extraction_prompt_template
from openchatbi.utils import extract_json_from_answer, get_text_from_content, log


def generate_extraction_prompt() -> str:
    """Generate extraction prompt.

    Returns:
        str: Generated prompt with placeholders replaced.
    """
    prompt = get_extraction_prompt_template()

    date_str = date.today().strftime("%Y-%m-%d")
    prompt = prompt.replace("[time_field_placeholder]", date_str)
    prompt = prompt.replace("[basic_knowledge_glossary]", get_basic_knowledge())
    return prompt


def parse_extracted_info_json(llm_answer_content: Any) -> dict[str, Any]:
    """Extract and parse JSON from LLM response.

    Args:
        llm_answer_content: LLM response containing JSON.

    Returns:
        dict: Parsed JSON or empty dict if parsing fails.
    """
    try:
        text = get_text_from_content(llm_answer_content)
        result = extract_json_from_answer(text)
    except Exception:
        log(traceback.format_exc())
        result = {}
    return result


_EXPLICIT_TIME_PATTERNS = [
    r"\b\d{4}-\d{1,2}-\d{1,2}\b",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    r"\b(today|yesterday|tomorrow|daily|weekly|monthly|yearly|trend)\b",
    r"\b(last|past|previous|recent|from|to|between|since)\b",
    r"(今天|昨天|前天|明天|最近|过去|近|上周|本周|下周|上月|本月|下月|今年|去年|趋势|按天|按周|按月|从.+到.+)",
]

_DEFAULT_TIME_PHRASES = [
    "last 7 days",
    "past 7 days",
    "for the last 7 days",
    "最近7天",
    "过去7天",
    "近7天",
]


def _has_explicit_time_requirement(user_input: str) -> bool:
    text = user_input.strip()
    if not text:
        return False
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in _EXPLICIT_TIME_PATTERNS)


def _remove_unrequested_time_defaults(parsed_result: dict[str, Any], user_input: str) -> dict[str, Any]:
    if _has_explicit_time_requirement(user_input):
        return parsed_result

    sanitized = dict(parsed_result)
    sanitized.pop("start_time", None)
    sanitized.pop("end_time", None)
    if "timezone" in sanitized and not re.search(r"\b(utc|gmt|cet|est|pst|cst)\b", user_input, flags=re.IGNORECASE):
        sanitized.pop("timezone", None)

    rewrite_question = sanitized.get("rewrite_question")
    if isinstance(rewrite_question, str):
        lowered = rewrite_question.lower()
        if any(phrase in lowered for phrase in _DEFAULT_TIME_PHRASES):
            sanitized["rewrite_question"] = user_input

    return sanitized


def information_extraction(llm: BaseChatModel, source_type: str = "sql") -> Callable:
    """Create function to extract information from questions.

    Args:
        llm (BaseChatModel): Language model for information extraction.

    Returns:
        function: Node function that extracts information from questions.
    """

    def _extract(state: SQLGraphState):
        """Extract information from question in state.

        Args:
            state (SQLGraphState): Current SQL graph state with question.

        Returns:
            dict: Updated state with extracted information.
        """
        source_state = get_source_state(state, source_type)
        messages = source_state["messages"]
        last_message = messages[-1]
        user_input = last_message.content
        log(f"information_extraction: {user_input}")
        system_prompt = generate_extraction_prompt()
        prompt = "Please extract the information according to the context."
        response = call_llm_chat_model_with_retry(
            llm, ([SystemMessage(system_prompt)] + messages + [HumanMessage(prompt)]), ["search_knowledge", "AskHuman"]
        )
        if response:
            log(response)
            if response.tool_calls:
                return build_source_state_update(state, {"messages": [response]}, source_type)
            else:
                llm_answer_content = response.content
                parsed_result = parse_extracted_info_json(llm_answer_content)
                parsed_result = _remove_unrequested_time_defaults(parsed_result, str(user_input))
                return build_source_state_update(state, {
                    "messages": [response],
                    "rewrite_question": parsed_result.get("rewrite_question"),
                    "info_entities": parsed_result,
                }, source_type)
        else:
            return build_source_state_update(
                state,
                {"messages": [AIMessage(role="system", content="{}")]},
                source_type,
            )

    return _extract


def information_extraction_conditional_edges(state: SQLGraphState):
    """Determine next node after information extraction.

    Args:
        state (SQLGraphState): Current SQL graph state.

    Returns:
        str: Next node ('ask_human', 'search_knowledge', 'next', or 'end').
    """
    source_state = get_source_state(state)
    messages = source_state["messages"]
    last_message = messages[-1]
    tool_calls = None
    if isinstance(last_message, AIMessage):
        tool_calls = last_message.tool_calls
        log(f"tool_calls: {tool_calls}")
    if tool_calls:
        if tool_calls[0]["name"] == "AskHuman":
            return "ask_human"
        elif tool_calls[0]["name"] == "search_knowledge":
            return "search_knowledge"
        else:
            print(f"Unknown tool call: {tool_calls[0]['name']}")
            return "end"
    else:
        if "rewrite_question" in source_state:
            return "next"
        else:
            return "end"
