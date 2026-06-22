"""End-to-end integration test that runs the real OpenChatBI app against Elasticsearch.

This test does not mock the LLM. It uses the project's default config and
default graph entrypoint so the full application flow is exercised:
START -> llm_node -> tool call(s) -> query subgraph -> llm_node -> END

Requires:
  - Local Elasticsearch at http://localhost:9200
  - Index ``article_test`` with at least one doc containing author ``Jerry``
  - A working LLM configuration in ``openchatbi/config.yaml``
"""

from __future__ import annotations

import json
import warnings

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _es_available() -> bool:
    try:
        from elasticsearch import Elasticsearch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Elasticsearch("http://localhost:9200").ping()
    except Exception:
        return False


ES_AVAILABLE = _es_available()


def _pp(label: str, obj):
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print("=" * 60)
    if isinstance(obj, (dict, list)):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        print(obj)
    print()


@pytest.mark.skipif(not ES_AVAILABLE, reason="Local Elasticsearch not reachable")
def test_openchatbi_app_with_real_llm_and_es():
    """Run the default app graph with the real configured LLM."""
    from openchatbi import config, get_default_graph
    from openchatbi.catalog.helper import load_catalog_from_data_warehouse
    from openchatbi.prompts.system_prompt import reset_cache

    cfg = config.get()
    catalog_store = cfg.catalog_store
    source_type = catalog_store.get_data_warehouse_config().get("source_type", "sql")
    assert source_type == "elasticsearch", f"Expected elasticsearch catalog, got {source_type!r}"

    if not catalog_store.check_exists():
        load_result = load_catalog_from_data_warehouse(catalog_store)
        assert load_result is True, "Failed to autoload Elasticsearch catalog metadata"

    metadata = catalog_store.get_metadata()
    assert "default.article_test" in metadata, f"Missing ES metadata for article_test: {metadata}"

    reset_cache()
    graph = get_default_graph()
    assert graph is not None, "Default graph was not created"

    user_message = "检索作者为Jerry的文章记录"
    _pp(
        "APP CONFIG",
        {
            "source_type": source_type,
            "catalog_store": type(catalog_store).__name__,
            "metadata_keys": list(metadata.keys()),
        },
    )
    _pp("APP INVOKE", {"user_message": user_message})

    result = graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"thread_id": "test-es-real-llm"}},
    )

    messages = result.get("messages", [])
    _pp(
        "APP OUTPUT MESSAGES",
        [
            {
                "type": type(message).__name__,
                "content": getattr(message, "content", "")[:500],
                "tool_calls": getattr(message, "tool_calls", None),
            }
            for message in messages
        ],
    )

    tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
    final_ai_messages = [message for message in messages if isinstance(message, AIMessage) and not message.tool_calls]

    assert tool_messages, "Expected the app to invoke at least one tool"
    assert final_ai_messages, "Expected a final AI response from the app"
    assert final_ai_messages[-1].content, "Final AI response should not be empty"
