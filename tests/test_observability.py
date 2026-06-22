"""Tests for LangSmith observability helpers."""

from unittest.mock import MagicMock

from openchatbi.observability import enrich_run_config


def test_enrich_run_config_merges_tags_and_metadata() -> None:
    config = MagicMock()
    config.organization = "Test Org"
    config.dialect = "presto"
    config.data_warehouse_config = {"source_type": "elasticsearch"}
    config.llm_provider = "openai"

    run_config = enrich_run_config(
        {"tags": ["custom"], "metadata": {"request_source": "api"}},
        config=config,
        user_id="u-1",
        thread_id="t-1",
        provider="anthropic",
        tags=["es"],
        metadata={"prompt_version": "router-v1"},
    )

    assert run_config["configurable"] == {"thread_id": "t-1", "user_id": "u-1"}
    assert "openchatbi" in run_config["tags"]
    assert "custom" in run_config["tags"]
    assert "es" in run_config["tags"]
    assert "provider:anthropic" in run_config["tags"]
    assert run_config["metadata"]["application"] == "openchatbi"
    assert run_config["metadata"]["organization"] == "Test Org"
    assert run_config["metadata"]["catalog_source_type"] == "elasticsearch"
    assert run_config["metadata"]["provider"] == "anthropic"
    assert run_config["metadata"]["request_source"] == "api"
    assert run_config["metadata"]["prompt_version"] == "router-v1"
