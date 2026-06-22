"""Tests for prompt registry and prompt loading helpers."""

from openchatbi.prompts.manager import (
    get_langsmith_prompt_identifier,
    get_langsmith_prompt_name,
    get_langsmith_prompt_repo,
    get_local_prompt_text,
)


def test_prompt_registry_can_load_local_agent_prompt() -> None:
    prompt = get_local_prompt_text("agent_prompt")
    assert "You are a helpful BI assistant" in prompt


def test_langsmith_prompt_name_generation(monkeypatch) -> None:
    monkeypatch.setenv("OPENCHATBI_LANGSMITH_PROMPT_PREFIX", "demo")
    monkeypatch.setenv("OPENCHATBI_LANGSMITH_PROMPT_OWNER", "alice")
    monkeypatch.setenv("OPENCHATBI_LANGSMITH_PROMPT_TAG", "production")

    assert get_langsmith_prompt_name("agent_prompt") == "demo-agent-prompt"
    assert get_langsmith_prompt_repo("agent_prompt") == "alice/demo-agent-prompt"
    assert get_langsmith_prompt_identifier("agent_prompt") == "alice/demo-agent-prompt:production"
