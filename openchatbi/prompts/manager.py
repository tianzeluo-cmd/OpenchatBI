"""Prompt registry and LangSmith-backed prompt loading for OpenChatBI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langchain_core.prompts import PromptTemplate

_PROMPTS_DIR = Path(__file__).resolve().parent

PROMPT_REGISTRY: dict[str, Path] = {
    "agent_prompt": _PROMPTS_DIR / "agent_prompt.md",
    "extraction_prompt": _PROMPTS_DIR / "extraction_prompt.md",
    "schema_linking_prompt": _PROMPTS_DIR / "schema_linking_prompt.md",
    "es_schema_linking_prompt": _PROMPTS_DIR / "es_schema_linking_prompt.md",
    "text2sql_prompt": _PROMPTS_DIR / "text2sql_prompt.md",
    "text2es_prompt": _PROMPTS_DIR / "text2es_prompt.md",
    "visualization_prompt": _PROMPTS_DIR / "visualization_prompt.md",
    "summary_prompt": _PROMPTS_DIR / "summary_prompt.md",
    "router_prompt": _PROMPTS_DIR / "router_prompt.md",
    "sql_dialect_presto": _PROMPTS_DIR / "sql_dialect" / "presto.md",
}


def _escape_curly_braces(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def _unescape_curly_braces(text: str) -> str:
    return text.replace("{{", "{").replace("}}", "}")


def _get_prompt_source() -> str:
    return os.environ.get("OPENCHATBI_PROMPT_SOURCE", "local").strip().lower()


def _get_langsmith_prompt_prefix() -> str:
    return os.environ.get("OPENCHATBI_LANGSMITH_PROMPT_PREFIX", "openchatbi").strip()


def _get_langsmith_prompt_owner() -> str | None:
    owner = (
        os.environ.get("OPENCHATBI_LANGSMITH_PROMPT_OWNER")
        or os.environ.get("LANGSMITH_PROMPT_OWNER")
        or ""
    ).strip()
    return owner or None


def _get_langsmith_prompt_tag() -> str | None:
    tag = os.environ.get("OPENCHATBI_LANGSMITH_PROMPT_TAG", "").strip()
    return tag or None


def _should_skip_langsmith_cache() -> bool:
    return os.environ.get("OPENCHATBI_LANGSMITH_PROMPT_SKIP_CACHE", "false").strip().lower() == "true"


def get_langsmith_prompt_name(prompt_key: str) -> str:
    """Return the LangSmith prompt name for a registry key."""
    normalized_key = prompt_key.replace("_", "-")
    return f"{_get_langsmith_prompt_prefix()}-{normalized_key}"


def get_langsmith_prompt_repo(prompt_key: str) -> str:
    """Return the full LangSmith repo identifier, including optional owner."""
    name = get_langsmith_prompt_name(prompt_key)
    owner = _get_langsmith_prompt_owner()
    return f"{owner}/{name}" if owner else name


def get_langsmith_prompt_identifier(prompt_key: str) -> str:
    """Return the LangSmith prompt identifier, including optional tag."""
    name = get_langsmith_prompt_repo(prompt_key)
    tag = _get_langsmith_prompt_tag()
    return f"{name}:{tag}" if tag else name


def list_prompt_registry() -> dict[str, Path]:
    """Return a copy of the prompt registry."""
    return dict(PROMPT_REGISTRY)


def get_local_prompt_text(prompt_key: str) -> str:
    """Load prompt text from the local prompt file."""
    try:
        path = PROMPT_REGISTRY[prompt_key]
    except KeyError as exc:
        raise KeyError(f"Unknown prompt key: {prompt_key}. Available: {sorted(PROMPT_REGISTRY)}") from exc
    return path.read_text(encoding="utf-8")


def _pull_prompt_text_from_langsmith(prompt_key: str) -> str:
    try:
        from langsmith import Client
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("langsmith is not installed") from exc

    client = Client()
    if _should_skip_langsmith_cache():
        os.environ["LANGSMITH_PROMPT_CACHE_DISABLED"] = "true"
    prompt = client.pull_prompt(get_langsmith_prompt_identifier(prompt_key), include_model=False)

    if hasattr(prompt, "template"):
        return _unescape_curly_braces(prompt.template)

    if hasattr(prompt, "messages") and prompt.messages:
        first_message = prompt.messages[0]
        prompt_obj = getattr(first_message, "prompt", None)
        if prompt_obj is not None and hasattr(prompt_obj, "template"):
            return _unescape_curly_braces(prompt_obj.template)

    raise RuntimeError(f"Unsupported LangSmith prompt object for key: {prompt_key}")


def get_prompt_text(prompt_key: str) -> str:
    """Load prompt text from LangSmith or local files, depending on configuration."""
    prompt_source = _get_prompt_source()
    if prompt_source != "langsmith":
        return get_local_prompt_text(prompt_key)

    try:
        return _pull_prompt_text_from_langsmith(prompt_key)
    except Exception:
        if os.environ.get("OPENCHATBI_LANGSMITH_PROMPT_FALLBACK", "true").strip().lower() != "false":
            return get_local_prompt_text(prompt_key)
        raise


def push_prompt_to_langsmith(prompt_key: str, *, description: str | None = None, tags: list[str] | None = None) -> str:
    """Push one local prompt into LangSmith and return the commit hash."""
    try:
        from langsmith import Client
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("langsmith is not installed") from exc

    raw_text = get_local_prompt_text(prompt_key)
    prompt_object = PromptTemplate.from_template(_escape_curly_braces(raw_text))
    client = Client()
    prompt_repo = get_langsmith_prompt_repo(prompt_key)
    if "/" not in prompt_repo:
        raise RuntimeError(
            "LangSmith prompt owner is required for push. "
            "Set OPENCHATBI_LANGSMITH_PROMPT_OWNER to your LangSmith handle or workspace owner."
        )
    return client.push_prompt(
        prompt_repo,
        object=prompt_object,
        description=description or f"OpenChatBI prompt synced from {PROMPT_REGISTRY[prompt_key].name}",
        tags=tags or ["openchatbi", "prompt-sync"],
    )


def push_all_prompts_to_langsmith() -> dict[str, str]:
    """Push all registered prompts to LangSmith."""
    results: dict[str, str] = {}
    for prompt_key, path in PROMPT_REGISTRY.items():
        results[prompt_key] = push_prompt_to_langsmith(
            prompt_key,
            description=f"OpenChatBI prompt synced from {path.relative_to(_PROMPTS_DIR.parent)}",
        )
    return results
