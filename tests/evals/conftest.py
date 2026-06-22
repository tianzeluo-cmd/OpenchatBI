"""Shared LangSmith evaluation configuration."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _load_langsmith_env_file() -> None:
    """Load evals/langsmith/.env.langsmith into process env if present."""
    root_dir = Path(__file__).resolve().parents[2]
    env_file = Path(os.environ.get("LANGSMITH_ENV_FILE", root_dir / "evals/langsmith/.env.langsmith"))
    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


_load_langsmith_env_file()

if not os.environ.get("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TEST_TRACKING", "false")


@pytest.fixture(scope="session")
def langsmith_experiment_metadata() -> dict[str, str]:
    """Attach useful release metadata to LangSmith experiments."""
    return {
        "model": os.environ.get("OPENCHATBI_EVAL_MODEL", "unknown"),
        "prompt_version": os.environ.get("OPENCHATBI_PROMPT_VERSION", "unknown"),
        "environment": os.environ.get("OPENCHATBI_EVAL_ENV", "local"),
        "runner": os.environ.get("OPENCHATBI_EVAL_RUNNER", "mock"),
    }
