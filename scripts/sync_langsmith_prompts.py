"""Sync all OpenChatBI prompt files to LangSmith."""

from __future__ import annotations

import os

os.environ.setdefault("SPHINX_BUILD", "1")

from openchatbi.prompts.manager import list_prompt_registry, push_all_prompts_to_langsmith


def main() -> int:
    results = push_all_prompts_to_langsmith()
    print("Synced prompts to LangSmith:")
    for prompt_key in sorted(list_prompt_registry()):
        print(f"- {prompt_key}: {results[prompt_key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
