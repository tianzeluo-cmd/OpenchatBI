#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${LANGSMITH_ENV_FILE:-$ROOT_DIR/evals/langsmith/.env.langsmith}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
else
  echo "LangSmith env file not found: $ENV_FILE" >&2
  echo "Copy evals/langsmith/.env.langsmith.example to evals/langsmith/.env.langsmith and fill it in." >&2
  exit 1
fi

cd "$ROOT_DIR"
pytest -o addopts='' tests/evals/test_langsmith_smoke_cases.py "$@"
