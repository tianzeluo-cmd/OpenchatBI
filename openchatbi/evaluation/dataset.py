"""Dataset loading helpers for evaluation cases."""

from __future__ import annotations

from pathlib import Path

import yaml

from openchatbi.evaluation.models import EvalCase


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a YAML file."""
    dataset_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(dataset_path.read_text(encoding="utf-8")) or {}
    raw_cases = payload.get("cases", [])
    return [EvalCase.model_validate(item) for item in raw_cases]
