"""Tests for layered evaluation scoring."""

from pathlib import Path

from openchatbi.evaluation.dataset import load_eval_cases
from openchatbi.evaluation.mock_runner import run_mock_case
from openchatbi.evaluation.scoring import evaluate_case


def test_smoke_case_scores_all_expected_layers() -> None:
    case = load_eval_cases(Path("evals/langsmith/cases/smoke_cases.yaml"))[0]

    scorecard = evaluate_case(case, run_mock_case(case))

    assert scorecard.passed is True
    assert scorecard.route_layer.passed is True
    assert scorecard.text2sql_layer.passed is True
    assert scorecard.answer_layer.passed is True


def test_schema_mismatch_fails_text2sql_layer() -> None:
    case = load_eval_cases(Path("evals/langsmith/cases/smoke_cases.yaml"))[0]
    result = run_mock_case(case)
    result.schema_selection = ["default.other_index"]

    scorecard = evaluate_case(case, result)

    assert scorecard.passed is False
    assert scorecard.route_layer.passed is True
    assert scorecard.text2sql_layer.passed is False
