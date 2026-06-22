"""LangSmith-ready smoke evaluation suite for OpenChatBI."""

from __future__ import annotations

from pathlib import Path

import pytest

from openchatbi.evaluation.dataset import load_eval_cases
from openchatbi.evaluation.mock_runner import run_mock_case
from openchatbi.evaluation.scoring import evaluate_case

try:
    from langsmith import testing as t
except ImportError:  # pragma: no cover
    class _NoopTesting:
        @staticmethod
        def log_inputs(_payload):
            return None

        @staticmethod
        def log_reference_outputs(_payload):
            return None

        @staticmethod
        def log_outputs(_payload):
            return None

        @staticmethod
        def log_feedback(*, key, score):
            return None

    t = _NoopTesting()


CASES = load_eval_cases(Path("evals/langsmith/cases/smoke_cases.yaml"))


@pytest.mark.langsmith
@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_openchatbi_smoke_case(case) -> None:
    result = run_mock_case(case)
    scorecard = evaluate_case(case, result)

    t.log_inputs(
        {
            "case_id": case.id,
            "user_message": case.user_message,
            "tags": case.tags,
        }
    )
    t.log_reference_outputs(
        {
            "route": case.expected.route.route,
            "should_invoke_text2sql": case.expected.text2sql.should_invoke if case.expected.text2sql else False,
            "catalog_store_type": case.expected.text2sql.catalog_store_type if case.expected.text2sql else None,
            "schema_selection": case.expected.text2sql.schema_selection if case.expected.text2sql else [],
            "generated_query": (
                case.expected.text2sql.generated_query.query
                if case.expected.text2sql and case.expected.text2sql.generated_query
                else None
            ),
            "final_answer": case.expected.answer.final_answer if case.expected.answer else None,
        }
    )
    t.log_outputs(
        {
            "route": result.route,
            "invoked_tools": result.invoked_tools,
            "catalog_store_type": result.catalog_store_type,
            "schema_selection": result.schema_selection,
            "generated_query": result.generated_query,
            "generated_query_kind": result.generated_query_kind,
            "query_execution_succeeded": result.query_execution_succeeded,
            "final_answer": result.final_answer,
            "scorecard_passed": scorecard.passed,
        }
    )

    for check in scorecard.route_layer.checks:
        t.log_feedback(key=f"route.{check.key}", score=float(check.passed))
    for check in scorecard.text2sql_layer.checks:
        if check.passed is not None:
            t.log_feedback(key=f"text2sql.{check.key}", score=float(check.passed))
    for check in scorecard.answer_layer.checks:
        if check.passed is not None:
            t.log_feedback(key=f"answer.{check.key}", score=float(check.passed))

    assert scorecard.route_layer.passed
    assert scorecard.text2sql_layer.passed
    assert scorecard.answer_layer.passed
