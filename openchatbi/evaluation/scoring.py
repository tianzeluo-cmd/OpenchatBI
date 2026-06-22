"""Layered scoring for OpenChatBI evaluation cases."""

from __future__ import annotations

from openchatbi.evaluation.models import EvalCase, EvalResult, EvalScorecard, LayerCheck, LayerScore


def _normalize_items(items: list[str]) -> list[str]:
    return sorted(item.strip().lower() for item in items if item and item.strip())


def _normalize_text(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(value.strip().lower().split())


def _build_layer(layer: str, checks: list[LayerCheck]) -> LayerScore:
    effective_checks = [check for check in checks if check.passed is not None]
    return LayerScore(
        layer=layer,
        passed=all(check.passed for check in effective_checks) if effective_checks else True,
        checks=checks,
    )


def evaluate_case(case: EvalCase, result: EvalResult) -> EvalScorecard:
    """Evaluate one case across route, text2sql, and final-answer layers."""
    route_checks = [
        LayerCheck(
            key="route",
            passed=result.route == case.expected.route.route,
            expected=case.expected.route.route,
            actual=result.route,
        )
    ]
    route_layer = _build_layer("route", route_checks)

    text2sql_expectation = case.expected.text2sql
    text2sql_checks: list[LayerCheck] = []
    should_invoke = text2sql_expectation.should_invoke if text2sql_expectation else False
    invoked_text2sql = "text2sql" in result.invoked_tools
    text2sql_checks.append(
        LayerCheck(
            key="text2sql_invoked",
            passed=invoked_text2sql == should_invoke,
            expected=should_invoke,
            actual=invoked_text2sql,
        )
    )

    if text2sql_expectation and should_invoke:
        text2sql_checks.append(
            LayerCheck(
                key="catalog_store_type",
                passed=(
                    result.catalog_store_type == text2sql_expectation.catalog_store_type
                    if text2sql_expectation.catalog_store_type is not None
                    else None
                ),
                expected=text2sql_expectation.catalog_store_type,
                actual=result.catalog_store_type,
            )
        )
        text2sql_checks.append(
            LayerCheck(
                key="schema_selection",
                passed=(
                    _normalize_items(result.schema_selection) == _normalize_items(text2sql_expectation.schema_selection)
                    if text2sql_expectation.schema_selection
                    else None
                ),
                expected=text2sql_expectation.schema_selection,
                actual=result.schema_selection,
            )
        )

        expected_query = text2sql_expectation.generated_query
        text2sql_checks.append(
            LayerCheck(
                key="generated_query_kind",
                passed=(
                    result.generated_query_kind == expected_query.query_kind
                    if expected_query and expected_query.query_kind is not None
                    else None
                ),
                expected=expected_query.query_kind if expected_query else None,
                actual=result.generated_query_kind,
            )
        )
        text2sql_checks.append(
            LayerCheck(
                key="generated_query",
                passed=(
                    _normalize_text(result.generated_query) == _normalize_text(expected_query.query)
                    if expected_query and expected_query.query is not None
                    else None
                ),
                expected=expected_query.query if expected_query else None,
                actual=result.generated_query,
            )
        )
    text2sql_layer = _build_layer("text2sql", text2sql_checks)

    answer_expectation = case.expected.answer
    answer_checks = [
        LayerCheck(
            key="final_answer",
            passed=(
                _normalize_text(result.final_answer) == _normalize_text(answer_expectation.final_answer)
                if answer_expectation and answer_expectation.final_answer is not None
                else None
            ),
            expected=answer_expectation.final_answer if answer_expectation else None,
            actual=result.final_answer,
        )
    ]
    answer_layer = _build_layer("answer", answer_checks)

    return EvalScorecard(
        case_id=case.id,
        passed=route_layer.passed and text2sql_layer.passed and answer_layer.passed,
        route_layer=route_layer,
        text2sql_layer=text2sql_layer,
        answer_layer=answer_layer,
    )
