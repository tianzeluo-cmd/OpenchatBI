"""Mock evaluation runner used to bootstrap the LangSmith workflow."""

from __future__ import annotations

from openchatbi.evaluation.models import EvalCase, EvalResult


def run_mock_case(case: EvalCase) -> EvalResult:
    """Return a deterministic mocked result for smoke-test evaluation cases."""
    if case.id == "es_article_search_by_author":
        return EvalResult(
            route="data_retrieval",
            invoked_tools=["text2sql"],
            catalog_store_type="elasticsearch",
            schema_selection=["default.article_test"],
            generated_query=None,
            generated_query_kind=None,
            query_execution_succeeded=None,
            final_answer=None,
            raw={"mocked": True},
        )

    raise KeyError(f"Unknown mock case id: {case.id}")
