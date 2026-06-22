"""Structured models for layered OpenChatBI evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RouteType = Literal["data_retrieval", "troubleshooting"]
CatalogStoreType = Literal["mysql", "elasticsearch", "mongodb"]


class EvalRouteExpectation(BaseModel):
    """Expected top-level route."""

    route: RouteType


class EvalQueryExpectation(BaseModel):
    """Expected generated query text."""

    query: str | None = None
    query_kind: Literal["sql", "dsl", "pipeline"] | None = None


class EvalText2SQLExpectation(BaseModel):
    """Expected behavior when the text2sql tool is invoked."""

    should_invoke: bool = True
    catalog_store_type: CatalogStoreType | None = None
    schema_selection: list[str] = Field(default_factory=list)
    generated_query: EvalQueryExpectation | None = None


class EvalAnswerExpectation(BaseModel):
    """Expected final answer."""

    final_answer: str | None = None


class EvalCaseExpectations(BaseModel):
    """Expected outputs for the full three-layer evaluation."""

    route: EvalRouteExpectation
    text2sql: EvalText2SQLExpectation | None = None
    answer: EvalAnswerExpectation | None = None


class EvalCase(BaseModel):
    """One evaluation example."""

    id: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    user_message: str
    expected: EvalCaseExpectations
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Observed outputs from one application run."""

    route: RouteType
    invoked_tools: list[str] = Field(default_factory=list)
    catalog_store_type: CatalogStoreType | None = None
    schema_selection: list[str] = Field(default_factory=list)
    generated_query: str | None = None
    generated_query_kind: Literal["sql", "dsl", "pipeline"] | None = None
    query_execution_succeeded: bool | None = None
    final_answer: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class LayerCheck(BaseModel):
    """Single scored check."""

    key: str
    passed: bool | None
    expected: Any = None
    actual: Any = None
    reason: str = ""


class LayerScore(BaseModel):
    """A group of checks for one evaluation layer."""

    layer: str
    passed: bool
    checks: list[LayerCheck] = Field(default_factory=list)


class EvalScorecard(BaseModel):
    """Full scorecard for one case."""

    case_id: str
    passed: bool
    route_layer: LayerScore
    text2sql_layer: LayerScore
    answer_layer: LayerScore
