"""Pydantic schemas used across the pipeline.

These cover:
  * Structured outputs returned by each agent (router / grader / validator ...)
  * The shared LangGraph state model
  * Lightweight document + usage records
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class RetrievedDoc(BaseModel):
    """A chunk pulled out of the vector store, plus optional grading metadata."""

    content: str
    source: str = ""
    score: float = 0.0
    relevant: bool | None = None
    grade_reason: str = ""


# ---------------------------------------------------------------------------
# Structured agent outputs
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """Output of the router agent."""

    route: Literal["retrieve", "direct"] = Field(
        description=(
            "`retrieve` if the question needs to look something up in the knowledge "
            "base, `direct` if the LLM can answer from general knowledge alone."
        )
    )
    reason: str = Field(default="", description="Short rationale for the choice.")


class GradeDecision(BaseModel):
    """Per-document relevance grade from the grader agent."""

    relevant: bool = Field(description="True if the document is useful for answering.")
    reason: str = Field(default="")


class ValidationDecision(BaseModel):
    """Output of the validator agent."""

    grounded: bool = Field(description="Answer is supported by the documents.")
    answers_question: bool = Field(description="Answer actually addresses the question.")
    reason: str = Field(default="")

    @property
    def passed(self) -> bool:
        return self.grounded and self.answers_question


class RewrittenQuery(BaseModel):
    """Output of the query rewriter."""

    question: str = Field(description="Improved query optimised for retrieval.")
    reason: str = Field(default="")


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


def _take_last(_a, b):  # noqa: ANN001 - LangGraph reducer signature
    """Reducer that keeps the latest assigned value (overwrite semantics)."""
    return b


class CallLogEntry(BaseModel):
    """A trimmed call record used inside the state for traceability."""

    agent: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class GraphState(BaseModel):
    """Shared state object that flows through every node in the graph."""

    # Required input
    question: str
    original_question: str = ""

    # Routing
    route: Literal["retrieve", "direct"] | None = None
    route_reason: str = ""

    # Retrieval & grading
    documents: Annotated[list[RetrievedDoc], _take_last] = Field(default_factory=list)
    relevant_documents: Annotated[list[RetrievedDoc], _take_last] = Field(
        default_factory=list
    )

    # Generation & validation
    answer: str | None = None
    validation: ValidationDecision | None = None

    # Control / retries
    rewrite_count: int = 0
    regeneration_count: int = 0

    # Observability — accumulated across nodes
    call_log: Annotated[list[CallLogEntry], operator.add] = Field(default_factory=list)
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)
