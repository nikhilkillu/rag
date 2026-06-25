"""Grader agent: judge each retrieved document for relevance."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from rag_pipeline.agents.common import invoke_with_tracking, parse_structured
from rag_pipeline.llm import make_chat_model
from rag_pipeline.schemas import GradeDecision, GraphState, RetrievedDoc

AGENT = "grader"

SYSTEM = (
    "[agent:grader] You are a strict relevance grader. Given a question and a "
    "document, decide whether the document contains information useful for "
    "answering the question. Reply with JSON: "
    '{"relevant": bool, "reason": str}.'
)


def _grade_one(llm, question: str, doc: RetrievedDoc, config) -> tuple[RetrievedDoc, list]:
    user = f"QUESTION:\n{question}\n\nDOCUMENT:\n{doc.content}\n"
    content, log = invoke_with_tracking(
        llm=llm,
        messages=[SystemMessage(content=SYSTEM), HumanMessage(content=user)],
        agent_name=AGENT,
        config=config,
    )
    try:
        decision = parse_structured(content, GradeDecision)
    except ValueError as exc:
        graded = doc.model_copy(update={"relevant": False, "grade_reason": f"parse error: {exc}"})
        return graded, log
    graded = doc.model_copy(
        update={"relevant": decision.relevant, "grade_reason": decision.reason}
    )
    return graded, log


def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
    llm = make_chat_model()
    graded: list[RetrievedDoc] = []
    all_log = []
    for doc in state.documents:
        g, log = _grade_one(llm, state.question, doc, config)
        graded.append(g)
        all_log.extend(log)
    relevant = [d for d in graded if d.relevant]
    return {
        "documents": graded,
        "relevant_documents": relevant,
        "call_log": all_log,
    }
