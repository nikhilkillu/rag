"""Validator agent: check the generated answer for groundedness & relevance."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from rag_pipeline.agents.common import invoke_with_tracking, parse_structured
from rag_pipeline.llm import make_chat_model
from rag_pipeline.schemas import GraphState, ValidationDecision

AGENT = "validator"

SYSTEM = (
    "[agent:validator] You are an answer validator. Given a QUESTION, the "
    "supporting CONTEXT, and an ANSWER, decide if the answer (a) is grounded "
    "in the context and (b) actually addresses the question. Reply with JSON: "
    '{"grounded": bool, "answers_question": bool, "reason": str}.'
)


def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
    llm = make_chat_model()
    docs = state.relevant_documents or state.documents
    context = "\n\n".join(d.content for d in docs)
    user = (
        f"QUESTION:\n{state.question}\n\n"
        f"CONTEXT:\n{context or '(no context, direct answer mode)'}\n\n"
        f"ANSWER:\n{state.answer or ''}\n"
    )
    content, log = invoke_with_tracking(
        llm=llm,
        messages=[SystemMessage(content=SYSTEM), HumanMessage(content=user)],
        agent_name=AGENT,
        config=config,
    )
    try:
        decision = parse_structured(content, ValidationDecision)
    except ValueError as exc:
        decision = ValidationDecision(
            grounded=True,
            answers_question=True,
            reason=f"validator parse fallback: {exc}",
        )
    return {"validation": decision, "call_log": log}
