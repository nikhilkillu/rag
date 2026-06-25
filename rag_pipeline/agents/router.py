"""Router agent: decide between direct LLM answer and retrieval-augmented flow."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from rag_pipeline.agents.common import invoke_with_tracking, parse_structured
from rag_pipeline.llm import make_chat_model
from rag_pipeline.schemas import GraphState, RouteDecision

AGENT = "router"

SYSTEM = (
    "[agent:router] You are a routing agent in a multi-agent RAG system. "
    "Decide whether the user's question requires looking up information in a "
    "private knowledge base (`retrieve`) or can be answered directly from the "
    "LLM's general knowledge (`direct`). "
    "Reply with a single JSON object matching this schema: "
    '{"route": "retrieve"|"direct", "reason": str}.'
)


def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
    llm = make_chat_model()
    user = f"QUESTION:\n{state.question}\n"
    content, log_entries = invoke_with_tracking(
        llm=llm,
        messages=[SystemMessage(content=SYSTEM), HumanMessage(content=user)],
        agent_name=AGENT,
        config=config,
    )
    try:
        decision = parse_structured(content, RouteDecision)
    except ValueError as exc:
        return {
            "route": "retrieve",
            "route_reason": f"fallback after parse error: {exc}",
            "errors": [f"router: {exc}"],
            "call_log": log_entries,
            "original_question": state.original_question or state.question,
        }
    return {
        "route": decision.route,
        "route_reason": decision.reason,
        "call_log": log_entries,
        "original_question": state.original_question or state.question,
    }
