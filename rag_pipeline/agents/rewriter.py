"""Rewriter agent: improve the question when retrieval came back unhelpful."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from rag_pipeline.agents.common import invoke_with_tracking, parse_structured
from rag_pipeline.llm import make_chat_model
from rag_pipeline.schemas import GraphState, RewrittenQuery

AGENT = "rewriter"

SYSTEM = (
    "[agent:rewriter] You rewrite questions so that a semantic search engine "
    "can find better matches. Preserve the original intent but make the query "
    "concrete and information-dense. Reply with JSON: "
    '{"question": str, "reason": str}.'
)


def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
    llm = make_chat_model()
    user = f"QUESTION:\n{state.question}\n"
    content, log = invoke_with_tracking(
        llm=llm,
        messages=[SystemMessage(content=SYSTEM), HumanMessage(content=user)],
        agent_name=AGENT,
        config=config,
    )
    try:
        rewrite = parse_structured(content, RewrittenQuery)
    except ValueError as exc:
        return {
            "errors": [f"rewriter: {exc}"],
            "rewrite_count": state.rewrite_count + 1,
            "call_log": log,
        }
    return {
        "question": rewrite.question,
        "rewrite_count": state.rewrite_count + 1,
        "call_log": log,
    }
