"""Generator agent: produce the final natural-language answer."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from rag_pipeline.agents.common import invoke_with_tracking
from rag_pipeline.llm import make_chat_model
from rag_pipeline.schemas import GraphState

AGENT = "generator"

SYSTEM_WITH_CTX = (
    "[agent:generator] You are a helpful assistant. Answer the user's "
    "QUESTION using ONLY the CONTEXT provided. If the context is "
    "insufficient, say so. Keep the answer concise (<= 5 sentences)."
)

SYSTEM_NO_CTX = (
    "[agent:generator] You are a helpful assistant. Answer the user's "
    "QUESTION concisely using general knowledge."
)


def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
    llm = make_chat_model()
    docs = state.relevant_documents or state.documents
    context = "\n\n---\n\n".join(
        f"[source: {d.source or '?'}]\n{d.content}" for d in docs
    )
    if context:
        system = SYSTEM_WITH_CTX
        user = f"QUESTION:\n{state.question}\n\nCONTEXT:\n{context}\n"
    else:
        system = SYSTEM_NO_CTX
        user = f"QUESTION:\n{state.question}\n"

    content, log = invoke_with_tracking(
        llm=llm,
        messages=[SystemMessage(content=system), HumanMessage(content=user)],
        agent_name=AGENT,
        config=config,
    )
    return {"answer": content.strip(), "call_log": log}
