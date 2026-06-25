"""Retriever agent: pull top-k chunks from the vector store.

The retriever doesn't call an LLM, but it still emits a synthetic
:class:`CallLogEntry` so the trace lists every step taken by the graph.
"""

from __future__ import annotations

import time
from typing import Optional

from langchain_core.runnables import RunnableConfig

from rag_pipeline.config import Settings
from rag_pipeline.schemas import CallLogEntry, GraphState
from rag_pipeline.vectorstore import SimpleVectorStore

AGENT = "retriever"


def make_retriever_node(store: SimpleVectorStore, settings: Settings | None = None):
    settings = settings or Settings()

    def run(state: GraphState, config: Optional[RunnableConfig] = None) -> dict:
        started = time.time()
        docs = store.similarity_search(state.question, k=settings.top_k)
        latency_ms = (time.time() - started) * 1000.0
        entry = CallLogEntry(
            agent=AGENT,
            model="vector-store",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=latency_ms,
        )
        return {"documents": docs, "relevant_documents": [], "call_log": [entry]}

    return run
