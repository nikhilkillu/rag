"""LangGraph wiring for the multi-agent RAG pipeline.

Flow (corrective-RAG style):

                    +-----------+
                    |  router   |
                    +-----+-----+
                          |
                +---------+--------+
                |                  |
            retrieve            direct
                |                  |
          +-----v-----+      +-----v-----+
          | retriever |      | generator |
          +-----+-----+      +-----+-----+
                |                  |
          +-----v-----+      +-----v-----+
          |  grader   |      | validator |
          +-----+-----+      +-----+-----+
                |                  |
        +-------+--------+         |
        | relevant docs? |         |
        +---+--------+---+         |
            |        |             |
           yes       no            |
            |        |             |
            |   +----v-----+       |
            |   | rewriter |---+   |
            |   +----+-----+   |   |
            |        |         |   |
            |        +---------+   |
            |   (loop back to      |
            |    retriever, up to  |
            |    max_rewrites)     |
            |                      |
      +-----v-----+                |
      | generator |                |
      +-----+-----+                |
            |                      |
      +-----v-----+                |
      | validator |                |
      +-----+-----+                |
            |                      |
       +----+-----+                |
       | passed?  |                |
       +-+------+-+                |
         |      |                  |
        yes     no                 |
         |      |                  |
         |   regen <= max?         |
         |   yes -> generator      |
         |   no  -> END            |
         v                         v
        END                       END
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from rag_pipeline.agents import (
    generator as generator_agent,
    grader as grader_agent,
    retriever as retriever_agent,
    rewriter as rewriter_agent,
    router as router_agent,
    validator as validator_agent,
)
from rag_pipeline.config import Settings
from rag_pipeline.schemas import GraphState
from rag_pipeline.tracking import TokenTrackingCallbackHandler
from rag_pipeline.vectorstore import SimpleVectorStore, build_vectorstore_from_dir


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------


def _after_router(state: GraphState) -> Literal["retrieve", "direct"]:
    return state.route or "retrieve"


def _after_grader(state: GraphState, settings: Settings):
    if len(state.relevant_documents) >= settings.relevance_threshold:
        return "enough"
    if state.rewrite_count < settings.max_rewrites:
        return "rewrite"
    return "give_up"


def _after_validator(state: GraphState, settings: Settings):
    if state.validation and state.validation.passed:
        return "done"
    if state.regeneration_count < settings.max_regenerations:
        return "regenerate"
    return "done"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_graph(store: SimpleVectorStore, settings: Settings | None = None):
    """Build and compile the LangGraph state machine."""
    settings = settings or Settings()

    builder = StateGraph(GraphState)

    builder.add_node("router", router_agent.run)
    builder.add_node("retriever", retriever_agent.make_retriever_node(store, settings))
    builder.add_node("grader", grader_agent.run)
    builder.add_node("rewriter", rewriter_agent.run)
    builder.add_node("generator", generator_agent.run)
    builder.add_node(
        "regenerator",
        lambda state, config=None: {
            **generator_agent.run(state, config),
            "regeneration_count": state.regeneration_count + 1,
        },
    )
    builder.add_node("validator", validator_agent.run)

    builder.add_edge(START, "router")

    builder.add_conditional_edges(
        "router",
        _after_router,
        {"retrieve": "retriever", "direct": "generator"},
    )

    builder.add_edge("retriever", "grader")

    builder.add_conditional_edges(
        "grader",
        lambda s: _after_grader(s, settings),
        {
            "enough": "generator",
            "rewrite": "rewriter",
            "give_up": "generator",
        },
    )

    builder.add_edge("rewriter", "retriever")
    builder.add_edge("generator", "validator")

    builder.add_conditional_edges(
        "validator",
        lambda s: _after_validator(s, settings),
        {
            "done": END,
            "regenerate": "regenerator",
        },
    )

    builder.add_edge("regenerator", "validator")

    return builder.compile()


# ---------------------------------------------------------------------------
# High-level helper
# ---------------------------------------------------------------------------


def run_pipeline(
    question: str,
    *,
    store: SimpleVectorStore | None = None,
    docs_dir: str | Path | None = None,
    settings: Settings | None = None,
    tracker: TokenTrackingCallbackHandler | None = None,
) -> tuple[GraphState, TokenTrackingCallbackHandler]:
    """Run a single question through the graph.

    Returns ``(final_state, tracker)``. The tracker exposes
    :meth:`TokenTrackingCallbackHandler.report` for the aggregated usage.
    """
    settings = settings or Settings()
    if store is None:
        if docs_dir is None:
            raise ValueError("Either `store` or `docs_dir` must be provided.")
        store = build_vectorstore_from_dir(docs_dir, settings=settings)

    graph = build_graph(store, settings)
    if tracker is None:
        tracker = TokenTrackingCallbackHandler(jsonl_path=settings.usage_log_path)

    config: RunnableConfig = {"callbacks": [tracker], "recursion_limit": 50}
    initial = GraphState(question=question, original_question=question)
    final_dict = graph.invoke(initial, config=config)
    final_state = GraphState.model_validate(final_dict)
    return final_state, tracker
