"""End-to-end tests for the multi-agent RAG pipeline.

These tests use the offline :class:`FakeChatModel` and ``FakeEmbeddings``
so they require no external services.
"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.config import Settings
from rag_pipeline.graph import run_pipeline
from rag_pipeline.tracking import TokenTrackingCallbackHandler
from rag_pipeline.vectorstore import build_vectorstore_from_dir


SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


def _settings(**overrides) -> Settings:
    base = dict(
        llm_provider="fake",
        embedding_provider="fake",
        max_rewrites=1,
        max_regenerations=1,
    )
    base.update(overrides)
    return Settings(**base)


def test_pipeline_retrieves_and_generates_answer():
    settings = _settings()
    state, tracker = run_pipeline(
        "Explain corrective RAG and its components",
        docs_dir=SAMPLE_DOCS,
        settings=settings,
    )

    assert state.route == "retrieve"
    assert state.answer is not None and state.answer.strip()
    assert state.validation is not None
    # At least one document should have been retrieved.
    assert len(state.documents) > 0
    # Tracker captured each LLM call (router, grader×N, generator, validator).
    assert len(tracker.records) >= 3
    agents = {r.agent for r in tracker.records}
    assert {"router", "generator", "validator"}.issubset(agents)


def test_pipeline_call_log_appears_in_state():
    state, tracker = run_pipeline(
        "What is corrective RAG?",
        docs_dir=SAMPLE_DOCS,
        settings=_settings(),
    )

    assert state.call_log, "call_log should be populated"
    total_state_tokens = sum(e.total_tokens for e in state.call_log if e.model != "vector-store")
    total_tracker_tokens = tracker.report().total_tokens
    # Every LLM call should be reflected in both views.
    assert total_state_tokens == total_tracker_tokens > 0


def test_usage_report_groups_by_agent():
    _, tracker = run_pipeline(
        "Explain how token tracking works in LangChain",
        docs_dir=SAMPLE_DOCS,
        settings=_settings(),
    )
    report = tracker.report()
    assert report.total_calls > 0
    assert "router" in report.by_agent
    for agent_name, agg in report.by_agent.items():
        assert agg.calls > 0
        assert agg.total_tokens >= 0
        assert agg.total_tokens == agg.prompt_tokens + agg.completion_tokens
    assert report.pretty().startswith("===== Usage Report =====")


def test_jsonl_export_via_tracker(tmp_path):
    log_path = tmp_path / "usage.jsonl"
    tracker = TokenTrackingCallbackHandler(jsonl_path=log_path)
    run_pipeline(
        "Tell me about LangGraph",
        docs_dir=SAMPLE_DOCS,
        settings=_settings(),
        tracker=tracker,
    )
    assert log_path.exists()
    contents = log_path.read_text().strip().splitlines()
    assert len(contents) == len(tracker.records) > 0


def test_vectorstore_loads_sample_docs():
    settings = _settings()
    store = build_vectorstore_from_dir(SAMPLE_DOCS, settings=settings)
    assert len(store) > 0
    hits = store.similarity_search("corrective rag", k=2)
    assert len(hits) == 2
    for hit in hits:
        assert hit.content
        assert hit.source
