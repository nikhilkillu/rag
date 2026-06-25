"""Unit tests for the token-tracking callback handler."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from rag_pipeline.llm import FakeChatModel
from rag_pipeline.tracking import TokenTrackingCallbackHandler


def _invoke(llm, tracker, agent: str, text: str = "hello world"):
    return llm.invoke(
        [SystemMessage(content="sys"), HumanMessage(content=text)],
        config={
            "callbacks": [tracker],
            "metadata": {"agent": agent},
            "tags": [f"agent:{agent}"],
        },
    )


def test_tracks_single_call_with_usage():
    tracker = TokenTrackingCallbackHandler()
    llm = FakeChatModel()

    _invoke(llm, tracker, agent="router")

    assert len(tracker.records) == 1
    rec = tracker.records[0]
    assert rec.agent == "router"
    assert rec.model == "fake-chat-1"
    assert rec.prompt_tokens > 0
    assert rec.completion_tokens > 0
    assert rec.total_tokens == rec.prompt_tokens + rec.completion_tokens
    assert rec.latency_ms >= 0
    assert rec.prompt_preview  # captured prompt summary


def test_aggregates_by_agent_and_model():
    tracker = TokenTrackingCallbackHandler()
    llm = FakeChatModel()
    _invoke(llm, tracker, agent="router")
    _invoke(llm, tracker, agent="grader", text="doc + question")
    _invoke(llm, tracker, agent="grader", text="another doc")

    report = tracker.report()
    assert report.total_calls == 3
    assert report.by_agent["router"].calls == 1
    assert report.by_agent["grader"].calls == 2
    assert report.by_model["fake-chat-1"].calls == 3
    assert report.total_tokens > 0


def test_jsonl_persistence(tmp_path: Path):
    log_path = tmp_path / "usage.jsonl"
    tracker = TokenTrackingCallbackHandler(jsonl_path=log_path)
    llm = FakeChatModel()
    _invoke(llm, tracker, agent="generator")
    _invoke(llm, tracker, agent="validator")

    assert log_path.exists()
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert {p["agent"] for p in parsed} == {"generator", "validator"}
    for record in parsed:
        assert record["total_tokens"] == record["prompt_tokens"] + record["completion_tokens"]


def test_recent_since_returns_only_new():
    tracker = TokenTrackingCallbackHandler()
    llm = FakeChatModel()
    _invoke(llm, tracker, agent="a")
    cursor = len(tracker)
    _invoke(llm, tracker, agent="b")
    _invoke(llm, tracker, agent="c")

    new = tracker.recent_since(cursor)
    assert [r.agent for r in new] == ["b", "c"]
