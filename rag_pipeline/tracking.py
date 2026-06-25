"""Per-call & token-usage tracking for every LLM invocation.

The :class:`TokenTrackingCallbackHandler` plugs into LangChain's callback bus
and records one :class:`CallRecord` for every LLM / chat-model call made by
the graph. It supports usage metadata reported either via the modern
``usage_metadata`` field on ``AIMessage`` or the legacy ``llm_output``
``token_usage`` dict.

The tracker can:
  * stream records to JSONL for offline analysis,
  * group records by agent (via ``metadata["agent"]``) for an aggregated
    :class:`UsageReport`,
  * expose ``recent_since(idx)`` so each agent can attribute its own calls
    to the LangGraph state.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class CallRecord(BaseModel):
    """A single LLM call observation."""

    call_id: str
    run_id: str
    parent_run_id: str | None = None
    agent: str = "unknown"
    model: str = "unknown"
    provider: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    started_at: str = ""
    ended_at: str = ""
    prompt_preview: str = ""
    completion_preview: str = ""
    tags: list[str] = Field(default_factory=list)
    error: str | None = None


class AgentUsage(BaseModel):
    agent: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


class UsageReport(BaseModel):
    total_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    by_agent: dict[str, AgentUsage] = Field(default_factory=dict)
    by_model: dict[str, AgentUsage] = Field(default_factory=dict)

    def pretty(self) -> str:
        lines = [
            "===== Usage Report =====",
            f"calls={self.total_calls}  "
            f"prompt={self.prompt_tokens}  "
            f"completion={self.completion_tokens}  "
            f"total={self.total_tokens}  "
            f"latency={self.latency_ms:.0f}ms",
            "",
            "By agent:",
        ]
        for name, agg in sorted(self.by_agent.items()):
            lines.append(
                f"  - {name:<14} calls={agg.calls:<3} "
                f"prompt={agg.prompt_tokens:<6} "
                f"completion={agg.completion_tokens:<6} "
                f"total={agg.total_tokens:<6} "
                f"latency={agg.latency_ms:.0f}ms"
            )
        lines.append("")
        lines.append("By model:")
        for name, agg in sorted(self.by_model.items()):
            lines.append(
                f"  - {name:<24} calls={agg.calls:<3} total_tokens={agg.total_tokens}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Callback handler
# ---------------------------------------------------------------------------


def _truncate(text: str, limit: int = 240) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _extract_messages_text(messages: list[list[BaseMessage]]) -> str:
    """Compact representation of the prompt for `prompt_preview`."""
    parts: list[str] = []
    for batch in messages:
        for msg in batch:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            parts.append(f"{msg.type}: {content}")
    return " | ".join(parts)


class TokenTrackingCallbackHandler(BaseCallbackHandler):
    """A thread-safe callback handler that records every LLM call.

    Pass an instance via ``config={"callbacks": [handler]}`` when invoking
    the graph, or attach it directly to chat models. Agent attribution is
    derived from the ``metadata["agent"]`` field passed at invocation time.
    """

    # We need the handler to run inline so timing is accurate even when callbacks
    # are dispatched on background threads.
    run_inline: bool = True

    def __init__(self, *, jsonl_path: str | Path | None = None) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._starts: dict[UUID, dict[str, Any]] = {}
        self.records: list[CallRecord] = []
        self._jsonl_path: Path | None = Path(jsonl_path) if jsonl_path else None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all collected records (does NOT truncate the JSONL file)."""
        with self._lock:
            self._starts.clear()
            self.records.clear()

    def report(self) -> UsageReport:
        """Aggregate the recorded calls into a :class:`UsageReport`."""
        report = UsageReport()
        with self._lock:
            records = list(self.records)
        for rec in records:
            report.total_calls += 1
            report.prompt_tokens += rec.prompt_tokens
            report.completion_tokens += rec.completion_tokens
            report.total_tokens += rec.total_tokens
            report.latency_ms += rec.latency_ms

            agent_bucket = report.by_agent.setdefault(
                rec.agent, AgentUsage(agent=rec.agent)
            )
            agent_bucket.calls += 1
            agent_bucket.prompt_tokens += rec.prompt_tokens
            agent_bucket.completion_tokens += rec.completion_tokens
            agent_bucket.total_tokens += rec.total_tokens
            agent_bucket.latency_ms += rec.latency_ms

            model_bucket = report.by_model.setdefault(
                rec.model, AgentUsage(agent=rec.model)
            )
            model_bucket.calls += 1
            model_bucket.prompt_tokens += rec.prompt_tokens
            model_bucket.completion_tokens += rec.completion_tokens
            model_bucket.total_tokens += rec.total_tokens
            model_bucket.latency_ms += rec.latency_ms
        return report

    def recent_since(self, idx: int) -> list[CallRecord]:
        """Return records appended after position ``idx``."""
        with self._lock:
            return list(self.records[idx:])

    def __len__(self) -> int:
        with self._lock:
            return len(self.records)

    # ------------------------------------------------------------------
    # LangChain callback hooks
    # ------------------------------------------------------------------

    def on_chat_model_start(  # type: ignore[override]
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self._record_start(
            serialized=serialized,
            prompt=_extract_messages_text(messages),
            run_id=run_id,
            parent_run_id=parent_run_id,
            tags=tags or [],
            metadata=metadata or {},
        )

    def on_llm_start(  # type: ignore[override]
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self._record_start(
            serialized=serialized,
            prompt=" | ".join(prompts),
            run_id=run_id,
            parent_run_id=parent_run_id,
            tags=tags or [],
            metadata=metadata or {},
        )

    def on_llm_end(  # type: ignore[override]
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **_: Any,
    ) -> None:
        with self._lock:
            start = self._starts.pop(run_id, None)
        if start is None:
            return

        prompt_tokens, completion_tokens, total_tokens = _extract_usage(response)

        # Best-effort completion preview.
        completion_text = ""
        try:
            gens = response.generations[0]
            if gens:
                first = gens[0]
                # ChatGeneration has .message, plain Generation has .text
                message = getattr(first, "message", None)
                if message is not None:
                    completion_text = (
                        message.content
                        if isinstance(message.content, str)
                        else str(message.content)
                    )
                else:
                    completion_text = first.text
        except Exception:  # pragma: no cover - defensive
            completion_text = ""

        ended_at = time.time()
        record = CallRecord(
            call_id=uuid.uuid4().hex,
            run_id=str(run_id),
            parent_run_id=(
                str(start["parent_run_id"]) if start["parent_run_id"] else None
            ),
            agent=start["agent"],
            model=_extract_model_name(response, start.get("model_hint", "unknown")),
            provider=start.get("provider", "unknown"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
            latency_ms=(ended_at - start["started_monotonic"]) * 1000.0,
            started_at=start["started_at"],
            ended_at=datetime.fromtimestamp(ended_at, tz=timezone.utc).isoformat(),
            prompt_preview=_truncate(start["prompt"]),
            completion_preview=_truncate(completion_text),
            tags=start["tags"],
        )
        self._append(record)

    def on_llm_error(  # type: ignore[override]
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **_: Any,
    ) -> None:
        with self._lock:
            start = self._starts.pop(run_id, None)
        if start is None:
            return
        ended_at = time.time()
        record = CallRecord(
            call_id=uuid.uuid4().hex,
            run_id=str(run_id),
            parent_run_id=(
                str(start["parent_run_id"]) if start["parent_run_id"] else None
            ),
            agent=start["agent"],
            model=start.get("model_hint", "unknown"),
            provider=start.get("provider", "unknown"),
            latency_ms=(ended_at - start["started_monotonic"]) * 1000.0,
            started_at=start["started_at"],
            ended_at=datetime.fromtimestamp(ended_at, tz=timezone.utc).isoformat(),
            prompt_preview=_truncate(start["prompt"]),
            tags=start["tags"],
            error=f"{type(error).__name__}: {error}",
        )
        self._append(record)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _record_start(
        self,
        *,
        serialized: dict[str, Any],
        prompt: str,
        run_id: UUID,
        parent_run_id: UUID | None,
        tags: list[str],
        metadata: dict[str, Any],
    ) -> None:
        agent = str(metadata.get("agent") or _agent_from_tags(tags) or "unknown")
        provider = "unknown"
        model_hint = "unknown"
        if isinstance(serialized, dict):
            kwargs = serialized.get("kwargs") or {}
            model_hint = (
                kwargs.get("model")
                or kwargs.get("model_name")
                or serialized.get("name", "unknown")
            )
            ids = serialized.get("id") or []
            if isinstance(ids, list) and ids:
                provider = ids[-1] if isinstance(ids[-1], str) else "unknown"
        with self._lock:
            self._starts[run_id] = {
                "agent": agent,
                "provider": provider,
                "model_hint": model_hint,
                "prompt": prompt,
                "tags": list(tags),
                "parent_run_id": parent_run_id,
                "started_monotonic": time.time(),
                "started_at": datetime.now(tz=timezone.utc).isoformat(),
            }

    def _append(self, record: CallRecord) -> None:
        with self._lock:
            self.records.append(record)
        if self._jsonl_path is not None:
            try:
                with self._jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(record.model_dump_json() + "\n")
            except OSError:  # pragma: no cover - filesystem issues
                pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent_from_tags(tags: list[str]) -> str | None:
    for tag in tags:
        if tag.startswith("agent:"):
            return tag.split(":", 1)[1]
    return None


def _extract_usage(response: LLMResult) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, total_tokens).

    Supports both the modern ``usage_metadata`` on ``AIMessage`` and the
    legacy ``llm_output['token_usage']`` shape returned by ChatOpenAI.
    """

    prompt = completion = total = 0

    # 1) Modern: AIMessage.usage_metadata
    try:
        for batch in response.generations:
            for gen in batch:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg is not None else None
                if meta:
                    prompt += int(meta.get("input_tokens", 0) or 0)
                    completion += int(meta.get("output_tokens", 0) or 0)
                    total += int(meta.get("total_tokens", 0) or 0)
    except Exception:  # pragma: no cover
        pass

    if prompt or completion or total:
        return prompt, completion, total

    # 2) Legacy: llm_output["token_usage"] -> {"prompt_tokens", "completion_tokens", "total_tokens"}
    llm_output = response.llm_output or {}
    token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    prompt = int(token_usage.get("prompt_tokens", 0) or 0)
    completion = int(token_usage.get("completion_tokens", 0) or 0)
    total = int(
        token_usage.get("total_tokens", 0) or (prompt + completion)
    )
    return prompt, completion, total


def _extract_model_name(response: LLMResult, fallback: str) -> str:
    llm_output = response.llm_output or {}
    return str(
        llm_output.get("model_name")
        or llm_output.get("model")
        or fallback
    )
