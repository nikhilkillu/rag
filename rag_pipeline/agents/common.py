"""Shared helpers for agent nodes."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from rag_pipeline.schemas import CallLogEntry
from rag_pipeline.tracking import TokenTrackingCallbackHandler

T = TypeVar("T", bound=BaseModel)


def get_tracker(config: Optional[RunnableConfig]) -> Optional[TokenTrackingCallbackHandler]:
    """Find the :class:`TokenTrackingCallbackHandler` attached to this run."""
    if not config:
        return None
    callbacks = config.get("callbacks") or []
    if hasattr(callbacks, "handlers"):  # CallbackManager
        candidates = list(getattr(callbacks, "handlers", []))
    else:
        candidates = list(callbacks)
    for cb in candidates:
        if isinstance(cb, TokenTrackingCallbackHandler):
            return cb
    return None


def invoke_with_tracking(
    *,
    llm: BaseChatModel,
    messages: list[BaseMessage],
    agent_name: str,
    config: Optional[RunnableConfig],
) -> tuple[str, list[CallLogEntry]]:
    """Invoke the LLM, tagging the call so the tracker can attribute it.

    Returns the assistant content string plus a list of :class:`CallLogEntry`
    capturing every LLM call made during this invocation (almost always 1).
    """
    tracker = get_tracker(config)
    before = len(tracker) if tracker is not None else 0

    invocation_config: RunnableConfig = {
        "metadata": {"agent": agent_name},
        "tags": [f"agent:{agent_name}"],
        "run_name": f"agent:{agent_name}",
    }
    if tracker is not None:
        invocation_config["callbacks"] = [tracker]

    response = llm.invoke(messages, config=invocation_config)
    content = response.content if isinstance(response.content, str) else str(response.content)

    new_entries: list[CallLogEntry] = []
    if tracker is not None:
        for rec in tracker.recent_since(before):
            new_entries.append(
                CallLogEntry(
                    agent=rec.agent,
                    model=rec.model,
                    prompt_tokens=rec.prompt_tokens,
                    completion_tokens=rec.completion_tokens,
                    total_tokens=rec.total_tokens,
                    latency_ms=rec.latency_ms,
                )
            )
    return content, new_entries


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)
_BARE_JSON_RE = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


def parse_structured(content: str, schema: type[T]) -> T:
    """Parse the model's text content into ``schema`` (Pydantic).

    Tries fenced ```json blocks first, then any JSON-looking substring, and
    finally falls back to constructing the schema's defaults with the raw
    text in a ``reason``/``question`` field where possible.
    """
    candidates = []
    fenced = _FENCED_JSON_RE.search(content)
    if fenced:
        candidates.append(fenced.group(1))
    bare = _BARE_JSON_RE.search(content)
    if bare:
        candidates.append(bare.group(1))
    candidates.append(content)

    last_err: Exception | None = None
    for cand in candidates:
        cand = cand.strip()
        try:
            payload: Any = json.loads(cand)
            return schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = exc
            continue

    raise ValueError(
        f"Could not parse structured output for {schema.__name__}: "
        f"{last_err}; raw={content[:200]!r}"
    )
