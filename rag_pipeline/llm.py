"""LLM factory.

Returns either a real ``ChatOpenAI`` (when ``RAG_LLM_PROVIDER=openai`` and an
API key is configured) or a deterministic offline :class:`FakeChatModel`
that lets the full multi-agent pipeline run without any network access.

The Fake model emits realistic ``usage_metadata`` so the token-tracking
callback exercises the same code paths as in production.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_pipeline.config import Settings


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def make_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Return a chat model honouring ``settings.llm_provider``."""
    settings = settings or Settings()
    if settings.llm_provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "langchain-openai must be installed to use the OpenAI provider."
            ) from exc
        return ChatOpenAI(
            model=settings.openai_model,
            temperature=settings.temperature,
            api_key=settings.openai_api_key,
        )
    return FakeChatModel()


# ---------------------------------------------------------------------------
# Offline FakeChatModel
# ---------------------------------------------------------------------------


_JSON_HINT_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


class FakeChatModel(BaseChatModel):
    """Deterministic stand-in chat model for offline use & tests.

    It inspects the *last* human/system message in the prompt for keywords
    that identify the calling agent (router / grader / validator / etc.)
    and returns a structurally valid JSON or prose reply. Token usage is
    reported via ``usage_metadata`` so the tracking handler captures
    realistic numbers.
    """

    model_name: str = "fake-chat-1"

    @property
    def _llm_type(self) -> str:  # pragma: no cover - trivial
        return "fake-chat"

    # ------------------------------------------------------------------

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(
            m.content if isinstance(m.content, str) else str(m.content) for m in messages
        )
        reply = _craft_reply(prompt_text)

        prompt_tokens = max(1, len(prompt_text.split()))
        completion_tokens = max(1, len(reply.split()))
        usage = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        message = AIMessage(content=reply, usage_metadata=usage)
        gen = ChatGeneration(message=message)
        return ChatResult(
            generations=[gen],
            llm_output={
                "model_name": self.model_name,
                "token_usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )


def _craft_reply(prompt_text: str) -> str:
    """Heuristically craft a deterministic reply matching the agent's task."""
    lowered = prompt_text.lower()

    # Hint from prompt: explicit JSON example block
    hint = _JSON_HINT_RE.search(prompt_text)
    if hint:
        try:
            json.loads(hint.group(1))
            return hint.group(1)
        except json.JSONDecodeError:
            pass

    # ----- Router -----
    if "[agent:router]" in lowered:
        needs_lookup = any(
            kw in lowered
            for kw in (
                "what is",
                "who is",
                "when did",
                "explain",
                "describe",
                "how does",
                "tell me about",
            )
        )
        decision = "retrieve" if needs_lookup else "direct"
        return json.dumps(
            {"route": decision, "reason": "fake-router heuristic"},
        )

    # ----- Grader -----
    if "[agent:grader]" in lowered:
        # Find DOCUMENT and QUESTION blocks, decide relevance via keyword overlap.
        doc = _extract_block(prompt_text, "DOCUMENT")
        question = _extract_block(prompt_text, "QUESTION")
        relevant = _keyword_overlap(doc, question)
        return json.dumps(
            {
                "relevant": relevant,
                "reason": (
                    "keyword overlap ok" if relevant else "no overlap with question"
                ),
            }
        )

    # ----- Validator -----
    if "[agent:validator]" in lowered:
        answer = _extract_block(prompt_text, "ANSWER")
        question = _extract_block(prompt_text, "QUESTION")
        grounded = bool(answer.strip()) and len(answer.split()) >= 3
        addresses = _keyword_overlap(answer, question)
        return json.dumps(
            {
                "grounded": grounded,
                "answers_question": addresses,
                "reason": "fake-validator heuristic",
            }
        )

    # ----- Rewriter -----
    if "[agent:rewriter]" in lowered:
        question = _extract_block(prompt_text, "QUESTION")
        rewritten = f"{question.strip()} (clarified: list concrete facts)"
        return json.dumps(
            {"question": rewritten, "reason": "added clarification"}
        )

    # ----- Generator -----
    if "[agent:generator]" in lowered:
        question = _extract_block(prompt_text, "QUESTION")
        context = _extract_block(prompt_text, "CONTEXT")
        if not context.strip():
            return (
                f"Based on general knowledge, here is a concise answer to "
                f"'{question.strip()}'."
            )
        snippet = context.strip().splitlines()[0][:160]
        return (
            f"Answer to '{question.strip()}': {snippet} (synthesised from the "
            f"retrieved context)."
        )

    return "ok"


def _extract_block(text: str, label: str) -> str:
    """Return the content of a ``LABEL:`` block, up to the next blank line or label."""
    pattern = re.compile(
        rf"{label}:\s*(.*?)(?=\n[A-Z_]+:|\Z)", re.DOTALL | re.IGNORECASE
    )
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _keyword_overlap(a: str, b: str) -> bool:
    tokens_a = {t for t in re.findall(r"[a-zA-Z0-9]+", a.lower()) if len(t) > 3}
    tokens_b = {t for t in re.findall(r"[a-zA-Z0-9]+", b.lower()) if len(t) > 3}
    if not tokens_a or not tokens_b:
        return False
    return bool(tokens_a & tokens_b)
