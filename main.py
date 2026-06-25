"""CLI entry-point for the multi-agent RAG pipeline.

Usage::

    python main.py "What is corrective RAG?"
    python main.py --docs sample_docs --jsonl usage.jsonl "..."

By default the pipeline uses the offline ``FakeChatModel`` so it works
without any API keys. Set ``RAG_LLM_PROVIDER=openai`` (and
``RAG_OPENAI_API_KEY=...``) to use a real model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_pipeline.config import Settings
from rag_pipeline.graph import run_pipeline
from rag_pipeline.tracking import TokenTrackingCallbackHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-agent RAG pipeline (LangGraph + Pydantic).")
    parser.add_argument("question", help="The question to answer.")
    parser.add_argument(
        "--docs",
        default="sample_docs",
        help="Directory containing .txt knowledge-base files. (default: sample_docs)",
    )
    parser.add_argument(
        "--jsonl",
        default=None,
        help="Optional path to write per-call records as JSONL.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print the per-call trace at the end.",
    )
    args = parser.parse_args(argv)

    settings = Settings(usage_log_path=args.jsonl)

    docs_dir = Path(args.docs)
    if not docs_dir.exists():
        print(f"Docs directory '{docs_dir}' does not exist.", file=sys.stderr)
        return 2

    tracker = TokenTrackingCallbackHandler(jsonl_path=args.jsonl)
    state, _ = run_pipeline(
        args.question,
        docs_dir=docs_dir,
        settings=settings,
        tracker=tracker,
    )

    print("=" * 72)
    print(f"Question: {state.original_question}")
    print(f"Route:    {state.route}  ({state.route_reason})")
    print(f"Docs:     retrieved={len(state.documents)} relevant={len(state.relevant_documents)}")
    print(f"Rewrites: {state.rewrite_count}   regens: {state.regeneration_count}")
    if state.validation:
        print(
            f"Validation: grounded={state.validation.grounded} "
            f"answers_question={state.validation.answers_question} "
            f"({state.validation.reason})"
        )
    print()
    print("Answer:")
    print(state.answer or "(no answer)")
    print()
    print(tracker.report().pretty())

    if args.show_trace:
        print()
        print("===== Per-call trace =====")
        for rec in tracker.records:
            print(json.dumps(rec.model_dump(), indent=2, default=str))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
