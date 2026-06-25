# Multi-Agent RAG Pipeline (LangGraph + Pydantic)

A production-shaped, **multi-agent corrective-RAG** pipeline built on
[LangGraph](https://github.com/langchain-ai/langgraph) and
[Pydantic](https://docs.pydantic.dev/), with a custom callback handler that
records **every LLM call** along with **token usage**, latency, prompts,
completions, and per-agent aggregations.

```
                    +-----------+
                    |  router   |  (direct vs retrieve)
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
                |
        +-------+--------+
        | relevant docs? |
        +---+--------+---+
            |        |
           yes       no -> rewriter -> retriever  (loop, capped)
            |
      +-----v-----+
      | generator |
      +-----+-----+
            |
      +-----v-----+
      | validator |
      +-----+-----+
            |
       passed? --no--> regenerator -> validator   (loop, capped)
            |
           yes
            |
           END
```

## Agents

| Agent | Role | Structured output (Pydantic) |
|-------|------|------------------------------|
| `router` | Decide between direct answer and retrieval | `RouteDecision` |
| `retriever` | Top-k semantic search over the vector store | – (returns docs) |
| `grader` | Judge each retrieved doc for relevance | `GradeDecision` |
| `rewriter` | Improve the query if retrieval failed | `RewrittenQuery` |
| `generator` | Synthesize the final answer from context | – (free text) |
| `validator` | Check groundedness + that it answers the question | `ValidationDecision` |

All agent inputs/outputs and the shared `GraphState` are defined as **Pydantic
models** in `rag_pipeline/schemas.py`.

## Token & call tracking

`TokenTrackingCallbackHandler` (in `rag_pipeline/tracking.py`) plugs into
LangChain's callback bus and produces one `CallRecord` per LLM call:

- `call_id`, `run_id`, `parent_run_id`
- `agent` (taken from `metadata["agent"]` or `agent:<name>` tag)
- `model`, `provider`
- `prompt_tokens`, `completion_tokens`, `total_tokens`
- `latency_ms`, `started_at`, `ended_at`
- `prompt_preview`, `completion_preview` (truncated)
- `tags`, `error`

It supports both the modern `AIMessage.usage_metadata` and the legacy
`llm_output['token_usage']` shapes returned by ChatOpenAI.

`tracker.report()` returns a `UsageReport` with totals plus breakdowns
**by agent** and **by model**. Records can also be streamed to a JSONL
file by passing `jsonl_path=...`.

Each agent node attaches `metadata={"agent": "<name>"}` and `tags=["agent:<name>"]`
to its LLM invocation so calls are attributed even through nested runnables.

## Quick start

```bash
pip install -r requirements.txt

# Offline demo (FakeChatModel, hash-based embeddings — no API key needed).
python main.py "Explain corrective RAG and how it differs from naive RAG"

# Stream the per-call log to JSONL and dump the full trace at the end.
python main.py --jsonl usage.jsonl --show-trace "What is LangGraph?"
```

To use OpenAI instead, set:

```bash
export RAG_LLM_PROVIDER=openai
export RAG_EMBEDDING_PROVIDER=openai
export RAG_OPENAI_API_KEY=sk-...
export RAG_OPENAI_MODEL=gpt-4o-mini   # optional override
```

All configuration is centralized in `rag_pipeline/config.py` via
`pydantic-settings` and can be overridden through `RAG_*` environment
variables or a `.env` file.

## Programmatic usage

```python
from rag_pipeline import run_pipeline, TokenTrackingCallbackHandler

tracker = TokenTrackingCallbackHandler(jsonl_path="usage.jsonl")
state, tracker = run_pipeline(
    "What is corrective RAG?",
    docs_dir="sample_docs",
    tracker=tracker,
)

print(state.answer)
print(tracker.report().pretty())

for rec in tracker.records:
    print(rec.agent, rec.model, rec.total_tokens, rec.latency_ms)
```

`state.call_log` also carries a Pydantic-typed, per-step record of every
LLM call made by that run for downstream inspection / persistence.

## Tests

```bash
pytest -q
```

The test suite is fully offline (uses `FakeChatModel` + `FakeEmbeddings`)
and exercises the full graph, token tracking, JSONL persistence, and
per-agent aggregation.

## Project layout

```
rag_pipeline/
  __init__.py
  config.py           # Pydantic-Settings configuration
  schemas.py          # Pydantic schemas for state + agent outputs
  tracking.py         # Token / call tracking callback handler
  llm.py              # LLM factory + offline FakeChatModel
  vectorstore.py      # FakeEmbeddings + in-memory cosine store
  graph.py            # LangGraph wiring + run_pipeline helper
  agents/
    common.py         # invoke_with_tracking, structured parsing
    router.py
    retriever.py
    grader.py
    rewriter.py
    generator.py
    validator.py
sample_docs/          # Demo knowledge base
tests/                # Offline pytest suite
main.py               # CLI entry-point
requirements.txt
```
