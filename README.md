[![CI](https://github.com/RYangData/agent-memory-and-observability/actions/workflows/ci.yml/badge.svg)](https://github.com/RYangData/agent-memory-and-observability/actions/workflows/ci.yml)

# Agent memory and observability

A personal project on two things an LLM agent needs that are easy to hand-wave:
**memory** (what the agent keeps between turns and sessions, and how it finds it
again) and **observability** (seeing what the agent actually did, call by call).
Both parts are small, plain Python built around the same toy domain, a
coffee-subscription support agent, so the code stays about the idea rather than
a framework.

| Part | What it shows |
|---|---|
| [`memory/`](memory/) | Five stages, each adding one memory type: none, working, episodic with summarisation, semantic (RAG), procedural (a tool index found by embedding search plus recorded workflows). Each stage prints what it fixed and what is still broken. |
| [`observability/`](observability/) | One agent with no tracing code, traced two ways: Arize Phoenix (local, OpenTelemetry auto-instrumentation) and W&B Weave (hosted, decorators plus a small Evaluation). |

![Phoenix span tree for one agent run: agent.run, LLM call, tools.execute, LLM call](observability/screenshots/phoenix-trace-tree.png)

*Phoenix span tree from an earlier version of the code that called Claude through
Bedrock's Converse API (hence the `bedrock.converse` span names); see [Status](#status).*

## Quickstart

The offline tests need only the Anthropic SDK: no key, no network.

```bash
git clone https://github.com/RYangData/agent-memory-and-observability.git
cd agent-memory-and-observability/memory
python3 -m venv .venv && . .venv/bin/activate
pip install "anthropic>=2.20"
python -m unittest discover -s tests -v      # 3 tests
```

The observability tests run the same way from `observability/` with
`pip install "anthropic>=1,<3"` (2 tests).

Running the demos themselves needs model access:

```bash
cp .env.example .env            # set ANTHROPIC_API_KEY; .env is git-ignored
set -a && . ./.env && set +a    # the code reads the environment, not the file
cd memory && pip install -r requirements.txt && ./run_all.sh   # run_all.sh needs zsh
```

Phoenix and Weave setup is in [`observability/README.md`](observability/README.md).
The two parts use separate environments because Arize Phoenix 23 pins `anthropic<2`.

### Model and embedding settings

| Variable | Default | Alternative |
|---|---|---|
| `LLM_PROVIDER` | `anthropic`: Anthropic API with `ANTHROPIC_API_KEY` | `bedrock`: Claude on Amazon Bedrock through the standard AWS credential chain (`AWS_PROFILE`, `AWS_REGION`) |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | any model id your provider serves |
| `EMBED_PROVIDER` (memory) | `local`: `all-MiniLM-L6-v2` via sentence-transformers, no account | `bedrock`: Amazon Titan Text Embeddings v2 (needs `boto3`) |
| `EMBED_MODEL` (memory) | `all-MiniLM-L6-v2` | any sentence-transformers model |
| `WANDB_API_KEY` (Weave demo) | none | free W&B account |

## How it works

```mermaid
flowchart LR
    subgraph memory["memory/: one layer per stage"]
        S0[0 stateless] --> S1[1 working<br/>scratchpad replayed each turn]
        S1 --> S2[2 episodic<br/>episodes.json + summaries]
        S2 --> S3[3 semantic<br/>embedded facts, top-k cosine]
        S3 --> S4[4 procedural<br/>tool index + workflow log]
    end
    LLM[shared/llm.py<br/>chat, embed, cosine] -.-> memory

    subgraph obs["observability/"]
        A[shared/agent.py<br/>plan, act, answer] --> P[Phoenix demo<br/>OpenInference instrumentor]
        A --> W[Weave demo<br/>weave.op + Evaluation]
    end
```

The memory stages follow the taxonomy in MongoDB's
[Agent Memory](https://www.mongodb.com/resources/basics/artificial-intelligence/agent-memory)
guide; [`memory/README.md`](memory/README.md) maps each stage to it.

## Decisions

- **JSON files and cosine search instead of a database.** Each stage stores memory
  as plain records in JSON and retrieves by embedding similarity, standing in for
  MongoDB collections and Atlas Vector Search. A real store would hide the
  encode, store and retrieve steps the project is meant to show.
- **All model plumbing in one module.** `memory/shared/llm.py` holds `chat()`,
  `embed()` and `cosine()`, with clients created on first use. Switching provider
  or embedder never touches a stage, and the tests can swap in a fake client.
- **Tracing added around the agent, not inside it.** `observability/shared/agent.py`
  has no tracing code; each demo wraps it. Its client is created on first call
  because an instrumentor that patches the SDK never sees a client built at import
  time.

## Testing

CI runs on every push and pull request, for each part separately: install the
Anthropic SDK in that part's pinned range, check both provider clients import,
compile every module, then run the offline unit tests. The tests replace the model
client with a fake and check text extraction from responses (thinking blocks
dropped), the request shape (system prompt, model id, no `temperature`), cosine
similarity, and the plan, act, answer loop including an unknown tool.

Last local run, from a fresh clone in a clean environment on Python 3.12:
memory 3 passed, observability 2 passed.

## Status

- The code was first run end to end against Claude on Bedrock's Converse API with
  Titan embeddings; the screenshots come from that version.
- The current Anthropic SDK version has been tested offline only. It has not been
  run against a live model, and the Phoenix UI and Weave upload have not been
  re-run with it.
- With `LLM_PROVIDER=bedrock`, whether `AnthropicInstrumentor` captures the Bedrock
  client's calls has not been checked.

## Limits and next steps

- A teaching demo: tiny in-memory stores, no retries or rate-limit handling.
- The planner asks for a JSON list and slices it out of the reply; a malformed
  reply raises. Native tool use would remove that parsing.
- Next: run both parts once against a live model, refresh the screenshots, and add
  tests that run each memory stage against a scripted fake client.

## Licence

MIT, see [LICENSE](LICENSE).
