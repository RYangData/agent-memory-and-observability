# Agent memory and observability

A personal project exploring two things every production LLM agent needs and
that are easy to hand-wave: **memory** (what the agent keeps between turns and
sessions, and how it finds it again) and **observability** (seeing what the agent
actually did, call by call). Both parts are small, plain Python, and use the same
toy domain, a coffee-subscription support agent, so the ideas stay in view rather
than the framework.

| Part | What it shows |
|---|---|
| [`memory/`](memory/) | Five stages that each add one memory type (none → working → episodic + summarisation → semantic/RAG → procedural: a tool index found by embedding search plus recorded workflows), each ending with what is still broken, which motivates the next stage. Follows the taxonomy in MongoDB's [Agent Memory](https://www.mongodb.com/resources/basics/artificial-intelligence/agent-memory) guide, with JSON files and cosine search standing in for a database. |
| [`observability/`](observability/) | One un-instrumented plan → act → answer agent, traced two ways: Arize Phoenix (local, OpenTelemetry auto-instrumentation) and W&B Weave (cloud, decorators plus a small Evaluation). |

![Phoenix trace tree from an earlier run](observability/screenshots/phoenix-trace-tree.png)

## Run it

Each part has its own `requirements.txt` (Phoenix currently pins `anthropic<2`,
so the parts don't share an environment):

```bash
cp .env.example .env    # fill in ANTHROPIC_API_KEY; the file is git-ignored
cd memory && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && ./run_all.sh
```

Then see [`memory/README.md`](memory/README.md) and
[`observability/README.md`](observability/README.md).

### Model and embedding access

| Setting | Default | Alternative |
|---|---|---|
| `LLM_PROVIDER` | `anthropic`: Anthropic API with `ANTHROPIC_API_KEY` | `bedrock`: Claude on Amazon Bedrock through the standard AWS credential chain (`AWS_PROFILE`, `AWS_REGION`) |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | any model id your provider serves |
| `EMBED_PROVIDER` (memory only) | `local`: `all-MiniLM-L6-v2` via sentence-transformers, no account | `bedrock`: Amazon Titan Text Embeddings v2 (needs `boto3`) |

## How it works: the decisions that matter

- **One memory idea per stage.** Every stage file is self-contained and prints a
  `>>> FIXED` line and a `>>> STILL BROKEN` line, so the reason for each layer is
  visible in the output, not just the code.
- **Plumbing in one place.** `memory/shared/llm.py` holds `chat()`, `embed()` and
  `cosine()`; swapping model provider or embedder never touches a stage.
- **Observability added around the agent, not inside it.** `observability/shared/agent.py`
  has no tracing code. The client is created lazily so an instrumentor that patches
  the SDK runs first.

## Tests

`memory/tests` and `observability/tests` run offline with a fake model client
(`python -m unittest discover -s tests` inside each part). They check text
extraction from responses, the request shape, cosine similarity, and the
plan → act → answer loop.

## Known limits

- The code was first written against Claude on Bedrock's Converse API and Titan
  embeddings, and was run end to end that way (the screenshots come from that
  version). It has since been moved to the Anthropic SDK with a local-embedding
  default; that version has been unit-tested offline and its local embedding search
  checked, but not yet run end to end against a live model.
- It is a teaching demo: tiny in-memory "databases", JSON parsing of a model-written
  plan, no retries or rate-limit handling.

## Licence

MIT, see [LICENSE](LICENSE).
