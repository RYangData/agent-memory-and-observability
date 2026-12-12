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

## Architecture

```mermaid
flowchart TD
    DEV([Developer at the terminal]):::human

    subgraph memory["memory/: five independent agents, one memory type each"]
        RUN["run_all.sh<br/>stages 0 to 4 in order"]:::code
        S0["stage0_stateless"]:::code
        S1["stage1_working"]:::code
        S2["stage2_episodic"]:::code
        S3["stage3_semantic"]:::code
        S4["stage4_procedural"]:::code
        H[("history list<br/>RAM, this run only")]:::store
        EP[("episodes.json<br/>summary + recent turns")]:::store
        KB[("KNOWLEDGE: 7 facts<br/>embedded at start")]:::store
        TB[("Toolbox index<br/>3 embedded tools")]:::store
        WF[("workflows.json<br/>written, never read")]:::store
    end

    LLM["shared/llm.py<br/>chat, embed, cosine"]:::code
    CLAUDE["Claude<br/>Anthropic API or Bedrock"]:::agent
    EMB["Embedder<br/>MiniLM local or Titan"]:::agent

    subgraph obs["observability/"]
        AG["shared/agent.py<br/>_plan, _act, _answer"]:::code
        PX["phoenix_demo<br/>AnthropicInstrumentor"]:::code
        WV["weave_demo<br/>weave.op + Evaluation"]:::code
        PXS[("Phoenix server<br/>local, port 6006")]:::store
        WB[("W&B Weave<br/>hosted project")]:::store
    end

    DEV --> RUN --> S0 & S1 & S2 & S3 & S4
    S1 <--> H
    S2 <--> EP
    S3 --> KB
    S4 --> TB
    S4 --> WF
    memory --> LLM
    LLM --> CLAUDE
    LLM --> EMB
    DEV --> PX & WV
    PX -- wraps --> AG
    WV -- wraps --> AG
    AG -- "_chat" --> CLAUDE
    PX -- OTEL spans --> PXS
    WV -- traces + scores --> WB

    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

The five memory stages are separate agents, not one agent growing a layer at a
time: each owns its own store, and stage 4 does not read stage 2's episodes or
stage 3's facts. Every model and embedding call in `memory/` goes through
`shared/llm.py`, so the provider is chosen in one place. In `observability/` the
agent has no tracing code; each demo wraps it from outside and sends what it sees
to its own backend.

The memory stages follow the taxonomy in MongoDB's
[Agent Memory](https://www.mongodb.com/resources/basics/artificial-intelligence/agent-memory)
guide; [`memory/README.md`](memory/README.md) maps each stage to it.

## Agent workflow

What happens to one message in each memory stage, and which memory layer is
read or written on the way:

```mermaid
flowchart TD
    U(["Customer message to<br/>agent.respond(user_msg)"]):::human --> ST{"Which stage<br/>is running?"}

    ST -- "0 stateless" --> C0["chat: this message only"]:::agent

    ST -- "1 working" --> W1["append user turn, chat(history),<br/>append reply"]:::agent
    H[("Working memory<br/>history, RAM")]:::store
    W1 <-. "read + write" .-> H

    ST -- "3 semantic" --> S1["_retrieve: embed query,<br/>cosine top k=3"]:::code
    KB[("Semantic memory<br/>KNOWLEDGE index")]:::store
    KB -. read .-> S1
    S1 --> C3["chat: facts + question;<br/>prompt says answer only from facts"]:::agent

    ST -- "2 episodic" --> E1["recent.append user turn"]:::code
    EP[("Episodic memory<br/>episodes.json")]:::store
    EP -. "read once by _load()" .-> E1
    E1 --> C2["chat: summary if any<br/>+ recent turns"]:::agent
    C2 --> E2{"len(recent) > 6<br/>SUMMARIZE_AFTER?"}
    E2 -- yes --> E3["_maybe_summarize: chat folds<br/>older turns into summary"]:::agent
    E2 -- no --> E4["_save()"]:::code
    E3 --> E4
    E4 -. write .-> EP

    ST -- "4 procedural" --> P1["toolbox.discover(goal, k=2)"]:::code
    TB[("Procedural memory<br/>Toolbox index")]:::store
    TB -. read .-> P1
    P1 --> P2["chat: JSON tool plan"]:::agent
    P2 --> P3{"Plan step left?"}
    P3 -- yes --> P4{"toolbox.call raises?<br/>e.g. unknown tool_id"}
    P4 -- no --> P5["add_step SUCCESS"]:::code
    P4 -- yes --> P6["add_step FAILURE"]:::code
    P5 & P6 --> P3
    P3 -- no --> P7["wf.store()"]:::code
    WF[("Procedural memory<br/>workflows.json")]:::store
    P7 -. append run .-> WF
    P7 --> C4["chat: report to customer"]:::agent

    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

Only stage 2 persists conversation across runs: it reads `episodes.json` once
when the agent is created and rewrites it after every reply, summarising once
more than six turns are held. Stages 3 and 4 use the same embed-and-rank search,
over facts in one case and over tool descriptions in the other; stage 4 shows the
planner only the top two of its three tools. There is no retry or loop limit: the
plan is run once, step by step, a failing tool call is recorded as `FAILURE` and
the run continues, and a plan that is not valid JSON raises. Whether to pause an
order is left to the model's plan; no code checks the shipping date. The
observability agent runs the same plan, act, answer shape (`run_agent`), with an
unknown tool returned as an error result instead of raising.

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
