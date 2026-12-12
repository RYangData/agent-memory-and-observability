# Agent observability: Weave and Phoenix

Two runnable demos that instrument the **same** tool-using agent with two common
LLM observability tools, W&B Weave and Arize Phoenix.

The agent (`shared/agent.py`) is a coffee-subscription support bot with a
`plan → act → answer` loop over three tools. It contains **no tracing code**:
each demo adds observability *around* it, so you instrument an existing agent
without rewriting it.

It calls Claude through the Anthropic API by default, or Claude on Amazon Bedrock
with `LLM_PROVIDER=bedrock` (standard AWS credential chain, `AWS_REGION` required).

## The two tools compared

| | **Arize Phoenix** | **W&B Weave** |
|---|---|---|
| Where traces go | **local** server (`localhost:6006`) | **W&B cloud** (`wandb.ai`) |
| Account needed | none | free W&B account + API key |
| How it instruments | OpenTelemetry + OpenInference **auto-instrumentation** of the Anthropic SDK | `@weave.op` **decorators** on your functions |
| Best for | local debugging, self-hosting, the OTEL standard | hosted dashboards, team sharing, built-in Evaluations |

They complement each other: Phoenix for fast local iteration, Weave when you want
a shared hosted record and systematic evals.

## Screenshots

These were taken with an earlier version of this code that called Claude Sonnet
4.5 through Bedrock's Converse API, which is why the LLM spans are named
`bedrock.converse`. The current code uses the Anthropic SDK, so the span names
will differ; the structure of the traces is the same.

- `screenshots/phoenix-traces-list.png`: 3 `agent.run` traces in the local Phoenix UI
- `screenshots/phoenix-trace-tree.png`: the nested span tree (`agent.run → LLM call → tools.execute → LLM call`)
- `screenshots/weave-traces.png`: the Weave Calls view (3 runs + 1 Evaluation)
- `screenshots/weave-call-tree.png`: the `run_agent → plan → act → answer` call tree
- `screenshots/weave-evaluations.png`: the 3-case Evaluation from that run

![Phoenix trace tree](screenshots/phoenix-trace-tree.png)

**A gotcha worth knowing:** an instrumentor that patches client creation never sees
a client built at import time. The shared agent creates its client lazily
(`_client()`), on the first call, after `instrument()` has run.

## Setup

```bash
cd observability
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
export ANTHROPIC_API_KEY=...       # see ../.env.example for the other settings
```

## Run: Phoenix (local, no account)

```bash
.venv/bin/python phoenix_demo/demo.py
# opens http://localhost:6006 ; project 'coffee-agent'
# each run is a span tree: plan LLM call → tools.execute → answer LLM call,
# with latency, token counts and full I/O on every span.
```

`--headless` runs the agent and sends traces without holding the server open.

## Run: Weave (W&B cloud)

```bash
# one-time: free account at https://wandb.ai, key from https://wandb.ai/authorize
export WANDB_API_KEY=<your-key>
.venv/bin/python weave_demo/demo.py
# prints a wandb.ai project URL: traces (plan→act→answer tree) + a Weave
# Evaluation scoring 3 cases with a substring-match scorer
```

## What each demo shows

- **Phoenix**: auto-instrumentation. `AnthropicInstrumentor().instrument()` turns
  every `messages.create()` call into an LLM span; you add your own spans
  (`tracer.start_as_current_span`) only for non-LLM steps like tool execution.
- **Weave**: explicit ops + evals. `@weave.op` logs inputs, outputs and latency per
  function and nests the call tree; `weave.Evaluation` scores the agent across a
  dataset with a scorer function, the start of regression-testing an agent.

## Known limits

- The current Anthropic-SDK version has not been run end to end against a live
  model; the unit tests in `tests/` exercise the plan/act/answer loop with a
  fake client. See the repository README.
- With `LLM_PROVIDER=bedrock`, whether `AnthropicInstrumentor` also captures the
  Bedrock client's calls has not been checked.
- The planner asks for a JSON list and slices it out of the reply; a malformed
  reply raises. Fine for a demo, not for production.

## Files

```
shared/agent.py        the un-instrumented agent (plan/act/answer + 3 tools)
phoenix_demo/demo.py   local OTEL tracing via OpenInference
weave_demo/demo.py     W&B cloud tracing + a small Evaluation
requirements.txt       dependencies
index.html             side-by-side visual overview
```
