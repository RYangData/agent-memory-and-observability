"""Arize Phoenix demo — LOCAL, no account required.

Phoenix is an open-source LLM observability tool. It runs a local server and
collects OpenTelemetry traces. The OpenInference instrumentation auto-captures
every Anthropic SDK call the agent makes — no changes to the agent code itself.

What you get: a local UI at http://localhost:6006 showing a trace tree for each
agent run — the planning LLM call, the tool spans, and the final answer call,
each with latency, token counts, inputs and outputs.

Run:
    python demo.py               # launch UI + run agent (needs ANTHROPIC_API_KEY)
    python demo.py --headless    # run, send traces, exit

The two manual tool spans show how to enrich auto-instrumentation with your own
spans for non-LLM steps (the actual order lookup / pause).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import phoenix as px
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry import trace
from phoenix.otel import register

import shared.agent as agent


def main(headless=False):
    # 1. Start a local Phoenix server (collector + UI).
    session = px.launch_app()
    print(f"\n\033[36mPhoenix UI:\033[0m {session.url}")

    # 2. Register an OTEL tracer provider pointed at the local Phoenix collector.
    tracer_provider = register(project_name="coffee-agent", auto_instrument=False)

    # 3. Auto-instrument the Anthropic SDK: every messages.create() call becomes an LLM span.
    AnthropicInstrumentor().instrument(tracer_provider=tracer_provider)
    tracer = trace.get_tracer(__name__)

    # 4. Wrap the agent so its phases show as a parent span with child tool spans.
    def traced_run(question):
        with tracer.start_as_current_span("agent.run") as span:
            span.set_attribute("input.value", question)
            # planning + answering LLM calls auto-trace inside these:
            plan = agent._plan(question)
            with tracer.start_as_current_span("tools.execute") as tspan:
                tspan.set_attribute("plan", str(plan))
                observations = agent._act(plan)
                tspan.set_attribute("observations", str(observations))
            answer = agent._answer(question, observations)
            span.set_attribute("output.value", answer)
            return {"plan": plan, "observations": observations, "answer": answer}

    # 5. Run a few varied requests so the UI has interesting traces to explore.
    questions = [
        "Check order 1234 and pause it if it ships within a week.",
        "How much caffeine is in Decaf Midnight?",
        "What's the status of order 5678?",
    ]
    for q in questions:
        print(f"\n\033[36mUSER:\033[0m {q}")
        r = traced_run(q)
        print(f"\033[33mAGENT:\033[0m {r['answer'][:160]}...")

    # Flush spans to the collector.
    tracer_provider.force_flush()
    time.sleep(2)
    print(
        f"\n\033[32m>>> DONE:\033[0m 3 traces sent to Phoenix. Open {session.url} → "
        "project 'coffee-agent' to see the span tree (plan call → tool spans → "
        "answer call) with latency, tokens, and I/O."
    )

    if not headless:
        print("\nServer stays up while this process runs. Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv)
