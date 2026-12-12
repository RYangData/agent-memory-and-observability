"""Weights & Biases Weave demo — logs agent traces to W&B.

Weave is W&B's LLM-app tracing/eval product. You decorate functions with
@weave.op and every call is logged as a trace to your W&B project — inputs,
outputs, latency, token usage, and the nested call tree. It also supports
datasets + evaluations for scoring an agent across many inputs.

ONE-TIME SETUP (Weave logs to the W&B cloud, so it needs an account + key):

    1. Make a free account at https://wandb.ai  and copy your key from
       https://wandb.ai/authorize
    2. export WANDB_API_KEY=<your-key>      (or run:  wandb login)

Then run:

    ANTHROPIC_API_KEY=... WANDB_API_KEY=... python demo.py

It prints a wandb.ai URL for each trace and runs a small Weave Evaluation
(3 cases scored by a correctness function) so you see both tracing and evals.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import weave

import shared.agent as agent

PROJECT = "coffee-agent-weave"


# Decorate the agent phases as Weave ops. Each becomes a node in the trace tree.
plan = weave.op()(agent._plan)
act = weave.op()(agent._act)
answer = weave.op()(agent._answer)


@weave.op()
def run_agent(question: str) -> dict:
    """Top-level traced agent run: plan -> act -> answer."""
    p = plan(question)
    obs = act(p)
    ans = answer(question, obs)
    return {"plan": p, "observations": obs, "answer": ans}


# ── A tiny evaluation: score whether the answer mentions the expected fact ──
@weave.op()
def mentions_expected(expected: str, output: dict) -> dict:
    """Scorer: did the agent's answer contain the expected substring?"""
    ans = (output or {}).get("answer", "").lower()
    return {"correct": expected.lower() in ans}


def main():
    if not os.environ.get("WANDB_API_KEY"):
        print("\033[31mWANDB_API_KEY not set.\033[0m See the setup steps at the top "
              "of this file (free account → export WANDB_API_KEY=...), then re-run.")
        return

    weave.init(PROJECT)  # prints the project URL

    # 1. Tracing: a few runs, each logged as a trace you can open in the UI.
    questions = [
        "Check order 1234 and pause it if it ships within a week.",
        "How much caffeine is in Decaf Midnight?",
        "What's the status of order 5678?",
    ]
    for q in questions:
        print(f"\n\033[36mUSER:\033[0m {q}")
        r = run_agent(q)
        print(f"\033[33mAGENT:\033[0m {r['answer'][:150]}...")

    # 2. Evaluation: score the agent across a dataset (the W&B Evaluations view).
    dataset = [
        {"question": "How much caffeine is in Decaf Midnight?", "expected": "3 mg"},
        {"question": "What's the status of order 5678?", "expected": "delivered"},
        {"question": "Check order 1234 and pause it if it ships within a week.",
         "expected": "paused"},
    ]
    evaluation = weave.Evaluation(
        dataset=[{"question": d["question"], "expected": d["expected"]} for d in dataset],
        scorers=[mentions_expected],
    )
    import asyncio
    summary = asyncio.run(evaluation.evaluate(run_agent))
    print(f"\n\033[32m>>> EVAL SUMMARY:\033[0m {summary}")
    print("\033[32m>>> DONE:\033[0m open the printed wandb.ai project URL to see traces "
          "(plan→act→answer tree) and the Evaluation scores.")


if __name__ == "__main__":
    main()
