"""STAGE 4 — Procedural memory (long-term: toolbox + recorded workflows).

MongoDB: procedural memory is learned skills/routines — "how to do things."
Two forms appear here, mirroring the article's code patterns:
  - Toolbox memory: tools are REGISTERED with an embedding built from
    name + docstring + signature, then DISCOVERED by semantic search at run
    time (so the agent picks the right tool instead of being told which one).
  - Workflow memory: each executed step is recorded as a memory unit
    (tool id, arguments, result, timestamp, error) and the whole run is stored
    for future reuse/learning.

NEW ABILITY:  the agent completes a multi-step task — discover the right tools
              for the request, execute them in order, and record the workflow.

This is the capstone: it also reuses Stage 3's idea (semantic retrieval) applied
to *tools* instead of *facts*, showing how the memory types compose.

Run:  python agent.py
"""

import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.llm import chat, embed, cosine

WORKFLOW_STORE = Path(__file__).parent / "workflows.json"


# ── fake backend the tools act on ────────────────────────────────────
_ORDERS = {
    "1234": {"status": "processing", "ships_in_days": 3, "paused": False},
    "5678": {"status": "delivered", "ships_in_days": None, "paused": False},
}


class Toolbox:
    """Registers callables as embedding-indexed, semantically discoverable tools.

    Mirrors MongoDB's Toolbox pattern: embedding built from name + docstring +
    signature; retrieval returns the tool subset relevant to a query.
    """

    def __init__(self):
        self._tools = {}   # id -> callable
        self._index = []   # [(id, name, doc, embedding)]

    def register(self, func):
        doc = (func.__doc__ or "").strip()
        sig = str(inspect.signature(func))
        tool_id = func.__name__
        emb = embed(f"{func.__name__} {doc} {sig}")
        self._tools[tool_id] = func
        self._index.append((tool_id, func.__name__, doc, emb))
        return func

    def discover(self, query, k=2):
        """Semantic retrieval of the most relevant tools for a query."""
        q = embed(query)
        ranked = sorted(self._index, key=lambda t: cosine(q, t[3]), reverse=True)
        return [(tid, name, doc) for tid, name, doc, _ in ranked[:k]]

    def call(self, tool_id, **kwargs):
        return self._tools[tool_id](**kwargs)


toolbox = Toolbox()


@toolbox.register
def get_order_status(order_id: str):
    """Look up the current status and shipping window of a customer order."""
    o = _ORDERS.get(order_id)
    return o or {"error": "order not found"}


@toolbox.register
def pause_order(order_id: str):
    """Pause an order so it will not ship on its next scheduled date."""
    if order_id in _ORDERS:
        _ORDERS[order_id]["paused"] = True
        return {"order_id": order_id, "paused": True}
    return {"error": "order not found"}


@toolbox.register
def recommend_blend(roast: str):
    """Recommend a coffee blend for a given roast preference (light/medium/dark)."""
    return {"recommendation": f"Espresso Forte ({roast} roast)"}


class WorkflowMemory:
    """Records each executed step as a memory unit and persists the run."""

    def __init__(self, goal):
        self.goal = goal
        self.steps = []

    def add_step(self, tool_id, args, result, error=None):
        self.steps.append({
            "step": len(self.steps) + 1,
            "tool_id": tool_id,
            "arguments": args,
            "result": result,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": error,
            "outcome": "FAILURE" if error else "SUCCESS",
        })

    def store(self):
        runs = []
        if WORKFLOW_STORE.exists():
            runs = json.loads(WORKFLOW_STORE.read_text())
        runs.append({"goal": self.goal, "steps": self.steps,
                     "embedding_note": "in MongoDB this row carries a vector for reuse"})
        WORKFLOW_STORE.write_text(json.dumps(runs, indent=2))


class ProceduralAgent:
    """Discovers tools by meaning, plans an order, executes, and records the run."""

    def respond(self, goal):
        wf = WorkflowMemory(goal)

        # 1. Toolbox memory: discover relevant tools by semantic search.
        tools = toolbox.discover(goal, k=2)
        tool_menu = "\n".join(f"- {tid}({inspect.signature(toolbox._tools[tid])}): {doc}"
                              for tid, _, doc in tools)

        # 2. Ask the model to produce a concrete tool plan as JSON.
        plan_raw = chat(
            [{"role": "user", "content":
              f"Goal: {goal}\n\nAvailable tools:\n{tool_menu}\n\n"
              "Return ONLY a JSON list of steps to achieve the goal, each like "
              '{\"tool_id\": \"...\", \"arguments\": {...}}. Use order id 1234 if '
              "an order is referenced. No prose."}],
            system="You are a planner that emits strict JSON tool plans.",
        )
        plan = json.loads(plan_raw[plan_raw.find("["): plan_raw.rfind("]") + 1])

        # 3. Execute each step; record it to workflow memory.
        results = []
        for step in plan:
            tid, args = step["tool_id"], step.get("arguments", {})
            try:
                res = toolbox.call(tid, **args)
                wf.add_step(tid, args, res)
                results.append((tid, args, res))
            except Exception as e:  # noqa: BLE001
                wf.add_step(tid, args, None, error=str(e))
        wf.store()

        # 4. Summarize what was done for the user.
        summary = chat(
            [{"role": "user", "content":
              f"Goal: {goal}\nExecuted steps + results: {json.dumps(results)}\n\n"
              "Tell the customer plainly what you did and the outcome."}],
            system="You report completed actions to a customer.",
        )
        return summary, wf.steps


if __name__ == "__main__":
    WORKFLOW_STORE.unlink(missing_ok=True)
    agent = ProceduralAgent()
    goal = "Check order #1234's status and pause it if it ships within a week."
    print(f"\033[36mGOAL:\033[0m {goal}")
    summary, steps = agent.respond(goal)
    print("\n\033[2mrecorded workflow steps:\033[0m")
    for s in steps:
        print(f"  \033[2m{s['step']}. {s['tool_id']}({s['arguments']}) -> "
              f"{s['outcome']}\033[0m")
    print(f"\n\033[33mAGENT:\033[0m {summary}")
    print(
        "\n\033[32m>>> FIXED:\033[0m The agent DISCOVERED the right tools by meaning "
        "(no hard-coded routing), executed a multi-step plan, and recorded the run "
        "to workflows.json for reuse.\n"
        "\033[1m>>> FULL STACK:\033[0m working + episodic + semantic + procedural "
        "memory together turn a stateless LLM into a reliable, persistent agent."
    )
