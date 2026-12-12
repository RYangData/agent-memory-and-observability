"""A small tool-using agent that both observability demos instrument.

It's a coffee-subscription support agent with a few tools and a multi-step
plan→act→answer loop — enough structure that a trace actually shows something
interesting (nested spans: planning call, each tool call, final answer call).

The agent itself has NO tracing code. Each demo wraps it differently:
  - weave_demo/   decorates with @weave.op  (logs to W&B Weave cloud)
  - phoenix_demo/ auto-instruments the Anthropic SDK via OpenInference (local OTEL)

This separation is the point: observability should be added AROUND your agent,
not baked into it.
"""

import inspect
import json
import os

# Model access, configurable by environment variables:
#   LLM_PROVIDER=anthropic (default)  Anthropic API, needs ANTHROPIC_API_KEY
#   LLM_PROVIDER=bedrock              Claude on Amazon Bedrock via the standard AWS
#                                     credential chain; AWS_REGION is required
#   CLAUDE_MODEL                      overrides the model id
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").lower()
CHAT_MODEL = os.environ.get(
    "CLAUDE_MODEL",
    "anthropic.claude-sonnet-5-5" if LLM_PROVIDER == "bedrock" else "claude-sonnet-5-5",
)

# Created lazily, on the first call, so an observability tool can instrument the
# SDK BEFORE the client exists (see the Phoenix demo).
_llm = None


def _client():
    global _llm
    if _llm is None:
        if LLM_PROVIDER == "bedrock":
            from anthropic import AnthropicBedrockMantle

            _llm = AnthropicBedrockMantle(aws_region=os.environ["AWS_REGION"])
        else:
            from anthropic import Anthropic

            _llm = Anthropic()
    return _llm


# ── fake backend the tools act on ────────────────────────────────────
_ORDERS = {
    "1234": {"status": "processing", "ships_in_days": 3, "paused": False},
    "5678": {"status": "delivered", "ships_in_days": None, "paused": False},
}
_CATALOG = {
    "decaf midnight": "dark roast, 3 mg caffeine/cup, Swiss-water processed",
    "espresso forte": "dark roast for espresso, 64 mg caffeine/shot",
    "sunrise light": "light roast, 95 mg caffeine/cup, citrus notes",
}


def get_order_status(order_id: str) -> dict:
    """Look up a customer order's status and shipping window."""
    return _ORDERS.get(order_id, {"error": "order not found"})


def pause_order(order_id: str) -> dict:
    """Pause an order so it won't ship on its next scheduled date."""
    if order_id in _ORDERS:
        _ORDERS[order_id]["paused"] = True
        return {"order_id": order_id, "paused": True}
    return {"error": "order not found"}


def lookup_blend(name: str) -> dict:
    """Look up facts about a coffee blend by name."""
    info = _CATALOG.get(name.lower())
    return {"blend": name, "info": info} if info else {"error": "unknown blend"}


TOOLS = {"get_order_status": get_order_status,
         "pause_order": pause_order,
         "lookup_blend": lookup_blend}

TOOL_DOCS = "\n".join(f"- {n}{inspect.signature(f)}: {f.__doc__}"
                      for n, f in TOOLS.items())

SYSTEM = "You are a helpful coffee subscription support agent."


def _chat(prompt, system=SYSTEM, max_tokens=2048):
    """One Claude call. Returns the assistant text."""
    resp = _client().messages.create(
        model=CHAT_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def _plan(question):
    """Ask the model for a JSON tool plan."""
    raw = _chat(
        f"User request: {question}\n\nAvailable tools:\n{TOOL_DOCS}\n\n"
        "Return ONLY a JSON list of steps like "
        '[{"tool":"name","args":{...}}]. Use order id 1234 if an order is '
        "referenced but no id is given. No prose.",
        system="You are a planner that emits strict JSON tool plans.",
    )
    return json.loads(raw[raw.find("["): raw.rfind("]") + 1])


def _act(plan):
    """Execute each planned tool call; return list of (tool, args, result)."""
    out = []
    for step in plan:
        tool, args = step["tool"], step.get("args", {})
        result = TOOLS[tool](**args) if tool in TOOLS else {"error": "no such tool"}
        out.append({"tool": tool, "args": args, "result": result})
    return out


def _answer(question, observations):
    """Final natural-language answer grounded in the tool results."""
    return _chat(
        f"User request: {question}\nTool results: {json.dumps(observations)}\n\n"
        "Reply to the customer plainly, stating what you did and the outcome."
    )


def run_agent(question):
    """Full plan -> act -> answer loop. Returns a dict (handy for tracing)."""
    plan = _plan(question)
    observations = _act(plan)
    answer = _answer(question, observations)
    return {"question": question, "plan": plan,
            "observations": observations, "answer": answer}
