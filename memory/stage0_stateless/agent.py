"""STAGE 0 — Stateless agent (the baseline problem).

MongoDB's framing: "LLM applications are fundamentally stateless." Each call to
the model is independent. The agent here sends ONLY the current user message —
nothing from earlier turns.

WHAT IT CAN DO:  answer a single self-contained question.
WHAT IT CAN'T DO: remember anything you said one turn ago. No continuity.

Run:  python agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.llm import chat

SYSTEM = "You are a helpful assistant for a coffee subscription service."


class StatelessAgent:
    """Sends each message to the model in isolation. No history kept."""

    def respond(self, user_msg):
        # The whole conversation the model ever sees is this one message.
        return chat([{"role": "user", "content": user_msg}], system=SYSTEM)


if __name__ == "__main__":
    agent = StatelessAgent()
    turns = [
        "Hi, my name is Dana and I'm allergic to hazelnut.",
        "What blends would you recommend for me?",
    ]
    for t in turns:
        print(f"\n\033[36mUSER:\033[0m {t}")
        print(f"\033[33mAGENT:\033[0m {agent.respond(t)}")

    print(
        "\n\033[31m>>> PROBLEM:\033[0m On turn 2 the agent has no idea who 'me' is "
        "or that Dana said she's allergic to hazelnut — each call is independent.\n"
        "    Stage 1 (working memory) fixes within-conversation continuity."
    )
