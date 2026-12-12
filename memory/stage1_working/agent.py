"""STAGE 1 — Working memory (short-term: the "scratchpad").

MongoDB: working memory is the agent's scratchpad — the chat history held in the
context window for the duration of a session. We accumulate every turn and
replay the whole transcript on each call.

NEW ABILITY:  within-conversation continuity. The agent now remembers Dana and
              her allergy across turns of the SAME session.

STILL CAN'T:  (a) remember anything after the session ends (the list is in RAM);
              (b) cope with a very long chat — the transcript grows unbounded and
              eventually overflows the context window. Stage 2 fixes persistence
              and adds summarization for long histories.

Run:  python agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.llm import chat

SYSTEM = "You are a helpful assistant for a coffee subscription service."


class WorkingMemoryAgent:
    """Keeps the running transcript in memory and replays it every turn."""

    def __init__(self):
        self.history = []  # the scratchpad: [{role, content}, ...]

    def respond(self, user_msg):
        self.history.append({"role": "user", "content": user_msg})
        reply = chat(self.history, system=SYSTEM)
        self.history.append({"role": "assistant", "content": reply})
        return reply


if __name__ == "__main__":
    agent = WorkingMemoryAgent()
    turns = [
        "Hi, my name is Dana and I'm allergic to hazelnut.",
        "What blends would you recommend for me?",
    ]
    for t in turns:
        print(f"\n\033[36mUSER:\033[0m {t}")
        print(f"\033[33mAGENT:\033[0m {agent.respond(t)}")

    print(
        f"\n\033[32m>>> FIXED:\033[0m Turn 2 now uses the {len(agent.history)}-message "
        "scratchpad, so the agent recalls Dana + the hazelnut allergy and avoids "
        "nutty blends.\n"
        "\033[31m>>> STILL BROKEN:\033[0m start the script again and the agent has "
        "forgotten Dana entirely — the scratchpad lives only in RAM for this "
        "session. Stage 2 (episodic memory) persists it."
    )
