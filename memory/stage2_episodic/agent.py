"""STAGE 2 — Episodic memory (long-term: persisted events + summarization).

MongoDB: episodic memory is the record of specific past interactions, stored
with metadata. Two sub-forms appear here:
  - Conversational memory: full turn-by-turn transcript, persisted to disk.
  - Summarization memory: when the transcript grows past a threshold, compress
    older turns into a running summary so the context stays bounded.

We persist to a JSON file (`episodes.json`) to stand in for MongoDB. The shape
of each stored record — role, text, timestamp — is exactly the "memory unit"
MongoDB describes (content + temporal metadata).

NEW ABILITY:  continuity ACROSS sessions. Quit, re-run, and the agent still
              knows Dana. Long chats no longer overflow — old turns get summarized.

STILL CAN'T:  answer factual questions about the product catalog / policies it
              was never told in conversation. It only knows what *happened*, not
              a body of *knowledge*. Stage 3 (semantic memory) adds that.

Run:  python agent.py            # first run: Dana introduces herself
      python agent.py --recall   # second run: new session, agent recalls her
      python agent.py --reset     # wipe stored episodes
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.llm import chat

SYSTEM = "You are a helpful assistant for a coffee subscription service."
STORE = Path(__file__).parent / "episodes.json"
SUMMARIZE_AFTER = 6  # turns kept verbatim before older ones get compressed


class EpisodicAgent:
    """Persists conversational episodes; summarizes when history grows long."""

    def __init__(self):
        self.summary = ""        # compressed memory of older turns
        self.recent = []         # recent verbatim turns [{role, content, ts}]
        self._load()

    # ── persistence (stands in for a MongoDB collection) ──────────────
    def _load(self):
        if STORE.exists():
            data = json.loads(STORE.read_text())
            self.summary = data.get("summary", "")
            self.recent = data.get("recent", [])

    def _save(self):
        STORE.write_text(
            json.dumps({"summary": self.summary, "recent": self.recent}, indent=2)
        )

    # ── summarization memory: compress old turns to stay bounded ──────
    def _maybe_summarize(self):
        if len(self.recent) <= SUMMARIZE_AFTER:
            return
        old, self.recent = self.recent[:-SUMMARIZE_AFTER], self.recent[-SUMMARIZE_AFTER:]
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        self.summary = chat(
            [{"role": "user", "content":
              f"Existing summary:\n{self.summary or '(none)'}\n\n"
              f"New turns to fold in:\n{transcript}\n\n"
              "Return an updated, concise summary capturing durable facts about "
              "the customer (name, allergies, preferences, decisions)."}],
            system="You compress conversation history into a durable summary.",
        )

    def respond(self, user_msg):
        now = datetime.now(timezone.utc).isoformat()
        self.recent.append({"role": "user", "content": user_msg, "ts": now})

        # Build context = durable summary + recent verbatim turns.
        msgs = []
        if self.summary:
            msgs.append({"role": "user",
                         "content": f"[Memory of earlier sessions] {self.summary}"})
            msgs.append({"role": "assistant", "content": "Understood, I remember."})
        msgs += [{"role": m["role"], "content": m["content"]} for m in self.recent]

        reply = chat(msgs, system=SYSTEM)
        self.recent.append({"role": "assistant", "content": reply,
                            "ts": datetime.now(timezone.utc).isoformat()})
        self._maybe_summarize()
        self._save()
        return reply


if __name__ == "__main__":
    if "--reset" in sys.argv:
        STORE.unlink(missing_ok=True)
        print("Episodes wiped.")
        sys.exit()

    agent = EpisodicAgent()

    if "--recall" in sys.argv:
        # Simulate a brand-new session days later.
        q = "Hi again! Can you remind me what you know about my preferences?"
        print(f"\033[36mUSER (new session):\033[0m {q}")
        print(f"\033[33mAGENT:\033[0m {agent.respond(q)}")
        print(
            "\n\033[32m>>> FIXED:\033[0m The agent recalled Dana across a separate "
            "session — episodes were loaded from disk (episodes.json).\n"
            "\033[31m>>> STILL BROKEN:\033[0m ask it 'what's the caffeine content of "
            "your Decaf Midnight blend?' and it has no catalog knowledge to draw on. "
            "Stage 3 (semantic memory) adds a retrievable knowledge base."
        )
    else:
        for t in ["Hi, I'm Dana and I'm allergic to hazelnut.",
                  "I love dark roasts and drink it as espresso."]:
            print(f"\n\033[36mUSER:\033[0m {t}")
            print(f"\033[33mAGENT:\033[0m {agent.respond(t)}")
        print(
            "\n\033[32m>>> STORED:\033[0m Conversation persisted to episodes.json. "
            "Now run  \033[1mpython agent.py --recall\033[0m  to see a fresh session "
            "remember Dana."
        )
