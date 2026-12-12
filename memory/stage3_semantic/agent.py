"""STAGE 3 — Semantic memory (long-term: a retrievable knowledge base / RAG).

MongoDB: semantic memory is organized world-knowledge — facts and concepts
independent of any specific event. Its most common implementation is a RAG
system: documents are embedded into vectors and retrieved by semantic
similarity. (Episodic = what *happened*; semantic = what is *true*.)

We embed a small product catalog (local sentence-transformers by default, or
Amazon Titan on Bedrock), then on each question embed the
query, rank facts by cosine similarity (the same vector search MongoDB Atlas
provides), and feed the top matches to the model.

NEW ABILITY:  the agent answers factual catalog/policy questions it was never
              told in conversation, grounded in retrieved facts (no guessing).

STILL CAN'T:  reliably perform a multi-step procedure (look up an order, check a
              policy, then act) — it has facts but no learned *workflow*. It also
              has to be told which tool to use. Stage 4 (procedural memory) adds
              a discoverable toolbox + recorded workflows.

Run:  python agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.llm import chat, embed, cosine

SYSTEM = (
    "You are a coffee subscription assistant. Answer ONLY from the provided "
    "facts. If the facts don't cover it, say you don't have that information."
)

# The "knowledge base" — verified product facts (MongoDB's semantic-memory form).
KNOWLEDGE = [
    "Decaf Midnight is a dark roast with 3 mg caffeine per 8 oz cup; Swiss-water processed.",
    "Sunrise Light is a light roast with 95 mg caffeine per 8 oz cup; bright citrus notes.",
    "Espresso Forte is a dark roast optimized for espresso; 64 mg caffeine per shot.",
    "All blends are processed in a facility that also handles tree nuts including hazelnut.",
    "Subscriptions ship every 2 or 4 weeks; you can pause or skip any delivery free of charge.",
    "Returns: unopened bags can be returned within 30 days for a full refund.",
    "The Origins single-origin line rotates monthly and is never flavored.",
]


class SemanticMemoryAgent:
    """Embeds a knowledge base once; retrieves top-k facts per query (vector search)."""

    def __init__(self, k=3):
        self.k = k
        # Pre-compute embeddings for every fact — this is the vector index.
        self.index = [(fact, embed(fact)) for fact in KNOWLEDGE]

    def _retrieve(self, query):
        q = embed(query)
        ranked = sorted(self.index, key=lambda kv: cosine(q, kv[1]), reverse=True)
        return [fact for fact, _ in ranked[: self.k]]

    def respond(self, user_msg):
        facts = self._retrieve(user_msg)
        context = "Facts you may use:\n" + "\n".join(f"- {f}" for f in facts)
        reply = chat(
            [{"role": "user", "content": f"{context}\n\nQuestion: {user_msg}"}],
            system=SYSTEM,
        )
        return reply, facts


if __name__ == "__main__":
    agent = SemanticMemoryAgent()
    questions = [
        "How much caffeine is in your Decaf Midnight blend?",
        "I have a hazelnut allergy — are your coffees safe?",
        "Can I skip a delivery if I'm on holiday?",
    ]
    for q in questions:
        reply, facts = agent.respond(q)
        print(f"\n\033[36mUSER:\033[0m {q}")
        print(f"\033[2mretrieved: {facts[0][:60]}...\033[0m")
        print(f"\033[33mAGENT:\033[0m {reply}")

    print(
        "\n\033[32m>>> FIXED:\033[0m The agent answered catalog/policy questions it "
        "was never told in chat — vector search pulled the right facts from the "
        "knowledge base (and surfaced the tree-nut cross-contamination warning).\n"
        "\033[31m>>> STILL BROKEN:\033[0m ask it to 'check order #1234's status and "
        "pause it if it ships this week' and it can describe the steps but can't "
        "discover/execute the right tools. Stage 4 (procedural memory) adds that."
    )
