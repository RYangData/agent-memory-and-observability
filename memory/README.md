# Building Agent Memory, One Layer at a Time

A runnable, incremental demonstration of agent memory, built on the taxonomy in
MongoDB's [Agent Memory](https://www.mongodb.com/resources/basics/artificial-intelligence/agent-memory)
guide. Each stage adds **one** memory capability, shows what the agent can now
do, and ends by demonstrating the next limitation — which the following stage
solves.

Every stage calls Claude through the Anthropic API by default, or Claude on
Amazon Bedrock if you set `LLM_PROVIDER=bedrock`. Embeddings come from a local
sentence-transformers model by default (no account needed), or from Amazon Titan
on Bedrock with `EMBED_PROVIDER=bedrock`. No MongoDB or other services are
required: persistence is plain JSON files standing in for MongoDB collections,
and vector search is embeddings + cosine similarity standing in for Atlas
Vector Search.

## The progression

| Stage | Memory type (MongoDB term) | New ability | Still can't… |
|-------|----------------------------|-------------|--------------|
| **0** | _none_ (stateless LLM) | answer one self-contained question | remember the previous turn |
| **1** | Working memory (short-term scratchpad) | within-session continuity | survive a restart; bounded context |
| **2** | Episodic memory (+ summarization) | continuity **across** sessions; long chats stay bounded | answer facts it was never told in chat |
| **3** | Semantic memory (knowledge base / RAG) | grounded answers from a fact store via vector search | run a multi-step task / pick its own tools |
| **4** | Procedural memory (toolbox + workflows) | discover tools by meaning, execute a plan, record the run | reuse past runs: the workflow log (`workflows.json`) is written but never read; no episodic or semantic memory of its own |

Each stage prints a green `>>> FIXED` line (what it solved) and a red
`>>> STILL BROKEN` line (the motivation for the next stage).

## Run it

```bash
cd memory
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...      # see ../.env.example for the other settings

./run_all.sh                      # all five stages in order (zsh)
python3 stage3_semantic/agent.py  # or a single stage
```

Stage 2 writes `stage2_episodic/episodes.json` and stage 4 writes
`stage4_procedural/workflows.json` as they run; both are ignored by git.

## Layout

```
shared/llm.py              chat(), embed(), cosine()  — the only model/embedding plumbing
stage0_stateless/          baseline: each call is independent
stage1_working/            scratchpad replayed each turn
stage2_episodic/           persisted to episodes.json + summarization
stage3_semantic/           embedded knowledge base, top-k vector retrieval
stage4_procedural/         embedding-indexed Toolbox + recorded WorkflowMemory
index.html                 visual walkthrough of the same progression
```

## How this maps to the MongoDB article

- **Data → Memory pipeline** (aggregate → encode → store → organize → retrieve):
  visible in stages 2–4, where raw turns are encoded (embeddings), stored (JSON),
  organized (recent vs. summary; tool index), and retrieved (vector search).
- **Memory unit** = the per-record dicts with content + timestamp + metadata.
- **Working / Episodic / Semantic / Procedural**: stages 1–4 respectively.
- **Summarization memory**: stage 2's `_maybe_summarize` (compress old turns).
- **Toolbox & Workflow memory code patterns**: stage 4 follows the article's
  `register_tool` (embed name+docstring+signature) and `workflow.add_step`
  structures directly.
