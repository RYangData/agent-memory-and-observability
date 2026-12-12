#!/bin/zsh
# Run every stage in order, so you can watch capability accrue one memory type
# at a time. Needs ANTHROPIC_API_KEY (or LLM_PROVIDER=bedrock with AWS
# credentials); see shared/llm.py for every setting.
#
#   ./run_all.sh
set -e
HERE="${0:A:h}"

banner() { print -P "\n%F{cyan}════════════════════════════════════════════════════════%f"; print -P "%B$1%b"; print -P "%F{cyan}════════════════════════════════════════════════════════%f"; }

banner "STAGE 0 — Stateless (the problem)"
python3 "$HERE/stage0_stateless/agent.py"

banner "STAGE 1 — Working memory (within-session continuity)"
python3 "$HERE/stage1_working/agent.py"

banner "STAGE 2 — Episodic memory (persistence across sessions)"
python3 "$HERE/stage2_episodic/agent.py" --reset >/dev/null
python3 "$HERE/stage2_episodic/agent.py"
python3 "$HERE/stage2_episodic/agent.py" --recall

banner "STAGE 3 — Semantic memory (retrievable knowledge base / RAG)"
python3 "$HERE/stage3_semantic/agent.py"

banner "STAGE 4 — Procedural memory (toolbox + workflows)"
python3 "$HERE/stage4_procedural/agent.py"

banner "DONE — full memory stack demonstrated"
