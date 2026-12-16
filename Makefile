# Endpoints default to the kind cluster's NodePorts (scripts/kind_up.sh).
export LARGE_BASE_URL ?= http://localhost:8001/v1
export SMALL_BASE_URL ?= http://localhost:8002/v1
export JUDGE_BASE_URL ?= $(LARGE_BASE_URL)
export JUDGE_MODEL ?= tinyllama-1.1b-chat
JUDGE_TAG ?= $(shell python3 -c "import json;print(json.load(open('config/judge.json'))['tag'])")
JUDGE_VERSION ?= $(shell python3 -c "import json;print(json.load(open('config/judge.json'))['version'])")

.PHONY: setup index golden test eval eval-offline retrieval answers judge gate label kind-up bench routing

setup:
	uv sync --locked

artifacts/faiss.index: data/pages.jsonl src/agenteval/chunking.py
	uv run python scripts/build_index.py

index: artifacts/faiss.index

golden:
	uv run python scripts/build_golden.py

test:
	uv run pytest -q

retrieval: index
	uv run python scripts/eval_retrieval.py

# Full gate: retrieval eval, fresh answers from the served models, the judge
# over those answers, then the thresholds. Needs the vLLM endpoints up.
eval: retrieval answers judge gate

# What CI runs: everything that does not need a live LLM.
eval-offline: retrieval
	uv run python scripts/gate.py --offline

answers: index
	uv run python scripts/generate_answers.py

judge:
	uv run python scripts/run_judge.py --tag $(JUDGE_TAG) --versions $(JUDGE_VERSION)

gate:
	uv run python scripts/gate.py

label:
	uv run python label.py

kind-up:
	scripts/kind_up.sh

bench:
	uv run python scripts/bench_serving.py --grid --deployment vllm-large --max-num-seqs 4 16 32 --kv-cache-gb 1 2

routing:
	uv run python scripts/derive_pricing.py
	uv run python scripts/measure_routing.py
