# LLM Agent Eval Pipeline and Serving

> Rebuilt from scratch in 2026. The original 2023 code for this project was not preserved, so everything here is new code written to do what the project did: a hand-labeled golden set with an LLM judge tuned against those labels, an eval gate in CI, hybrid retrieval, and a LLaMA model served with vLLM on Kubernetes behind FastAPI with routing to a smaller model.

The agent answers questions about the [Nextcloud user manual](https://docs.nextcloud.com/server/stable/user_manual/en/) (CC BY 3.0, Nextcloud GmbH and contributors). The corpus, the chunking and the 52 questions come from my CustomerSupportApp repo.

Every number below comes from a file in `results/` that the code in this repo wrote. Where something has only been smoke-tested or not run at all, it says so.

## What's here

| Piece | Where |
|---|---|
| Chunking (Sphinx section tree, 220-word pieces, 40-word overlap) | `src/agenteval/chunking.py` |
| BM25, FAISS (bge-small), RRF fusion, cross-encoder rerank (MiniLM) | `src/agenteval/retrieval.py` |
| Golden set: 52 questions, reference answers, gold chunk + section ids | `golden/golden_set.jsonl` (built from `golden/questions_source.jsonl` by `scripts/build_golden.py`) |
| Labeling CLI | `label.py` |
| LLM judge, prompt-versioned | `judge/prompts/v1.txt`, `v2.txt`, `v3.txt`, `src/agenteval/judge.py` |
| Judge agreement (accuracy, Cohen's kappa, confusion matrix) | `scripts/run_judge.py` -> `results/judge_agreement.json` |
| Eval gate | `config/thresholds.json`, `scripts/gate.py`, `make eval` |
| Tests (35, offline, LLM mocked) | `tests/` |
| CI | `.github/workflows/ci.yml` |
| FastAPI service (`/ask`, `/health`, `/metrics`), LangChain chain | `src/agenteval/api.py`, `src/agenteval/rag.py` |
| Router (simple questions to the small model) | `src/agenteval/router.py` |
| Cost accounting + routed vs always-large comparison | `src/agenteval/cost.py`, `scripts/derive_pricing.py`, `scripts/measure_routing.py` |
| vLLM + API on Kubernetes (kind locally, GPU overlay) | `deploy/k8s/`, `deploy/kind/`, `deploy/docker/Dockerfile.api`, `scripts/kind_up.sh` |
| Serving benchmark (concurrent load, grid over max-num-seqs and KV cache) | `scripts/bench_serving.py` -> `results/serving_benchmark.json` |

Models (both are LLaMA architecture, `LlamaForCausalLM`):
- large: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- small: `HuggingFaceTB/SmolLM2-360M-Instruct`

## How it fits together

```
client -> FastAPI /ask (agent-api Deployment)
            | hybrid retrieval in-process: BM25 top 50 + FAISS top 50 -> RRF -> MiniLM rerank top 20 -> 3 chunks
            | router: short single question + no troubleshooting cue + confident rerank score -> small, else large
            | LangChain: ChatPromptTemplate | ChatOpenAI(base_url = vLLM service)
            v
     vllm-large Service (TinyLlama 1.1B)      vllm-small Service (SmolLM2 360M)
     vLLM OpenAI-compatible server, args from the vllm-*-config ConfigMaps
```

### Retrieval
- 457 chunks from 86 manual pages (about 92 words each), embedded with `BAAI/bge-small-en-v1.5` into a FAISS `IndexFlatIP`.
- BM25 is a small Okapi implementation over the same chunks (heading path + text).
- Hybrid: BM25 top 50 and FAISS top 50, fused with reciprocal rank fusion (k = 60).
- Rerank: the top 20 fused candidates are scored by `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### Golden set and labels
- 52 questions, each with a reference answer and the gold chunks, written as a page plus a phrase that must appear in the chunk. `scripts/build_golden.py` resolves those to chunk ids and section ids (`gold_chunk_ids`, `gold_sections`) for the current chunking.
- `label.py` shows each generated answer next to the question and the reference and asks correct / incorrect / skip. Labels go to `golden/labels_darsh.jsonl` with a hash of the answer text, so a regenerated answer has to be labeled again.
- **My own hand labels are still pending.** The only label file in the repo right now is `golden/labels_provisional_unreviewed.jsonl`. Those labels were not written by me; they cover the 52 large-model answers, exist only so the agreement script has something to run against, and should not be read as a measurement of the judge. Once `golden/labels_darsh.jsonl` exists, every script uses it instead.

### Judge
- Three prompt versions: `v1` is a bare "is this correct?", `v2` adds a grading rubric (key action present, no wrong menu, no invented steps), `v3` adds two worked examples that are not from the golden set.
- Output format is a final `VERDICT: correct|incorrect` line. The parser also accepts JSON and bare words, because small models drift. An unparseable reply counts as a disagreement and as a fail.
- `config/judge.json` picks the judge (endpoint tag + prompt version) the gate uses.
- The judge talks to any OpenAI-compatible endpoint (`JUDGE_BASE_URL`, `JUDGE_MODEL`). By default that is the vLLM-served TinyLlama. A 1.1B model is a weak judge; pointing it at a bigger model is one env var.

### Router
`src/agenteval/router.py`, heuristic, documented in the module. A question goes to the small model only if all hold: at most 14 words and one question; no troubleshooting or reasoning cue (why, error, not working, difference, after, ...); the top rerank score is at least 4.0 and beats the runner-up by at least 1.0. The thresholds were set before running the routing measurement and were not tuned on the golden set.

### Cost
`usd_per_token(model) = node_usd_per_hour / 3600 / tokens_per_second(model)`, where tokens per second is the measured (prompt + completion) throughput of that model in `results/serving_benchmark.json` and the node price is an assumption written in `config/pricing.json`. Each model gets its own replica of the same node type, so the node price cancels out of the routed vs always-large ratio.

### Eval gate
`config/thresholds.json` lists floors (results file, JSON path, minimum, group). `scripts/gate.py` exits 1 if any metric is under its floor or its results file is missing. CI runs the `offline` group (retrieval); `make eval` runs everything, including fresh answers and the judge, so it needs the vLLM endpoints.

## Results

### Retrieval (`results/retrieval.json`, measured)

52 questions. recall@k = share of questions with at least one gold chunk in the top k. MRR over the top 10.

| Config | R@1 | R@5 | MRR@10 |
|---|---|---|---|
| BM25 only | 0.558 | 0.808 | 0.663 |
| FAISS dense only | 0.635 | 0.885 | 0.750 |
| Hybrid (RRF) | 0.654 | 0.904 | 0.732 |
| **Hybrid + rerank** | **0.750** | **0.904** | **0.816** |

The resume says hybrid retrieval raised recall@1 from 0.62 to 0.75. Measured here: 0.635 (dense only) or 0.654 (hybrid without rerank) to 0.750 with the reranker. Most of the gain is the cross-encoder; RRF alone adds little on this set. `make eval-offline` reproduces these and passes the gate.

### Serving, routing, judge

What actually ran on this machine (vLLM 0.35.0 CPU image inside a kind cluster, fp16, `--max-num-seqs 8`, 1 GiB KV cache):

- **vLLM on kind: ran.** Both models' Deployments, the API Deployment, Services and ConfigMaps were applied to a local kind cluster. TinyLlama came up and served; the API pod answered `/health` and a real `/ask` through the cluster (retrieval in the pod, generation from the vLLM Service). Running both vLLM engines at once got the small one OOM-killed on the ~8 GB Docker VM, so I ran them one at a time.
- **Serving benchmark: smoke only** (`results/serving_benchmark.json`), TinyLlama, RAG prompts, 32 output tokens:

| Run | req/s | output tok/s | p50 latency | p99 latency |
|---|---|---|---|---|
| 2 requests, concurrency 1 | 0.145 | 4.63 | 6.92 s | 7.97 s |
| 8 requests, concurrency 8 | 0.339 | 10.83 | 23.55 s | 23.61 s |

  These are tiny samples on a CPU. The grid over `--max-num-seqs` and KV cache (`make bench`) is written but **not run**, so there is no measured "throughput at the same p99" number yet. The resume's ~30% is not reproduced here.
- **Answers: ran** for all 52 questions with the large model (`results/answers_large.jsonl`). The router sent 14 of 52 to the small model. Small-model answers were **not generated**.
- **Routing cost comparison: not run** (needs small-model answers and a small-model benchmark for its price). The resume's ~40% is not reproduced here.
- **Judge: partly run.** Prompt `v1` on TinyLlama judged all 52 answers "correct". Against the provisional labels that is 28/52 agreement, Cohen's kappa 0.0 (`results/judge_agreement.json`): a 1.1B judge just says yes. `v2` and `v3` were **not run**. The resume's 46/52 needs my own labels and a stronger judge model; it is not reproduced here.

## How to run

Rough runtimes are from my machine (Apple M5, 24 GB, Docker Desktop with 10 CPUs and about 8 GB). vLLM really wants an NVIDIA GPU; on CPU it works but is slow (see the notes above), so treat the kind setup as a functional check and use the GPU overlay for real throughput work.

| Action | Command | Needs | Rough time |
|---|---|---|---|
| Install deps (Python 3.12 via uv) | `uv sync` | - | 1-2 min |
| Build the chunk file + FAISS index | `uv run python scripts/build_index.py` (or `make index`) | downloads bge-small | ~1 min |
| Rebuild the golden set from the source questions | `uv run python scripts/build_golden.py` | - | seconds |
| Retrieval eval (all 4 configs) | `uv run python scripts/eval_retrieval.py` (or `make retrieval`) | index | 1-4 min on CPU (the reranker dominates) |
| Run tests | `uv run pytest -q` (or `make test`) | - | ~1 s |
| Offline gate (what CI runs) | `make eval-offline` | index | same as retrieval eval |
| Download the two models | `scripts/download_models.sh` | ~3 GB disk | a few min |
| Start vLLM + API on kind | `scripts/kind_up.sh` (or `make kind-up`) | Docker, kind, kubectl | 10-20 min first time (image import, CPU warm-up) |
| Start the API locally instead | `LARGE_BASE_URL=... SMALL_BASE_URL=... uv run uvicorn agenteval.api:app --port 8080` | index, an OpenAI-compatible endpoint | seconds |
| Ask a question | `curl -s localhost:8080/ask -H 'content-type: application/json' -d '{"question":"How do I restore a deleted file?"}'` | API up | CPU: ~1 min per answer |
| Generate answers with both models | `uv run python scripts/generate_answers.py` (`--limit N` for a smoke run) | vLLM up | GPU: ~1 min; this CPU setup: about an hour for all 52 x 2 |
| Label answers by hand | `uv run python label.py` (`--tier small` for the small model) | answers | ~20 min for 52 |
| Judge + agreement with labels | `uv run python scripts/run_judge.py --tag tinyllama --versions v1 v2 v3` | answers, labels, judge endpoint | GPU: minutes; CPU: long |
| Full eval gate | `make eval` | vLLM up | answers + judge time |
| Serving benchmark, one run | `uv run python scripts/bench_serving.py --url http://localhost:8001/v1 --model tinyllama-1.1b-chat --requests 32 --concurrency 32` | vLLM up | GPU: <1 min; CPU: 10+ min |
| Serving benchmark, grid | `make bench` (restarts vLLM per point via the ConfigMap) | kind cluster | ~5 min per point on CPU, mostly restart + warm-up |
| Prices from the benchmark + routing comparison | `make routing` | benchmark + answers + judge verdicts | seconds |
| Tear down | `kind delete cluster --name llm-eval` | - | seconds |

Environment variables (all optional): `LARGE_BASE_URL`, `LARGE_MODEL`, `SMALL_BASE_URL`, `SMALL_MODEL`, `JUDGE_BASE_URL`, `JUDGE_MODEL`, `LLM_API_KEY` (only if the server needs one), `ROUTING=off` to always use the large model.

### GPU
`kubectl apply -k deploy/k8s/overlays/gpu` swaps in the CUDA image `vllm/vllm-openai`, requests one `nvidia.com/gpu` per engine, mounts the models from a PVC (`llm-models`) and moves the KV cache knob to `--gpu-memory-utilization 0.90`. It renders (`kubectl kustomize`), but I have not run it: I don't have an NVIDIA GPU.

## Notes on running vLLM on a Mac

- The official `vllm/vllm-openai-cpu` image has an arm64 build and runs inside kind here (vLLM 0.35.0). It needs a bigger `/dev/shm` than the 64 MiB default; the manifests mount a memory-backed `emptyDir` there.
- `VLLM_CPU_KVCACHE_SPACE` (the CPU KV cache size) only takes whole GiB.
- `kind load docker-image` fails on this multi-arch image with Docker's containerd image store, so `scripts/kind_up.sh` pipes a single-platform `docker save` into `ctr images import` on the node.
- The image's PyTorch reports `CPU capability: DEFAULT` on Apple silicon (no SVE), and matrix-vector products are much slower inside the Docker VM than on the host. fp16 was faster than bf16 in my quick tries, so the manifests use fp16. Batching helps a lot (see the smoke benchmark), which is why `--max-num-seqs` matters, but I'd only trust GPU numbers for throughput claims.
- `config/pricing.json` does not exist yet; `make routing` creates it from the benchmark. Until then `/ask` returns `cost_usd: null`.
