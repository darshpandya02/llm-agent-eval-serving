"""Load-test a vLLM OpenAI-compatible endpoint, optionally across a config grid.

Single run against whatever is serving:

    uv run python scripts/bench_serving.py --url http://localhost:8001/v1 \
        --model tinyllama-1.1b-chat --requests 32 --concurrency 32

Grid on the kind cluster (patches the vLLM ConfigMap, restarts the Deployment,
waits for it, warms it up, then runs the same load for every point):

    uv run python scripts/bench_serving.py --grid --deployment vllm-large \
        --max-num-seqs 4 16 32 --kv-cache-gb 1 2

The prompts are the real RAG prompts the service sends (golden questions plus
their top retrieved chunks), from data/bench_prompts.jsonl
(--build-prompts regenerates it). Output length is pinned with ignore_eos so
every config does the same amount of work. Results are merged into
results/serving_benchmark.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import httpx
import numpy as np

from agenteval import config

PROMPTS = config.DATA / "bench_prompts.jsonl"
OUT = config.RESULTS / "serving_benchmark.json"


def build_prompts() -> None:
    from agenteval.golden import load_golden
    from agenteval.rag import PROMPT, format_context
    from agenteval.retrieval import Retriever

    r = Retriever.from_artifacts()
    with PROMPTS.open("w") as f:
        for q in load_golden():
            hits = r.search(q["question"], mode="hybrid_rerank", k=config.CONTEXT_CHUNKS)
            msgs = PROMPT.format_messages(question=q["question"], context=format_context(hits))
            roles = {"system": "system", "human": "user"}
            f.write(json.dumps({"id": q["id"], "messages": [
                {"role": roles[m.type], "content": m.content} for m in msgs]}) + "\n")
    print(f"wrote {PROMPTS}")


async def one(client: httpx.AsyncClient, url: str, model: str, messages, max_tokens: int) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    async with client.stream("POST", f"{url}/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if ttft is None and chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content"):
                ttft = time.perf_counter() - t0
    return {"latency_s": time.perf_counter() - t0, "ttft_s": ttft,
            "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}


async def load(url: str, model: str, n: int, concurrency: int, max_tokens: int) -> dict:
    prompts = [json.loads(l)["messages"] for l in PROMPTS.open()]
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0)) as client:
        async def guarded(i):
            async with sem:
                return await one(client, url, model, prompts[i % len(prompts)], max_tokens)

        t0 = time.perf_counter()
        rows = await asyncio.gather(*(guarded(i) for i in range(n)))
        wall = time.perf_counter() - t0
    lat = np.array([r["latency_s"] for r in rows])
    ttft = np.array([r["ttft_s"] for r in rows if r["ttft_s"] is not None])
    p_tok = sum(r["prompt_tokens"] for r in rows)
    c_tok = sum(r["completion_tokens"] for r in rows)
    return {
        "requests": n, "concurrency": concurrency, "max_tokens": max_tokens, "wall_s": round(wall, 2),
        "req_per_s": round(n / wall, 4),
        "output_tokens_per_s": round(c_tok / wall, 2),
        "total_tokens_per_s": round((p_tok + c_tok) / wall, 2),
        "prompt_tokens": p_tok, "completion_tokens": c_tok,
        "latency_p50_s": round(float(np.percentile(lat, 50)), 2),
        "latency_p99_s": round(float(np.percentile(lat, 99)), 2),
        "ttft_p50_s": round(float(np.percentile(ttft, 50)), 2) if len(ttft) else None,
        "ttft_p99_s": round(float(np.percentile(ttft, 99)), 2) if len(ttft) else None,
    }


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", "-n", "llm", *args], check=True, capture_output=True, text=True).stdout


def wait_healthy(url: str, timeout_s: int = 1800) -> None:
    base = url.rsplit("/v1", 1)[0]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise TimeoutError(f"{base} not healthy after {timeout_s}s")


def apply_config(deployment: str, max_num_seqs: int, kv_gb: int, url: str) -> float:
    patch = json.dumps({"data": {"MAX_NUM_SEQS": str(max_num_seqs), "KV_CACHE_GB": str(kv_gb)}})
    kubectl("patch", "configmap", f"{deployment}-config", "--type", "merge", "-p", patch)
    t0 = time.time()
    kubectl("rollout", "restart", f"deployment/{deployment}")
    kubectl("rollout", "status", f"deployment/{deployment}", "--timeout=30m")
    wait_healthy(url)
    return round(time.time() - t0, 1)


def merge(key: str, entry: dict) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {"runs": {}}
    data["runs"][key] = entry
    OUT.write_text(json.dumps(data, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=config.LARGE_BASE_URL)
    ap.add_argument("--model", default=config.LARGE_MODEL)
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--deployment", default="vllm-large")
    ap.add_argument("--max-num-seqs", type=int, nargs="+", default=[16])
    ap.add_argument("--kv-cache-gb", type=int, nargs="+", default=[1],
                    help="VLLM_CPU_KVCACHE_SPACE, whole GiB (vLLM rejects fractions)")
    ap.add_argument("--label", default=None, help="key for a single (non-grid) run")
    ap.add_argument("--build-prompts", action="store_true")
    args = ap.parse_args()

    if args.build_prompts:
        build_prompts()
        return 0
    points = [(s, kv) for s in args.max_num_seqs for kv in args.kv_cache_gb] if args.grid else [(None, None)]
    for seqs, kv in points:
        restart_s = apply_config(args.deployment, seqs, kv, args.url) if args.grid else None
        wait_healthy(args.url)
        if args.warmup:
            asyncio.run(load(args.url, args.model, args.warmup, args.warmup, 8))
        res = asyncio.run(load(args.url, args.model, args.requests, args.concurrency, args.max_tokens))
        key = f"{args.model}|max_num_seqs={seqs}|kv_cache_gb={kv}" if args.grid else (args.label or args.model)
        res.update({"model": args.model, "max_num_seqs": seqs, "kv_cache_gb": kv, "restart_s": restart_s,
                    "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        merge(key, res)
        print(json.dumps({k: res[k] for k in ("model", "max_num_seqs", "kv_cache_gb", "req_per_s",
                                              "output_tokens_per_s", "total_tokens_per_s",
                                              "latency_p50_s", "latency_p99_s")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
