#!/usr/bin/env bash
# Download the two LLaMA-architecture chat models into ./models (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
for m in TinyLlama/TinyLlama-1.1B-Chat-v1.0 HuggingFaceTB/SmolLM2-360M-Instruct; do
  uvx --python 3.12 --from huggingface_hub hf download "$m" --local-dir "models/${m#*/}" \
    --include "*.json" --include "*.safetensors" --include "*.txt" --include "*.model" --include "*.jinja"
done
