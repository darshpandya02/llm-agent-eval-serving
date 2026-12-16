#!/usr/bin/env bash
# Local cluster: kind node with the models folder mounted, vLLM (CPU image)
# for both models, and the FastAPI agent.
#
#   scripts/download_models.sh   # once
#   scripts/kind_up.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
CLUSTER=llm-eval
VLLM_IMAGE=vllm/vllm-openai-cpu:latest

[ -d models/TinyLlama-1.1B-Chat-v1.0 ] || { echo "run scripts/download_models.sh first"; exit 1; }

if ! kind get clusters | grep -qx "$CLUSTER"; then
  MODELS_DIR="$ROOT/models" envsubst < deploy/kind/kind-config.yaml.tpl > /tmp/kind-config-$CLUSTER.yaml
  kind create cluster --config /tmp/kind-config-$CLUSTER.yaml
fi
kubectl config use-context "kind-$CLUSTER"

docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1 || docker pull "$VLLM_IMAGE"
docker image inspect agent-api:local >/dev/null 2>&1 || docker build -f deploy/docker/Dockerfile.api -t agent-api:local .
# `kind load docker-image` fails on multi-arch images with Docker's containerd
# image store ("content digest ... not found"), so import single-platform tars.
NODE="$CLUSTER-control-plane"
for img in "$VLLM_IMAGE" agent-api:local; do
  docker save --platform "linux/$(docker version -f '{{.Server.Arch}}')" "$img" \
    | docker exec -i "$NODE" ctr -n k8s.io images import -
done

kubectl apply -k deploy/k8s/base
echo "waiting for vLLM (weights + compile warm-up take a few minutes on CPU)..."
kubectl -n llm rollout status deploy/vllm-large --timeout=20m
kubectl -n llm rollout status deploy/vllm-small --timeout=20m
kubectl -n llm rollout status deploy/agent-api --timeout=10m
echo "API on http://localhost:8080, vLLM large on :8001, small on :8002"
