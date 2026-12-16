# Rendered by scripts/kind_up.sh (it fills in MODELS_DIR with an absolute path).
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: llm-eval
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: ${MODELS_DIR}
        containerPath: /models
        readOnly: true
    extraPortMappings:
      - {containerPort: 30080, hostPort: 8080}   # FastAPI
      - {containerPort: 30001, hostPort: 8001}   # vLLM large (TinyLlama 1.1B)
      - {containerPort: 30002, hostPort: 8002}   # vLLM small (SmolLM2 360M)
