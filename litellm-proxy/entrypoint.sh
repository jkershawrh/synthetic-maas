#!/bin/bash
set -euo pipefail

MODE="${INFERENCE_MODE:-mock}"
CONFIG_DIR="/etc/litellm/configs"
ACTIVE_CONFIG="/tmp/litellm-config.yaml"

case "$MODE" in
  mock)
    cp "${CONFIG_DIR}/litellm-mock.yaml" "$ACTIVE_CONFIG"
    ;;
  callout)
    cp "${CONFIG_DIR}/litellm-callout.yaml" "$ACTIVE_CONFIG"
    ;;
  *)
    echo "Unknown INFERENCE_MODE: $MODE (expected: mock, callout)"
    exit 1
    ;;
esac

export LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-synthetic-maas-demo}"

echo "=== Synthetic MaaS — LiteLLM Proxy ==="
echo "Mode:       ${MODE}"
echo "Port:       ${LITELLM_PORT:-4000}"
echo "Master key: ${LITELLM_MASTER_KEY:0:10}..."
echo "========================================"

exec litellm --config "$ACTIVE_CONFIG" --port "${LITELLM_PORT:-4000}"
