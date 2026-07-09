#!/bin/bash
set -euo pipefail

OVERLAY="${1:-base}"
NAMESPACE="synthetic-maas"

echo "=== Deploying Synthetic MaaS (overlay: ${OVERLAY}) ==="

if [[ "$OVERLAY" == "base" ]]; then
  oc apply -k deploy/kustomize/base/
else
  oc apply -k "deploy/kustomize/overlays/${OVERLAY}/"
fi

echo "Waiting for mock inference pods..."
oc -n "$NAMESPACE" rollout status deployment/mock-vllm-granite-8b --timeout=120s
oc -n "$NAMESPACE" rollout status deployment/mock-vllm-granite-tiny --timeout=120s
oc -n "$NAMESPACE" rollout status deployment/mock-vllm-llama-scout --timeout=120s

echo "Waiting for LiteLLM proxy..."
oc -n "$NAMESPACE" rollout status deployment/litellm --timeout=120s

ROUTE=$(oc -n "$NAMESPACE" get route synthetic-maas -o jsonpath='{.spec.host}' 2>/dev/null || echo "")
if [[ -n "$ROUTE" ]]; then
  echo ""
  echo "=== Synthetic MaaS Ready ==="
  echo "Endpoint: https://${ROUTE}"
  echo "API key:  sk-synthetic-maas-demo"
  echo ""
  echo "Test:  curl https://${ROUTE}/v1/models -H 'Authorization: Bearer sk-synthetic-maas-demo'"
else
  echo ""
  echo "=== Synthetic MaaS Ready (no route) ==="
  echo "Port-forward: oc -n ${NAMESPACE} port-forward svc/litellm 4000:4000"
fi
