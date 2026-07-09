#!/bin/bash
set -euo pipefail

BASE_URL="${MAAS_URL:-http://localhost:4000}"
API_KEY="${LITELLM_MASTER_KEY:-sk-synthetic-maas-demo}"
PASS=0
FAIL=0

check() {
  local name="$1"
  local result="$2"
  if [[ "$result" == "ok" ]]; then
    echo "  PASS: ${name}"
    ((PASS++))
  else
    echo "  FAIL: ${name} — ${result}"
    ((FAIL++))
  fi
}

echo "=== Synthetic MaaS Verification ==="
echo "Endpoint: ${BASE_URL}"
echo ""

# Health checks
echo "Health:"
HTTP=$(curl -so /dev/null -w '%{http_code}' "${BASE_URL}/health/readiness" 2>/dev/null || echo "000")
check "/health/readiness" "$([ "$HTTP" = "200" ] && echo ok || echo "HTTP ${HTTP}")"

HTTP=$(curl -so /dev/null -w '%{http_code}' "${BASE_URL}/health/liveliness" 2>/dev/null || echo "000")
check "/health/liveliness" "$([ "$HTTP" = "200" ] && echo ok || echo "HTTP ${HTTP}")"

# Model listing
echo ""
echo "Models:"
MODELS=$(curl -sf "${BASE_URL}/v1/models" -H "Authorization: Bearer ${API_KEY}" 2>/dev/null || echo "")
if [[ -n "$MODELS" ]]; then
  for model in granite-3-2-8b-instruct granite-4-0-h-tiny llama-scout-17b nomic-embed-text-v1-5 Llama-Guard-3-1B; do
    if echo "$MODELS" | grep -q "$model"; then
      check "$model in model list" "ok"
    else
      check "$model in model list" "not found"
    fi
  done
else
  check "model listing" "failed to fetch"
fi

# Chat completion
echo ""
echo "Inference:"
CHAT=$(curl -sf "${BASE_URL}/v1/chat/completions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"granite-3-2-8b-instruct","messages":[{"role":"user","content":"Hello"}],"max_tokens":20}' 2>/dev/null || echo "")
if echo "$CHAT" | python3 -c "import sys,json; json.load(sys.stdin)['choices'][0]['message']['content']" &>/dev/null; then
  check "chat completion (granite-3-2-8b-instruct)" "ok"
else
  check "chat completion (granite-3-2-8b-instruct)" "bad response"
fi

# Embedding
EMBED=$(curl -sf "${BASE_URL}/v1/embeddings" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"nomic-embed-text-v1-5","input":"test sentence"}' 2>/dev/null || echo "")
if echo "$EMBED" | python3 -c "import sys,json; d=json.load(sys.stdin); assert len(d['data'][0]['embedding'])==768" &>/dev/null; then
  check "embeddings (nomic-embed-text-v1-5, 768-dim)" "ok"
else
  check "embeddings (nomic-embed-text-v1-5)" "bad response"
fi

echo ""
echo "=== Results: ${PASS} passed, ${FAIL} failed ==="
exit "$FAIL"
