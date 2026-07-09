#!/bin/bash
set -euo pipefail

COUNT="${1:-1}"
BASE_URL="${MAAS_URL:-http://localhost:4000}"
MASTER_KEY="${LITELLM_MASTER_KEY:-sk-synthetic-maas-demo}"

echo "Generating ${COUNT} virtual key(s) against ${BASE_URL}..."

for i in $(seq 1 "$COUNT"); do
  RESULT=$(curl -sf "${BASE_URL}/key/generate" \
    -H "Authorization: Bearer ${MASTER_KEY}" \
    -H "Content-Type: application/json" \
    -d "{
      \"key_alias\": \"lab-user-${i}\",
      \"metadata\": {\"purpose\": \"synthetic-maas-lab\", \"user\": ${i}},
      \"duration\": \"7d\"
    }")

  KEY=$(echo "$RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('key','ERROR'))" 2>/dev/null || echo "ERROR")
  echo "User ${i}: ${KEY}"
done
