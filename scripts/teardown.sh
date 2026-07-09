#!/bin/bash
set -euo pipefail

NAMESPACE="synthetic-maas"

echo "=== Tearing down Synthetic MaaS ==="
oc delete namespace "$NAMESPACE" --ignore-not-found
echo "Done."
