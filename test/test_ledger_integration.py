"""
Contract tests: ARE Immutable Ledger ↔ synthetic MaaS

The ledger does NOT interact with the inference layer directly.
These tests validate that the synthetic MaaS doesn't break the
control plane path: fleet-llm-d records decisions ABOUT inference
operations to the ledger, and those decisions reference model names
and endpoints that the sim provides.

This file tests the interface boundary:
- Mock pod metrics that fleet-llm-d reads before writing ledger entries
- Model names and response shapes that fleet-llm-d logs to the ledger
- The sim's ability to serve the fleet-controller's backend health check
  (which must pass before the controller records placement decisions)
"""

import requests
import pytest


# ---------------------------------------------------------------------------
# Fleet-controller backend health — must pass before recording placements
# (fleet-llm-d/cmd/fleet-controller/main.go line 867: fc.ready.Store(true))
# The controller health-checks backends via GET /v1/models before going ready.
# If backends are unhealthy, the controller won't record placement decisions
# to the ledger.
# ---------------------------------------------------------------------------

class TestLedgerPrerequisites:

    def test_backend_health_check_passes(self, mock_api):
        """fleet-controller checks backends before recording to ledger."""
        r = requests.get(f"{mock_api}/v1/models")
        assert r.status_code == 200
        assert len(r.json()["data"]) > 0

    def test_backend_returns_model_id_for_ledger_entry(self, mock_api):
        """fleet-controller records model names in ledger entries.
        The recorded name must match what /v1/models reports."""
        models = requests.get(f"{mock_api}/v1/models").json()
        model_id = models["data"][0]["id"]
        assert isinstance(model_id, str)
        assert len(model_id) > 0


# ---------------------------------------------------------------------------
# Metrics that fleet-controller reads before recording scaling events
# (fleet-llm-d/pkg/modelplane/compliance.go records scaling decisions
# with current metric values as evidence in the ledger entry)
# ---------------------------------------------------------------------------

class TestLedgerMetricsEvidence:

    def test_metrics_available_for_scaling_evidence(self, mock_metrics):
        """fleet-controller includes metric snapshots in ledger entries."""
        text = requests.get(f"{mock_metrics}/metrics").text
        assert "vllm_gpu_cache_usage_perc" in text
        assert "vllm_num_requests_running" in text

    def test_metrics_values_are_numeric(self, mock_metrics):
        """Ledger entries store numeric metric values — verify parseable."""
        text = requests.get(f"{mock_metrics}/metrics").text
        for line in text.strip().split("\n"):
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            float(parts[-1])  # must be parseable as float


# ---------------------------------------------------------------------------
# Chat completion response shape — fleet-controller logs response metadata
# (model name, token counts) to ledger entries for audit trail
# ---------------------------------------------------------------------------

class TestLedgerResponseAudit:

    def test_response_has_model_for_audit(self, mock_api):
        r = requests.post(f"{mock_api}/v1/chat/completions", json={
            "model": "granite-3-2-8b-instruct",
            "messages": [{"role": "user", "content": "test"}],
            "max_tokens": 5,
        })
        body = r.json()
        assert "model" in body
        assert "usage" in body

    def test_response_id_is_unique(self, mock_api):
        """Each response needs a unique ID for ledger correlation."""
        ids = set()
        for _ in range(3):
            r = requests.post(f"{mock_api}/v1/chat/completions", json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 5,
            })
            ids.add(r.json()["id"])
        assert len(ids) == 3
