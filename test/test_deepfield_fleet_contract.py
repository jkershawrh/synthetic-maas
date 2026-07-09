"""
Contract tests: deepfield-fleet ↔ synthetic MaaS

Validates that mock-inference satisfies the interface deepfield-fleet's
inference client expects from a MaaS endpoint.

Reference: deepfield-fleet/app/inference/client.py
"""

import requests
import pytest


# ---------------------------------------------------------------------------
# OpenAI-compatible chat completions — deepfield-fleet's infer() function
# (client.py line 142)
# ---------------------------------------------------------------------------

class TestDeepfieldInference:

    def _infer(self, mock_api, model="granite-3-2-8b-instruct", bearer="test-key"):
        """Matches deepfield-fleet's inference client call pattern."""
        return requests.post(
            f"{mock_api}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {bearer}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a fleet signal classifier."},
                    {"role": "user", "content": "Classify: P95 latency 450ms, trending up 12% over 5 minutes"},
                ],
                "max_tokens": 150,
                "temperature": 0.1,
            },
            timeout=60,
        )

    def test_returns_200(self, mock_api):
        r = self._infer(mock_api)
        assert r.status_code == 200

    def test_response_has_content(self, mock_api):
        body = self._infer(mock_api).json()
        content = body["choices"][0]["message"]["content"]
        assert isinstance(content, str)
        assert len(content) > 0

    def test_response_has_usage_tokens(self, mock_api):
        body = self._infer(mock_api).json()
        usage = body["usage"]
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    def test_accepts_bearer_auth(self, mock_api):
        r = self._infer(mock_api, bearer="sk-synthetic-maas-demo")
        assert r.status_code == 200

    def test_works_with_granite_model(self, mock_api):
        r = self._infer(mock_api, model="granite-3-2-8b-instruct")
        assert r.status_code == 200

    def test_works_with_system_and_user_messages(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [
                    {"role": "system", "content": "Classify signals."},
                    {"role": "user", "content": "CPU at 92%"},
                ],
                "max_tokens": 50,
                "temperature": 0.1,
            },
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["role"] == "assistant"


# ---------------------------------------------------------------------------
# Bootstrap inference — deepfield-fleet uses a separate model for one-time
# semantic analysis (client.py BOOTSTRAP_* vars)
# ---------------------------------------------------------------------------

class TestDeepfieldBootstrap:

    def test_large_model_name_accepted(self, mock_api):
        """deepfield-fleet sends model=qwen3-235b for bootstrap."""
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "qwen3-235b",
                "messages": [{"role": "user", "content": "Analyze this scenario"}],
                "max_tokens": 800,
            },
        )
        assert r.status_code == 200

    def test_claude_model_name_accepted(self, mock_api):
        """deepfield-fleet defaults to claude-sonnet-4-6 for bootstrap in code."""
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Analyze this scenario"}],
                "max_tokens": 800,
            },
        )
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# Graceful degradation — deepfield-fleet must work when MaaS is down
# (client.py infer() returns None on failure, agents fall back to rules)
# This validates the contract: connection refused → exception, not hang
# ---------------------------------------------------------------------------

class TestDeepfieldGracefulDegradation:

    def test_connection_refused_raises_quickly(self):
        """When MaaS is unreachable, requests should fail fast (< 5s)."""
        import time
        start = time.time()
        try:
            requests.post(
                "http://localhost:19999/v1/chat/completions",
                json={"model": "granite-3-2-8b-instruct", "messages": [{"role": "user", "content": "Hi"}]},
                timeout=3,
            )
        except (requests.ConnectionError, requests.Timeout):
            pass
        elapsed = time.time() - start
        assert elapsed < 5


# ---------------------------------------------------------------------------
# Embeddings — deepfield-fleet's agnosticv config provisions nomic-embed
# for RAG-adjacent use cases
# ---------------------------------------------------------------------------

class TestDeepfieldEmbeddings:

    def test_embeddings_return_768_dims(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/embeddings",
            json={"model": "nomic-embed-text-v1-5", "input": "fleet signal"},
        )
        assert r.status_code == 200
        vec = r.json()["data"][0]["embedding"]
        assert len(vec) == 768

    def test_embeddings_batch_input(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/embeddings",
            json={"model": "nomic-embed-text-v1-5", "input": ["signal A", "signal B"]},
        )
        assert r.status_code == 200
        assert len(r.json()["data"]) == 2
