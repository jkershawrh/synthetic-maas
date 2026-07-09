"""
Contract tests: fleet-llm-d ↔ synthetic MaaS

Validates that mock-inference satisfies every interface fleet-llm-d's
InferenceProxy, EPP, and fleet-gateway expect from a vLLM backend.

Reference: fleet-llm-d/pkg/routing/proxy.go, proxy_test.go
"""

import json
import requests
import pytest


# ---------------------------------------------------------------------------
# Health polling — fleet-llm-d proxy calls GET /v1/models as its health check
# (proxy.go StartHealthChecks, proxy_test.go TestInferenceProxy_HealthPolling)
# ---------------------------------------------------------------------------

class TestFleetHealthPolling:

    def test_v1_models_returns_200(self, mock_api):
        r = requests.get(f"{mock_api}/v1/models")
        assert r.status_code == 200

    def test_v1_models_has_data_array(self, mock_api):
        r = requests.get(f"{mock_api}/v1/models")
        body = r.json()
        assert "data" in body
        assert isinstance(body["data"], list)
        assert len(body["data"]) > 0

    def test_v1_models_entry_has_id(self, mock_api):
        r = requests.get(f"{mock_api}/v1/models")
        model = r.json()["data"][0]
        assert "id" in model
        assert isinstance(model["id"], str)

    def test_health_endpoint_returns_200(self, mock_api):
        r = requests.get(f"{mock_api}/health")
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# Chat completions — fleet-llm-d proxy forwards POST /v1/chat/completions
# (proxy.go ServeHTTP, proxy_test.go TestProxyRequest)
# ---------------------------------------------------------------------------

class TestFleetChatCompletions:

    def _chat(self, mock_api, **kwargs):
        payload = {
            "model": "granite-3-2-8b-instruct",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 10,
            **kwargs,
        }
        return requests.post(f"{mock_api}/v1/chat/completions", json=payload)

    def test_returns_200(self, mock_api):
        r = self._chat(mock_api)
        assert r.status_code == 200

    def test_response_has_choices(self, mock_api):
        body = self._chat(mock_api).json()
        assert "choices" in body
        assert len(body["choices"]) > 0

    def test_response_has_message_content(self, mock_api):
        body = self._chat(mock_api).json()
        msg = body["choices"][0]["message"]
        assert "role" in msg
        assert msg["role"] == "assistant"
        assert "content" in msg
        assert isinstance(msg["content"], str)
        assert len(msg["content"]) > 0

    def test_response_has_usage(self, mock_api):
        body = self._chat(mock_api).json()
        assert "usage" in body
        usage = body["usage"]
        assert "prompt_tokens" in usage
        assert "completion_tokens" in usage
        assert "total_tokens" in usage

    def test_response_has_model_field(self, mock_api):
        body = self._chat(mock_api).json()
        assert "model" in body

    def test_response_has_id(self, mock_api):
        body = self._chat(mock_api).json()
        assert "id" in body

    def test_response_has_finish_reason(self, mock_api):
        body = self._chat(mock_api).json()
        assert body["choices"][0]["finish_reason"] == "stop"


# ---------------------------------------------------------------------------
# Legacy completions — fleet-llm-d also mounts POST /v1/completions
# (proxy.go line 235, main.go line 924)
# ---------------------------------------------------------------------------

class TestFleetCompletions:

    def test_completions_returns_200(self, mock_api):
        r = requests.post(f"{mock_api}/v1/completions", json={
            "model": "granite-3-2-8b-instruct",
            "prompt": "Hello world",
            "max_tokens": 10,
        })
        assert r.status_code == 200

    def test_completions_has_text(self, mock_api):
        body = requests.post(f"{mock_api}/v1/completions", json={
            "model": "granite-3-2-8b-instruct",
            "prompt": "Hello world",
            "max_tokens": 10,
        }).json()
        assert "choices" in body
        assert "text" in body["choices"][0]


# ---------------------------------------------------------------------------
# SSE streaming — fleet-llm-d proxy detects text/event-stream and flushes
# (proxy.go line 357, proxy_test.go TestProxyRequest_StreamingSSE)
# ---------------------------------------------------------------------------

class TestFleetStreaming:

    def test_streaming_returns_event_stream(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 5,
                "stream": True,
            },
            stream=True,
        )
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")

    def test_streaming_sends_data_lines(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 5,
                "stream": True,
            },
            stream=True,
        )
        lines = []
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data:"):
                lines.append(line)
        assert len(lines) >= 2  # at least one content chunk + [DONE]

    def test_streaming_ends_with_done(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 5,
                "stream": True,
            },
            stream=True,
        )
        last_data = ""
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data:"):
                last_data = line
        assert last_data.strip() == "data: [DONE]"

    def test_streaming_chunks_have_delta(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 5,
                "stream": True,
            },
            stream=True,
        )
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data:") and "[DONE]" not in line:
                chunk = json.loads(line[len("data: "):])
                assert "choices" in chunk
                assert "delta" in chunk["choices"][0]
                break


# ---------------------------------------------------------------------------
# Fleet headers — mock must accept fleet-injected headers without error
# (proxy.go line 282, fleet-agent/src/proxy.rs)
# ---------------------------------------------------------------------------

class TestFleetHeaders:

    def test_accepts_inference_objective_header(self, mock_api):
        r = requests.post(
            f"{mock_api}/v1/chat/completions",
            json={
                "model": "granite-3-2-8b-instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 5,
            },
            headers={
                "x-llm-d-inference-objective": "realtime",
                "x-llm-d-tenant-id": "test-tenant",
                "x-llm-d-inference-fairness-id": "fair-123",
                "x-llm-d-source-cluster": "cluster-a",
            },
        )
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# Prometheus metrics — EPP and Grafana scrape /metrics for vLLM gauges
# (fleet-llm-d/deploy/prometheus/recording-rules.yaml)
# ---------------------------------------------------------------------------

class TestFleetMetrics:

    def _metrics(self, mock_metrics):
        r = requests.get(f"{mock_metrics}/metrics")
        assert r.status_code == 200
        return r.text

    def test_has_cache_usage_gauge(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_gpu_cache_usage_perc" in text

    def test_has_requests_running(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_num_requests_running" in text

    def test_has_requests_waiting(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_num_requests_waiting" in text

    def test_has_ttft_metric(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_time_to_first_token_seconds" in text

    def test_has_itl_metric(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_time_per_output_token_seconds" in text

    def test_has_success_counter(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_request_success_total" in text

    def test_has_token_counters(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_prompt_tokens_total" in text
        assert "vllm_generation_tokens_total" in text

    def test_has_cache_hit_rate(self, mock_metrics):
        text = self._metrics(mock_metrics)
        assert "vllm_cache_hit_rate" in text

    def test_metrics_are_prometheus_format(self, mock_metrics):
        text = self._metrics(mock_metrics)
        for line in text.strip().split("\n"):
            if line.startswith("#"):
                assert line.startswith("# HELP") or line.startswith("# TYPE")
            elif line.strip():
                parts = line.split()
                assert len(parts) >= 2
                float(parts[-1])  # value must be numeric


# ---------------------------------------------------------------------------
# KV cache simulation — EPP routes based on cache_usage_perc differences
# ---------------------------------------------------------------------------

class TestFleetCacheSimulation:

    def test_cache_miss_then_hit_changes_metrics(self, mock_api, mock_metrics):
        prompt = "unique-prefix-for-fleet-test-" + str(id(self))
        requests.post(f"{mock_api}/v1/chat/completions", json={
            "model": "granite-3-2-8b-instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
        })
        m1 = requests.get(f"{mock_metrics}/metrics").text

        requests.post(f"{mock_api}/v1/chat/completions", json={
            "model": "granite-3-2-8b-instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
        })
        m2 = requests.get(f"{mock_metrics}/metrics").text

        def get_hit_rate(text):
            for line in text.split("\n"):
                if line.startswith("vllm_cache_hit_rate "):
                    return float(line.split()[-1])
            return 0.0

        assert get_hit_rate(m2) > get_hit_rate(m1)
