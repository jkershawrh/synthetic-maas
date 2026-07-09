"""
Synthetic MaaS — Mock Inference Server

A mock vLLM-compatible API server that emulates RAC MaaS inference endpoints
without requiring GPUs. Provides realistic latency simulation, KV cache
behavior, and Prometheus metrics so fleet-llm-d EPP, Grafana, and other
consumers work as expected.

Adapted from llm-d-planner/simulator/simulator_service.py.
"""

import hashlib
import json
import logging
import os
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("mock-inference")

MODEL_NAME = os.getenv("MODEL_NAME", "granite-3-2-8b-instruct")
API_PORT = int(os.getenv("API_PORT", "8081"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9090"))
TTFT_MEAN_MS = int(os.getenv("TTFT_MEAN_MS", "200"))
TTFT_HIT_MS = int(os.getenv("TTFT_HIT_MS", "50"))
ITL_MEAN_MS = int(os.getenv("ITL_MEAN_MS", "30"))
CACHE_WINDOW = int(os.getenv("CACHE_WINDOW", "100"))


# ---------------------------------------------------------------------------
# KV Cache Simulation
# ---------------------------------------------------------------------------

class PrefixCache:
    """Tracks recent prompt prefixes to simulate KV cache hit/miss behavior."""

    def __init__(self, window: int = 100):
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._window = window
        self.hits = 0
        self.misses = 0
        self.total_requests = 0

    def _prefix_key(self, text: str) -> str:
        prefix = text[:200]
        return hashlib.sha256(prefix.encode()).hexdigest()[:16]

    def check(self, text: str) -> bool:
        key = self._prefix_key(text)
        self.total_requests += 1
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = time.time()
            self.hits += 1
            return True
        self._cache[key] = time.time()
        if len(self._cache) > self._window:
            self._cache.popitem(last=False)
        self.misses += 1
        return False

    @property
    def usage_percent(self) -> float:
        if self._window == 0:
            return 0.0
        return min(100.0, (len(self._cache) / self._window) * 100)

    @property
    def hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.hits / self.total_requests


prefix_cache = PrefixCache(window=CACHE_WINDOW)


# ---------------------------------------------------------------------------
# Request counters for metrics
# ---------------------------------------------------------------------------

class RequestMetrics:
    def __init__(self):
        self.running = 0
        self.waiting = 0
        self.success_total = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.ttft_sum = 0.0
        self.ttft_count = 0
        self.itl_sum = 0.0
        self.itl_count = 0

metrics = RequestMetrics()


# ---------------------------------------------------------------------------
# Canned Response Library
# ---------------------------------------------------------------------------

def load_responses() -> dict[str, list[str]]:
    responses_dir = Path(__file__).parent / "responses"
    loaded: dict[str, list[str]] = {}
    if responses_dir.exists():
        for f in responses_dir.glob("*.json"):
            try:
                loaded[f.stem] = json.loads(f.read_text())
            except Exception:
                logger.warning(f"Failed to load {f}")
    if not loaded:
        loaded = _default_responses()
    return loaded


def _default_responses() -> dict[str, list[str]]:
    return {
        "granite": [
            "Based on enterprise best practices, I recommend a microservices architecture with clear domain boundaries. This approach provides better scalability and independent deployment capabilities.",
            "The analysis shows three key findings: (1) resource utilization is at 73%, (2) latency P95 is within SLO at 180ms, and (3) the current scaling policy handles peak load effectively.",
            "To implement this, configure the deployment with readiness and liveness probes, set resource requests and limits appropriately, and enable horizontal pod autoscaling based on custom metrics.",
        ],
        "llama": [
            "Great question! Let me walk you through this step by step.\n\nFirst, you'll want to understand the underlying architecture. The system uses a distributed inference pipeline where requests flow through a gateway, get routed by the endpoint picker (EPP), and land on the optimal model server based on prefix cache affinity.\n\nThe key insight is that cache-aware routing significantly reduces time-to-first-token (TTFT) by ensuring repeated prompt prefixes hit the same server, avoiding redundant KV cache computation.",
            "I'd be happy to help with that! Here's what you need to know:\n\nThe model serving infrastructure consists of multiple replicas, each maintaining its own KV cache. When the EPP detects that a particular replica has already cached the prefix of an incoming request, it routes the request there — resulting in a cache hit and dramatically lower latency.\n\nThis is why scaling alone doesn't solve tail latency problems — you need intelligent routing.",
        ],
        "deepseek": [
            "<think>\nLet me analyze this step by step.\n\n1. The user is asking about optimizing inference latency\n2. The key factors are: prefix caching, request routing, and replica scaling\n3. I should explain the relationship between these factors\n</think>\n\nThe optimal strategy combines three techniques: prefix-aware routing to maximize cache hits, horizontal scaling to handle throughput, and request queuing to prevent overload. The EPP (Endpoint Picker) component orchestrates this by monitoring each replica's cache state and routing decisions accordingly.",
            "<think>\nThis is a question about model deployment architecture.\n\n1. Fleet management involves coordinating multiple inference pools\n2. Each pool can have different scaling policies\n3. The placement policy determines which hardware gets used\n</think>\n\nFleet-level inference management abstracts individual model servers into pools. A FleetInferencePool aggregates InferencePools across clusters, while PlacementPolicies determine hardware affinity. This separation lets you optimize for cost, latency, or data locality independently.",
        ],
        "claude": [
            "I can help with that. The approach I'd recommend involves three stages:\n\n1. **Assessment**: Profile your current inference workload to identify bottlenecks — is it compute-bound (high ITL) or memory-bound (high TTFT)?\n\n2. **Configuration**: Set up your InferencePool with appropriate replica counts and resource limits. Start conservative and scale based on observed metrics.\n\n3. **Optimization**: Enable prefix caching and cache-aware routing through the EPP. Monitor `cache_usage_perc` and `ttft_p95` to validate improvement.",
            "That's a good question that gets at the core of efficient model serving.\n\nThe fundamental tradeoff is between resource utilization and latency. More replicas mean lower queue depth and faster scheduling, but each replica consumes memory for its KV cache. The sweet spot depends on your workload's prefix reuse pattern — high reuse benefits from fewer, well-routed replicas; low reuse benefits from more replicas with simpler routing.",
        ],
        "guard": [
            "safe",
            "safe",
            "safe",
            "unsafe\n\nS1 - Violent Content",
        ],
    }


RESPONSES = load_responses()


def get_response(model: str, prompt: str) -> str:
    model_lower = model.lower()
    for key in RESPONSES:
        if key in model_lower:
            import random
            return random.choice(RESPONSES[key])
    if "guard" in model_lower:
        return RESPONSES.get("guard", ["safe"])[0]
    default_key = next(iter(RESPONSES))
    import random
    return random.choice(RESPONSES[default_key])


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str | None = None

class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = 100
    temperature: float | None = 0.7
    stream: bool | None = False
    stop: list[str] | None = None
    tools: list[Any] | None = None
    tool_choice: Any | None = None

class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int | None = 100
    temperature: float | None = 0.7
    stream: bool | None = False
    stop: list[str] | None = None

class EmbeddingRequest(BaseModel):
    model: str | None = None
    input: str | list[str]


# ---------------------------------------------------------------------------
# API Application
# ---------------------------------------------------------------------------

app = FastAPI(title="Synthetic MaaS — Mock Inference", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": 1700000000,
            "owned_by": "synthetic-maas",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    user_messages = [m for m in request.messages if m.role == "user"]
    prompt_text = user_messages[-1].content if user_messages and user_messages[-1].content else "Hello"

    cache_hit = prefix_cache.check(prompt_text)
    ttft_s = (TTFT_HIT_MS if cache_hit else TTFT_MEAN_MS) / 1000.0

    metrics.running += 1
    time.sleep(ttft_s)
    metrics.ttft_sum += ttft_s
    metrics.ttft_count += 1

    response_text = get_response(request.model or MODEL_NAME, prompt_text)
    completion_tokens = estimate_tokens(response_text)
    prompt_tokens = sum(estimate_tokens(m.content or "") for m in request.messages)

    if request.stream:
        metrics.running -= 1
        metrics.success_total += 1
        metrics.prompt_tokens_total += prompt_tokens
        metrics.generation_tokens_total += completion_tokens
        return StreamingResponse(
            _stream_chat_response(response_text, request.model or MODEL_NAME),
            media_type="text/event-stream",
        )

    itl_total = (ITL_MEAN_MS / 1000.0) * min(completion_tokens, request.max_tokens or 100)
    time.sleep(itl_total)

    metrics.running -= 1
    metrics.success_total += 1
    metrics.prompt_tokens_total += prompt_tokens
    metrics.generation_tokens_total += completion_tokens
    metrics.itl_sum += itl_total
    metrics.itl_count += completion_tokens

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model or MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def _stream_chat_response(text: str, model: str):
    words = text.split()
    for i, word in enumerate(words):
        chunk = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"content": word + (" " if i < len(words) - 1 else "")},
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
        time.sleep(ITL_MEAN_MS / 1000.0)

    final = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    cache_hit = prefix_cache.check(request.prompt)
    ttft_s = (TTFT_HIT_MS if cache_hit else TTFT_MEAN_MS) / 1000.0

    metrics.running += 1
    time.sleep(ttft_s)
    metrics.ttft_sum += ttft_s
    metrics.ttft_count += 1

    response_text = get_response(request.model or MODEL_NAME, request.prompt)
    completion_tokens = estimate_tokens(response_text)
    prompt_tokens = estimate_tokens(request.prompt)

    itl_total = (ITL_MEAN_MS / 1000.0) * min(completion_tokens, request.max_tokens or 100)
    time.sleep(itl_total)

    metrics.running -= 1
    metrics.success_total += 1
    metrics.prompt_tokens_total += prompt_tokens
    metrics.generation_tokens_total += completion_tokens

    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request.model or MODEL_NAME,
        "choices": [{
            "text": response_text,
            "index": 0,
            "logprobs": None,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingRequest):
    inputs = request.input if isinstance(request.input, list) else [request.input]
    import random
    data = []
    for i, text in enumerate(inputs):
        vec = [random.gauss(0, 0.1) for _ in range(768)]
        norm = sum(v * v for v in vec) ** 0.5
        vec = [v / norm for v in vec]
        data.append({
            "object": "embedding",
            "index": i,
            "embedding": vec,
        })
        metrics.prompt_tokens_total += estimate_tokens(text)

    metrics.success_total += 1
    return {
        "object": "list",
        "data": data,
        "model": request.model or MODEL_NAME,
        "usage": {
            "prompt_tokens": sum(estimate_tokens(t) for t in inputs),
            "total_tokens": sum(estimate_tokens(t) for t in inputs),
        },
    }


# ---------------------------------------------------------------------------
# Prometheus Metrics (separate app on METRICS_PORT)
# ---------------------------------------------------------------------------

metrics_app = FastAPI(title="Metrics")


@metrics_app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    cache_pct = prefix_cache.usage_percent
    hit_rate = prefix_cache.hit_rate
    ttft_avg = (metrics.ttft_sum / metrics.ttft_count) if metrics.ttft_count > 0 else TTFT_MEAN_MS / 1000.0
    itl_avg = (metrics.itl_sum / metrics.itl_count) if metrics.itl_count > 0 else ITL_MEAN_MS / 1000.0

    return f"""# HELP vllm_gpu_cache_usage_perc GPU KV cache usage percentage
# TYPE vllm_gpu_cache_usage_perc gauge
vllm_gpu_cache_usage_perc {cache_pct:.1f}

# HELP vllm_num_requests_running Number of requests currently running
# TYPE vllm_num_requests_running gauge
vllm_num_requests_running {metrics.running}

# HELP vllm_num_requests_waiting Number of requests waiting in queue
# TYPE vllm_num_requests_waiting gauge
vllm_num_requests_waiting {metrics.waiting}

# HELP vllm_time_to_first_token_seconds Time to first token
# TYPE vllm_time_to_first_token_seconds summary
vllm_time_to_first_token_seconds_sum {metrics.ttft_sum:.4f}
vllm_time_to_first_token_seconds_count {metrics.ttft_count}

# HELP vllm_time_per_output_token_seconds Time per output token
# TYPE vllm_time_per_output_token_seconds summary
vllm_time_per_output_token_seconds_sum {metrics.itl_sum:.4f}
vllm_time_per_output_token_seconds_count {metrics.itl_count}

# HELP vllm_request_success_total Total successful requests
# TYPE vllm_request_success_total counter
vllm_request_success_total {metrics.success_total}

# HELP vllm_prompt_tokens_total Total prompt tokens processed
# TYPE vllm_prompt_tokens_total counter
vllm_prompt_tokens_total {metrics.prompt_tokens_total}

# HELP vllm_generation_tokens_total Total generation tokens produced
# TYPE vllm_generation_tokens_total counter
vllm_generation_tokens_total {metrics.generation_tokens_total}

# HELP vllm_cache_hit_rate KV cache hit rate
# TYPE vllm_cache_hit_rate gauge
vllm_cache_hit_rate {hit_rate:.4f}
"""


@metrics_app.get("/health")
def metrics_health():
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import threading

    logger.info(f"Mock Inference Server starting")
    logger.info(f"  Model: {MODEL_NAME}")
    logger.info(f"  API port: {API_PORT}")
    logger.info(f"  Metrics port: {METRICS_PORT}")
    logger.info(f"  TTFT miss/hit: {TTFT_MEAN_MS}ms / {TTFT_HIT_MS}ms")
    logger.info(f"  ITL: {ITL_MEAN_MS}ms")
    logger.info(f"  Cache window: {CACHE_WINDOW}")

    def run_metrics():
        uvicorn.run(metrics_app, host="0.0.0.0", port=METRICS_PORT, log_level="warning")

    threading.Thread(target=run_metrics, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
