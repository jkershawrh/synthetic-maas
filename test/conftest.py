"""
Synthetic MaaS Test Suite — Shared Fixtures

Tests run against a live mock-inference server. Start it before running:
    python mock-inference/mock_server.py

Or set MOCK_API_URL / MOCK_METRICS_URL to point at a running instance.
"""

import os
import pytest

MOCK_API_URL = os.getenv("MOCK_API_URL", "http://localhost:8081")
MOCK_METRICS_URL = os.getenv("MOCK_METRICS_URL", "http://localhost:9090")
LITELLM_URL = os.getenv("LITELLM_URL", "")
LITELLM_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-synthetic-maas-demo")


@pytest.fixture
def mock_api():
    return MOCK_API_URL


@pytest.fixture
def mock_metrics():
    return MOCK_METRICS_URL


@pytest.fixture
def litellm_api():
    if not LITELLM_URL:
        pytest.skip("LITELLM_URL not set — skipping LiteLLM proxy tests")
    return LITELLM_URL


@pytest.fixture
def litellm_key():
    return LITELLM_KEY
