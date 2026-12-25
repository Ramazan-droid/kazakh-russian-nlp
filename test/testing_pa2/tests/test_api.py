"""Automated pytest suite for Week 4 thin FastAPI slice (KRN-104).

Covers:
  - AT-01: Valid mixed-language API request & OpenAPI/Pydantic schema (FR-01, FR-06)
  - AT-05: Invalid & boundary inputs, <10 ms rejection, 0 enqueued jobs (FR-07, BR-03, SEC-04)
  - AT-09: Repeated text SHA-256 LRU caching (NFR-03, BR-04)
  - AT-10: Zero-persistence canary privacy audit on valid & invalid payloads (SEC-01, R-07)
  - BR-01: Code-switching flag derivation across kk, ru, mixed, unsupported
  - BR-02 & FR-05: Sequential cascade execution and sentiment gating
  - NFR-05: Modular BaseNLPModel.predict() swap without editing other model
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline import (
    BaseNLPModel,
    CascadePipeline,
    SentimentModelStub,
    TokenLIDCSModelStub,
)
from app.schemas import AnalyzeResponse, HealthResponse, SentimentPrediction, TokenPrediction


@pytest.fixture()
def api_env(tmp_path: Path):
    """Create an isolated FastAPI app, pipeline, and metadata log file per test."""
    log_file = tmp_path / "metadata.log"
    pipeline = CascadePipeline()
    app = create_app(pipeline=pipeline, log_file=log_file)
    client = TestClient(app)
    return client, pipeline, log_file


def test_health_endpoint(api_env) -> None:
    client, _pipeline, _log_file = api_env
    resp = client.get("/health")
    assert resp.status_code == 200
    parsed = HealthResponse(**resp.json())
    assert parsed.status == "ok"
    assert parsed.models_loaded is True
    assert parsed.queue_depth == 0


def test_at01_valid_mixed_language_request_and_schema(api_env) -> None:
    client, _pipeline, _log_file = api_env
    text = "Бүгінгі лекция вообще крутая болды, преподаватель бәрін четко түсіндірді!"
    resp = client.post("/api/v1/analyze", json={"text": text})
    assert resp.status_code == 200

    parsed = AnalyzeResponse(**resp.json())
    assert parsed.language == "mixed"
    assert parsed.code_switched is True
    assert parsed.status == "ok"
    assert parsed.sentiment is not None
    assert parsed.sentiment.label in {"positive", "negative", "neutral"}
    assert len(parsed.tokens) > 0
    assert parsed.cached is False

    # Verify OpenAPI 3.1 schema is published and documents /api/v1/analyze
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    openapi_doc = openapi_resp.json()
    assert "/api/v1/analyze" in openapi_doc["paths"]
    assert "/health" in openapi_doc["paths"]


@pytest.mark.parametrize(
    ("text", "expected_lang", "expected_cs", "expect_sentiment"),
    [
        ("Бүгінгі дәріс өте пайдалы болды!", "kk", False, True),
        ("Отличный курс, лекции очень понятные!", "ru", False, True),
        ("Бүгінгі лекция вообще крутая болды!", "mixed", True, True),
        ("Hello world 12345 testing English only!", "unsupported", False, False),
    ],
)
def test_br01_code_switching_flag_derivation(
    api_env, text: str, expected_lang: str, expected_cs: bool, expect_sentiment: bool
) -> None:
    client, _pipeline, _log_file = api_env
    resp = client.post("/api/v1/analyze", json={"text": text})
    assert resp.status_code == 200
    data = resp.json()
    assert data["language"] == expected_lang
    assert data["code_switched"] is expected_cs
    if expect_sentiment:
        assert data["sentiment"] is not None
        assert data["status"] == "ok"
    else:
        assert data["sentiment"] is None
        assert data["status"] == "unsupported_language"


def test_br02_fr05_sentiment_gating_skips_model2_on_unsupported(api_env) -> None:
    client, pipeline, _log_file = api_env
    token_model = pipeline.token_model
    sentiment_model = pipeline.sentiment_model
    assert isinstance(token_model, TokenLIDCSModelStub)
    assert isinstance(sentiment_model, SentimentModelStub)

    resp = client.post("/api/v1/analyze", json={"text": "Order #98451230: English text only."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == "unsupported"
    assert body["code_switched"] is False
    assert body["sentiment"] is None
    assert body["status"] == "unsupported_language"

    # Strictly verify Model 1 ran once and Model 2 was NEVER invoked
    assert token_model.call_count == 1
    assert sentiment_model.call_count == 0


def test_fr05_sequential_execution_order(tmp_path: Path) -> None:
    execution_order: list[str] = []

    class SpyTokenModel(BaseNLPModel):
        def predict(self, text: str) -> list[TokenPrediction]:
            execution_order.append("model_1")
            return [TokenPrediction(token="сәлем", label="kk", confidence=0.99)]

    class SpySentimentModel(BaseNLPModel):
        def predict(self, text: str) -> SentimentPrediction:
            execution_order.append("model_2")
            return SentimentPrediction(label="positive", confidence=0.91)

    pipeline = CascadePipeline(
        token_model=SpyTokenModel(), sentiment_model=SpySentimentModel()
    )
    app = create_app(pipeline=pipeline, log_file=tmp_path / "meta.log")
    client = TestClient(app)

    resp = client.post("/api/v1/analyze", json={"text": "Сәлем!"})
    assert resp.status_code == 200
    assert execution_order == ["model_1", "model_2"]


def test_at05_invalid_and_boundary_inputs(api_env) -> None:
    client, pipeline, _log_file = api_env

    # Valid lower boundary: 1 character
    resp_1 = client.post("/api/v1/analyze", json={"text": "ә"})
    assert resp_1.status_code == 200

    # Valid upper boundary: exactly 1,000 characters
    resp_1000 = client.post("/api/v1/analyze", json={"text": "ә" * 1000})
    assert resp_1000.status_code == 200
    jobs_after_valid = pipeline.enqueued_jobs_count
    assert jobs_after_valid == 2

    # Invalid cases: 0 chars, whitespace-only, 1,001 chars, non-string, missing field, extra field
    invalid_payloads = [
        {"text": ""},
        {"text": "    \t\n   "},
        {"text": "ә" * 1001},
        {"text": 12345},
        {"text": None},
        {"text": ["list", "not", "str"]},
        {},
        {"text": "Сәлем", "unexpected": "field"},
    ]

    # Warm up FastAPI exception handler once before timing check
    for payload in invalid_payloads:
        t0 = time.perf_counter()
        resp = client.post("/api/v1/analyze", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 422, f"Expected 422 for payload={payload}"
        body = resp.json()
        assert body["error"] == "validation_error"
        assert "request_id" in body
        assert elapsed_ms < 50.0  # generous upper bound for CI; verify median < 10 ms below

    # Malformed JSON check
    t0 = time.perf_counter()
    malformed_resp = client.post(
        "/api/v1/analyze",
        content=b'{"text": "broken json',
        headers={"Content-Type": "application/json"},
    )
    malformed_ms = (time.perf_counter() - t0) * 1000.0
    assert malformed_resp.status_code == 422
    assert malformed_ms < 50.0

    # SEC-04: Measure repeated invalid rejection latency (must be < 10 ms)
    timings_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        r = client.post("/api/v1/analyze", json={"text": "x" * 1001})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        assert r.status_code == 422
    assert sorted(timings_ms)[len(timings_ms) // 2] < 10.0

    # 0 invalid inputs reached the inference pipeline
    assert pipeline.enqueued_jobs_count == jobs_after_valid


def test_at09_br04_sha256_lru_cache(api_env) -> None:
    client, pipeline, _log_file = api_env
    text = "Қонақүй таза, сервис отличный болды!"
    expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    r1 = client.post("/api/v1/analyze", json={"text": text})
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert pipeline.enqueued_jobs_count == 1

    # BR-04: Cache key is exact SHA-256 hex digest; raw text never stored as key
    cache_keys = pipeline.cache.keys()
    assert cache_keys == [expected_hash]
    assert text not in cache_keys

    # Second identical request served from memory cache in < 200 ms without re-running models
    t0 = time.perf_counter()
    r2 = client.post("/api/v1/analyze", json={"text": text})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["language"] == r1.json()["language"]
    assert r2.json()["sentiment"] == r1.json()["sentiment"]
    assert pipeline.enqueued_jobs_count == 1
    assert elapsed_ms < 200.0


def test_at10_sec01_canary_privacy_audit(api_env) -> None:
    client, _pipeline, log_file = api_env
    canary = "CANARY_SECRET_USER_TEXT_9918273645"

    # 1. Valid request containing canary
    r_valid = client.post("/api/v1/analyze", json={"text": f"Сәлем {canary} привет"})
    assert r_valid.status_code == 200

    # 2. Invalid oversized request (>1,000 chars) containing canary
    r_oversized = client.post(
        "/api/v1/analyze", json={"text": f"{canary} " + ("ә" * 1010)}
    )
    assert r_oversized.status_code == 422
    assert canary not in r_oversized.text

    # 3. Malformed JSON request containing canary
    r_malformed = client.post(
        "/api/v1/analyze",
        content=f'{{"text": "{canary}'.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert r_malformed.status_code == 422
    assert canary not in r_malformed.text

    # 4. Metadata log file must exist, contain structured metadata, and ZERO occurrences of canary
    assert log_file.exists()
    raw_log_contents = log_file.read_text(encoding="utf-8")
    assert canary not in raw_log_contents
    lines = [json.loads(line) for line in raw_log_contents.strip().splitlines()]
    assert len(lines) == 3
    assert [entry["http_status"] for entry in lines] == [200, 422, 422]
    for entry in lines:
        assert "request_id" in entry
        assert "latency_ms" in entry
        assert "text" not in entry


def test_nfr05_independent_model_replacement(tmp_path: Path) -> None:
    """Swapping Model 2 behind BaseNLPModel.predict() requires 0 edits to Model 1."""

    class SwappedSentimentModel(BaseNLPModel):
        model_version = "swapped-sentiment-v2"

        def predict(self, text: str) -> SentimentPrediction:
            return SentimentPrediction(label="negative", confidence=0.99)

    pipeline = CascadePipeline(
        token_model=TokenLIDCSModelStub(),
        sentiment_model=SwappedSentimentModel(),
    )
    app = create_app(pipeline=pipeline, log_file=tmp_path / "swap.log")
    client = TestClient(app)

    resp = client.post("/api/v1/analyze", json={"text": "Бүгінгі дәріс өте жақсы болды!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["language"] == "kk"
    assert body["sentiment"] == {"label": "negative", "confidence": 0.99}
