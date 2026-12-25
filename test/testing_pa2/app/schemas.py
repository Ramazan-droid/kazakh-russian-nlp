"""Pydantic v2 request and response schemas enforcing FR-06, FR-07, BR-03, SEC-04."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator


class AnalyzeRequest(BaseModel):
    """Input payload for POST /api/v1/analyze (BR-03: 1..1,000 chars after strip)."""

    model_config = ConfigDict(extra="forbid")

    text: StrictStr = Field(
        ...,
        description="UTF-8 Kazakh, Russian, or mixed Kazakh-Russian text (1..1,000 chars after whitespace strip).",
    )

    @field_validator("text")
    @classmethod
    def validate_text_bounds(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 1:
            raise ValueError("Input text must contain at least 1 non-whitespace character.")
        if len(stripped) > 1000:
            raise ValueError("Input text must not exceed 1,000 Unicode characters after trimming.")
        return stripped


class TokenPrediction(BaseModel):
    """Per-token language identification / code-switching prediction."""

    token: str
    label: Literal["kk", "ru", "other"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class SentimentPrediction(BaseModel):
    """Sentence-level sentiment polarity prediction (three strict classes)."""

    label: Literal["positive", "negative", "neutral"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    """Structured JSON output for POST /api/v1/analyze (FR-06, BR-01, BR-02)."""

    request_id: str
    language: Literal["kk", "ru", "mixed", "unsupported"]
    code_switched: bool
    tokens: list[TokenPrediction]
    sentiment: SentimentPrediction | None
    status: Literal["ok", "unsupported_language"]
    latency_ms: float = Field(..., ge=0.0)
    cached: bool


class HealthResponse(BaseModel):
    """Health check contract for GET /health (NFR-04)."""

    status: Literal["ok"]
    models_loaded: bool
    queue_depth: int = Field(..., ge=0)


class ValidationErrorDetail(BaseModel):
    """Sanitized validation error item omitting raw user text (SEC-01, FR-07)."""

    loc: list[str]
    type: str
    msg: str


class SafeErrorResponse(BaseModel):
    """Structured error body guaranteed to omit submitted user text (SEC-01, R-07)."""

    request_id: str
    error: str
    details: list[ValidationErrorDetail] = Field(default_factory=list)
