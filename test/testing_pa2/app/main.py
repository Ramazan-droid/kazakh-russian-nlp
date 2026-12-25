"""FastAPI thin end-to-end application (Week 4 KRN-103).

Exposes:
  - GET  /health
  - POST /api/v1/analyze

Enforces:
  - FR-01, FR-05, FR-06, FR-07
  - BR-01, BR-02, BR-03, BR-04
  - SEC-01 (zero-persistence privacy + custom RequestValidationError handler)
  - SEC-04 (strict Pydantic schema validation before inference)
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.logging_utils import MetadataLogger
from app.pipeline import CascadePipeline
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    SafeErrorResponse,
    ValidationErrorDetail,
)


def create_app(
    pipeline: CascadePipeline | None = None,
    metadata_logger: MetadataLogger | None = None,
    log_file: Path | str | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for tests."""
    app = FastAPI(
        title="Kazakh-Russian Cascaded NLP API",
        version="0.1.0-week4",
        description=(
            "Sequential gated two-model NLP service for Kazakh-Russian Language "
            "Identification, Code-Switching Detection, and Sentiment Analysis."
        ),
    )

    app.state.pipeline = pipeline or CascadePipeline()
    app.state.metadata_logger = metadata_logger or MetadataLogger(log_file=log_file)

    @app.exception_handler(RequestValidationError)
    async def safe_validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return HTTP 422 while stripping raw user input text (FR-07, SEC-01, R-07)."""
        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        sanitized_details: list[ValidationErrorDetail] = []
        for err in exc.errors():
            loc_parts = [str(part) for part in err.get("loc", ())]
            err_type = str(err.get("type", "validation_error"))
            # Avoid echoing user input or raw JSON fragments in error messages.
            raw_msg = str(err.get("msg", "Invalid request payload."))
            if err_type == "json_invalid":
                safe_msg = "Malformed JSON request body."
            else:
                safe_msg = raw_msg
            sanitized_details.append(
                ValidationErrorDetail(loc=loc_parts, type=err_type, msg=safe_msg)
            )

        body = SafeErrorResponse(
            request_id=request_id,
            error="validation_error",
            details=sanitized_details,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        http_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
        app.state.metadata_logger.log_request(
            request_id=request_id,
            endpoint=request.url.path,
            http_status=http_422,
            latency_ms=latency_ms,
            char_length=None,
            cached=False,
        )
        return JSONResponse(
            status_code=http_422,
            content=body.model_dump(),
        )

    @app.exception_handler(Exception)
    async def safe_generic_exception_handler(
        request: Request, _exc: Exception
    ) -> JSONResponse:
        """Prevent accidental raw user payload leakage on unexpected 500 errors."""
        request_id = str(uuid.uuid4())
        app.state.metadata_logger.log_request(
            request_id=request_id,
            endpoint=request.url.path,
            http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            latency_ms=0.0,
            char_length=None,
            cached=False,
        )
        body = SafeErrorResponse(
            request_id=request_id,
            error="internal_server_error",
            details=[],
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
        )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        pipe: CascadePipeline = app.state.pipeline
        return HealthResponse(
            status="ok",
            models_loaded=pipe.models_loaded,
            queue_depth=pipe.queue_depth,
        )

    @app.post("/api/v1/analyze", response_model=AnalyzeResponse, tags=["NLP Analysis"])
    async def analyze_text(payload: AnalyzeRequest) -> AnalyzeResponse:
        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        pipe: CascadePipeline = app.state.pipeline

        result = pipe.analyze(payload.text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        app.state.metadata_logger.log_request(
            request_id=request_id,
            endpoint="/api/v1/analyze",
            http_status=status.HTTP_200_OK,
            latency_ms=latency_ms,
            char_length=len(payload.text),
            cached=result.cached,
            language=result.language,
        )

        return AnalyzeResponse(
            request_id=request_id,
            language=result.language,
            code_switched=result.code_switched,
            tokens=result.tokens,
            sentiment=result.sentiment,
            status=result.status,
            latency_ms=latency_ms,
            cached=result.cached,
        )

    return app


app = create_app()
