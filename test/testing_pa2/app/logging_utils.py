"""Zero-persistence metadata-only logger enforcing SEC-01 and ADR-03."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MetadataLogger:
    """Logs strictly non-PII request metadata; never persists user input text."""

    def __init__(self, log_file: Path | str | None = None) -> None:
        default_path = Path(os.getenv("METADATA_LOG_PATH", "logs/metadata.log"))
        self.log_file = Path(log_file) if log_file is not None else default_path
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("krn_metadata")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False

    def log_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        http_status: int,
        latency_ms: float,
        char_length: int | None = None,
        cached: bool | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Append one metadata-only JSON line to the audit log."""
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "endpoint": endpoint,
            "char_length": char_length,
            "latency_ms": round(float(latency_ms), 3),
            "http_status": int(http_status),
            "cached": cached,
            "language": language,
        }
        line = json.dumps(record, ensure_ascii=False)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return record
