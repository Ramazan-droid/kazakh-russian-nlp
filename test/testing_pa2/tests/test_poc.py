"""Automated PoC assertions for Week 4 INT8 CPU benchmark (KRN-102).

Verifies:
  - data/poc_samples.json composition (50 texts: 15 kk, 15 ru, 15 mixed, 5 unsupported)
    and character bounds (50..1,000 chars).
  - poc/benchmark_results.json schema, quantization integrity, latency/memory
    measurements, gated-skip behavior, and verdict consistency.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

SAMPLES_PATH = Path("data/poc_samples.json")
RESULTS_PATH = Path("poc/benchmark_results.json")


def test_poc_dataset_composition_and_bounds() -> None:
    assert SAMPLES_PATH.exists(), "data/poc_samples.json must exist."
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    assert len(samples) == 50

    counts = Counter(item["category"] for item in samples)
    assert counts == {"kk": 15, "ru": 15, "mixed": 15, "unsupported": 5}

    for item in samples:
        text = item["text"]
        assert isinstance(text, str)
        assert 50 <= len(text) <= 1000, f"Sample {item['id']} out of [50, 1000]: len={len(text)}"


def test_poc_results_exist_and_valid_schema() -> None:
    assert RESULTS_PATH.exists(), (
        "poc/benchmark_results.json not found. Run: "
        "python poc/benchmark_int8.py --samples data/poc_samples.json"
    )
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    for key in (
        "metadata",
        "system_info",
        "fp32_baseline",
        "int8_quantized",
        "gated_skip_unsupported",
        "comparison",
    ):
        assert key in results, f"Missing top-level key '{key}' in benchmark results."

    assert results["metadata"]["sample_count"] == 50
    assert results["metadata"]["seed"] == 42


def test_int8_quantization_actually_applied() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert results["fp32_baseline"]["quantized_linear_layers"] == 0
    assert results["int8_quantized"]["quantized_linear_layers"] > 0


def test_poc_latency_memory_and_gating_assertions() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    fp32 = results["fp32_baseline"]
    int8 = results["int8_quantized"]
    gated = results["gated_skip_unsupported"]
    comp = results["comparison"]
    sys_info = results["system_info"]

    # All 50 samples evaluated for FP32 and INT8; 5 unsupported for gated skip
    assert fp32["latency"]["count"] == 50
    assert int8["latency"]["count"] == 50
    assert gated["latency"]["count"] == 5

    # INT8 dynamic quantization must improve CPU p95 and mean latency over FP32
    assert int8["latency"]["p95_s"] < fp32["latency"]["p95_s"]
    assert comp["p95_speedup_ratio"] > 1.0
    assert comp["mean_speedup_ratio"] > 1.0

    # Gated skip (Model 1 only) must be faster than full 2-model INT8 on unsupported texts
    unsup_full_p95 = int8["by_category"]["unsupported"]["p95_s"]
    assert gated["latency"]["p95_s"] < unsup_full_p95
    assert comp["gated_skip_p95_speedup_vs_int8"] > 1.2

    # Memory feasibility: Peak RSS of INT8 process stays well below 80% of total host RAM
    assert int8["peak_rss_gb"] < sys_info["ram_80pct_threshold_gb"]
    assert int8["target_ram_met"] is True

    # Verdict consistency with pre-defined criterion (p95 <= 2.0 s AND peak RSS < 80% RAM)
    expected_pass = (int8["latency"]["p95_s"] <= 2.0) and int8["target_ram_met"]
    assert comp["poc_verdict"] == ("PASS" if expected_pass else "FAIL")
