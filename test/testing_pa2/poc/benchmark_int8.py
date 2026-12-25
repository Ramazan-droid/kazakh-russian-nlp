"""Week 4 PoC Benchmark: FP32 vs Dynamic INT8 XLM-RoBERTa-base CPU Cascade.

Evaluates Risk R-01 (ADR-02, NFR-01, NFR-07):
  Can a two-model sequential XLM-RoBERTa-base cascade with PyTorch dynamic INT8
  quantization achieve p95 inference latency <= 2.0 s for inputs up to 1,000
  characters on local CPU hardware while keeping peak RSS memory < 80% of total
  host RAM?

Usage:
  python poc/benchmark_int8.py --samples data/poc_samples.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

DEFAULT_MODEL_NAME = "FacebookAI/xlm-roberta-base"
DEFAULT_SEED = 42
LATENCY_TARGET_S = 2.0
RAM_LIMIT_FRACTION = 0.80


def set_deterministic_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds for reproducibility (NFR-06)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_process_memory_gb() -> tuple[float, float]:
    """Return (current_rss_gb, peak_rss_gb) for the current process."""
    mem = psutil.Process(os.getpid()).memory_info()
    rss_gb = mem.rss / (1024**3)
    # Windows exposes peak_wset (peak working set); fallback to rss on other OSes.
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    peak_gb = max(mem.rss, peak_bytes) / (1024**3)
    return rss_gb, peak_gb


def get_system_info() -> dict[str, Any]:
    """Collect hardware and software environment metadata."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "torch_num_threads": torch.get_num_threads(),
        "total_ram_gb": round(vm.total / (1024**3), 3),
        "available_ram_gb_at_start": round(vm.available / (1024**3), 3),
        "ram_80pct_threshold_gb": round((vm.total / (1024**3)) * RAM_LIMIT_FRACTION, 3),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "quantized_engine": torch.backends.quantized.engine,
        "supported_quantized_engines": list(torch.backends.quantized.supported_engines),
    }


def load_tokenizer_and_models(
    model_name: str, quantize_int8: bool
) -> tuple[Any, torch.nn.Module, torch.nn.Module, float, int]:
    """Load tokenizer + Model 1 (Token LID/CS) + Model 2 (Sentiment) on CPU.

    When quantize_int8=True, models are loaded and dynamically quantized one at
    a time (with explicit GC between stages) to avoid simultaneously holding
    both unquantized FP32 copies and both quantized INT8 copies in RAM.

    Returns:
      (tokenizer, model1, model2, load_and_quantize_s, quantized_linear_count)
    """
    t0 = time.perf_counter()

    def _load(cls: Any, **kwargs: Any) -> Any:
        try:
            return cls.from_pretrained(model_name, local_files_only=True, **kwargs)
        except OSError:
            return cls.from_pretrained(model_name, **kwargs)

    tokenizer = _load(AutoTokenizer)

    model1 = _load(AutoModelForTokenClassification, num_labels=3)
    model1.eval()
    if quantize_int8:
        model1 = torch.ao.quantization.quantize_dynamic(
            model1, {torch.nn.Linear}, dtype=torch.qint8
        )
        gc.collect()

    model2 = _load(AutoModelForSequenceClassification, num_labels=3)
    model2.eval()
    if quantize_int8:
        model2 = torch.ao.quantization.quantize_dynamic(
            model2, {torch.nn.Linear}, dtype=torch.qint8
        )
        gc.collect()

    quantized_linear_count = 0
    if quantize_int8:
        for m in (model1, model2):
            for mod in m.modules():
                if isinstance(mod, torch.ao.nn.quantized.dynamic.Linear):
                    quantized_linear_count += 1

    elapsed = time.perf_counter() - t0
    return tokenizer, model1, model2, elapsed, quantized_linear_count


def run_single_cascade(
    text: str,
    tokenizer: Any,
    model1: torch.nn.Module,
    model2: torch.nn.Module | None,
    max_length: int = 512,
) -> tuple[float, int]:
    """Execute one sequential inference pass (Model 1 -> optional Model 2).

    Returns:
      (latency_seconds, token_count)
    """
    t0 = time.perf_counter()
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    token_count = int(encoded["input_ids"].shape[1])
    with torch.inference_mode():
        _out1 = model1(**encoded)
        if model2 is not None:
            _out2 = model2(**encoded)
    latency_s = time.perf_counter() - t0
    return latency_s, token_count


def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    """Compute descriptive latency statistics in seconds."""
    arr = np.array(latencies, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min_s": round(float(np.min(arr)), 4),
        "mean_s": round(float(np.mean(arr)), 4),
        "p50_s": round(float(np.percentile(arr, 50)), 4),
        "p90_s": round(float(np.percentile(arr, 90)), 4),
        "p95_s": round(float(np.percentile(arr, 95)), 4),
        "max_s": round(float(np.max(arr)), 4),
    }


def run_phase(
    phase: str,
    samples: list[dict[str, Any]],
    model_name: str,
    seed: int,
    max_length: int,
) -> dict[str, Any]:
    """Run an isolated benchmark phase ('fp32' or 'int8') in its own process."""
    set_deterministic_seed(seed)
    quantize_int8 = phase == "int8"

    tokenizer, model1, model2, load_time_s, quantized_layers = load_tokenizer_and_models(
        model_name=model_name,
        quantize_int8=quantize_int8,
    )

    # Warmup pass (first inference compiles/primes CPU caches & thread pool)
    warmup_text = samples[0]["text"]
    warmup_infer_s, _ = run_single_cascade(
        warmup_text, tokenizer, model1, model2, max_length=max_length
    )

    peak_rss_gb = 0.0
    per_sample_records: list[dict[str, Any]] = []
    latencies: list[float] = []

    for item in samples:
        lat_s, tok_len = run_single_cascade(
            item["text"], tokenizer, model1, model2, max_length=max_length
        )
        latencies.append(lat_s)
        cur_rss, proc_peak = get_process_memory_gb()
        peak_rss_gb = max(peak_rss_gb, cur_rss, proc_peak)
        per_sample_records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "char_length": len(item["text"]),
                "token_length": tok_len,
                "latency_s": round(lat_s, 4),
            }
        )

    by_category: dict[str, dict[str, float]] = {}
    for cat in ("kk", "ru", "mixed", "unsupported"):
        cat_lats = [r["latency_s"] for r in per_sample_records if r["category"] == cat]
        if cat_lats:
            by_category[cat] = summarize_latencies(cat_lats)

    cur_rss_end, proc_peak_end = get_process_memory_gb()
    peak_rss_gb = max(peak_rss_gb, cur_rss_end, proc_peak_end)
    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    stats = summarize_latencies(latencies)

    phase_result: dict[str, Any] = {
        "configuration": (
            "INT8 Dynamic Quantized (2x XLM-R-base)"
            if quantize_int8
            else "FP32 Baseline (2x XLM-R-base)"
        ),
        "phase": phase,
        "load_and_quantize_time_s": round(load_time_s, 4),
        "warmup_inference_time_s": round(warmup_infer_s, 4),
        "warmup_time_s": round(load_time_s + warmup_infer_s, 4),
        "quantized_linear_layers": quantized_layers,
        "latency": stats,
        "by_category": by_category,
        "current_rss_gb": round(cur_rss_end, 4),
        "peak_rss_gb": round(peak_rss_gb, 4),
        "peak_rss_pct_of_host_ram": round((peak_rss_gb / total_ram_gb) * 100.0, 2),
        "target_latency_met": bool(stats["p95_s"] <= LATENCY_TARGET_S),
        "target_ram_met": bool(peak_rss_gb < total_ram_gb * RAM_LIMIT_FRACTION),
        "per_sample": per_sample_records,
    }

    if quantize_int8:
        # Also evaluate Gated Skip (Unsupported Text, INT8): Model 1 only, Model 2 skipped (BR-02)
        unsupported_samples = [s for s in samples if s["category"] == "unsupported"]
        gated_lats: list[float] = []
        gated_records: list[dict[str, Any]] = []
        for item in unsupported_samples:
            lat_s, tok_len = run_single_cascade(
                item["text"], tokenizer, model1, None, max_length=max_length
            )
            gated_lats.append(lat_s)
            gated_records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "char_length": len(item["text"]),
                    "token_length": tok_len,
                    "latency_s": round(lat_s, 4),
                }
            )
        cur_rss_gate, proc_peak_gate = get_process_memory_gb()
        gated_peak_gb = max(peak_rss_gb, cur_rss_gate, proc_peak_gate)
        gated_stats = summarize_latencies(gated_lats)

        # Realistic mixed-traffic 50-request gated cascade: 45 supported (M1+M2) + 5 unsupported (M1 only)
        realistic_50_lats = [
            r["latency_s"] for r in per_sample_records if r["category"] != "unsupported"
        ] + gated_lats
        realistic_50_stats = summarize_latencies(realistic_50_lats)

        phase_result["gated_skip_unsupported"] = {
            "configuration": "Gated Skip (Unsupported Text, INT8)",
            "warmup_time_s": None,
            "latency": gated_stats,
            "peak_rss_gb": round(gated_peak_gb, 4),
            "peak_rss_pct_of_host_ram": round((gated_peak_gb / total_ram_gb) * 100.0, 2),
            "target_latency_met": bool(gated_stats["p95_s"] <= LATENCY_TARGET_S),
            "target_ram_met": bool(gated_peak_gb < total_ram_gb * RAM_LIMIT_FRACTION),
            "per_sample": gated_records,
        }
        phase_result["realistic_gated_50_requests"] = {
            "description": "45 supported texts (Model 1 + Model 2, INT8) + 5 unsupported texts (Model 1 only, gated skip)",
            "latency": realistic_50_stats,
            "target_latency_met": bool(realistic_50_stats["p95_s"] <= LATENCY_TARGET_S),
        }

    return phase_result


def invoke_isolated_phase(
    phase: str,
    samples_path: Path,
    model_name: str,
    seed: int,
    max_length: int,
) -> dict[str, Any]:
    """Run one phase in a clean Python subprocess for uncontaminated RSS RAM measurements."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--samples",
        str(samples_path),
        "--model-name",
        model_name,
        "--seed",
        str(seed),
        "--max-length",
        str(max_length),
        "--phase",
        phase,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Parse JSON emitted on the last non-empty stdout line prefixed with RESULT_JSON:
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(
        f"Phase '{phase}' did not emit RESULT_JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def print_summary_table(results: dict[str, Any]) -> None:
    """Print Table 11-aligned benchmark results to stdout."""
    fp32 = results["fp32_baseline"]
    int8 = results["int8_quantized"]
    gated = results["gated_skip_unsupported"]
    comp = results["comparison"]

    print("\n=== Week 4 PoC Benchmark Results (Table 11 Format) ===")
    header = (
        f"{'Configuration':<42} | {'Warmup (s)':>10} | {'p50 (s)':>8} | "
        f"{'p95 (s)':>8} | {'Peak RSS (GB)':>13} | {'Target Met?':>11}"
    )
    print(header)
    print("-" * len(header))

    def fmt_row(name: str, warmup: float | None, p50: float, p95: float, ram: float, met: bool) -> str:
        w_str = "N/A" if warmup is None else f"{warmup:.3f}"
        return (
            f"{name:<42} | {w_str:>10} | {p50:>8.4f} | {p95:>8.4f} | "
            f"{ram:>13.3f} | {('Yes' if met else 'No'):>11}"
        )

    print(
        fmt_row(
            fp32["configuration"],
            fp32["warmup_time_s"],
            fp32["latency"]["p50_s"],
            fp32["latency"]["p95_s"],
            fp32["peak_rss_gb"],
            fp32["target_latency_met"],
        )
    )
    print(
        fmt_row(
            int8["configuration"],
            int8["warmup_time_s"],
            int8["latency"]["p50_s"],
            int8["latency"]["p95_s"],
            int8["peak_rss_gb"],
            int8["target_latency_met"],
        )
    )
    print(
        fmt_row(
            gated["configuration"],
            gated["warmup_time_s"],
            gated["latency"]["p50_s"],
            gated["latency"]["p95_s"],
            gated["peak_rss_gb"],
            gated["target_latency_met"],
        )
    )
    print("-" * len(header))
    print(
        f"INT8 Speedup vs FP32 -> p50: {comp['p50_speedup_ratio']:.2f}x | "
        f"p95: {comp['p95_speedup_ratio']:.2f}x | mean: {comp['mean_speedup_ratio']:.2f}x"
    )
    print(
        f"Peak RSS RAM Reduction -> FP32: {fp32['peak_rss_gb']:.3f} GB -> "
        f"INT8: {int8['peak_rss_gb']:.3f} GB ({comp['ram_reduction_gb']:+.3f} GB, "
        f"{comp['ram_reduction_pct']:+.1f}%)"
    )
    print(
        f"Gated Skip Speedup on Unsupported Texts (vs full INT8): "
        f"{comp['gated_skip_p95_speedup_vs_int8']:.2f}x"
    )
    print(f"Overall PoC Verdict: {comp['poc_verdict']} ({comp['engineering_decision']})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark FP32 vs Dynamic INT8 XLM-RoBERTa-base CPU cascade."
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("data/poc_samples.json"),
        help="Path to JSON file containing 50 PoC benchmark texts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("poc/benchmark_results.json"),
        help="Path to write structured JSON benchmark output.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokenizer maximum sequence length.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        choices=["all", "fp32", "int8"],
        default="all",
        help="Internal phase selector; default 'all' runs isolated subprocesses.",
    )
    args = parser.parse_args()

    samples_bytes = args.samples.read_bytes()
    samples = json.loads(samples_bytes.decode("utf-8"))
    samples_sha256 = hashlib.sha256(samples_bytes).hexdigest()

    if args.phase in ("fp32", "int8"):
        phase_res = run_phase(
            phase=args.phase,
            samples=samples,
            model_name=args.model_name,
            seed=args.seed,
            max_length=args.max_length,
        )
        print("RESULT_JSON:" + json.dumps(phase_res, ensure_ascii=False))
        return

    print(f"Running isolated FP32 baseline benchmark on {len(samples)} samples...")
    fp32_res = invoke_isolated_phase(
        "fp32", args.samples, args.model_name, args.seed, args.max_length
    )

    print(f"Running isolated INT8 dynamic quantized benchmark on {len(samples)} samples...")
    int8_full = invoke_isolated_phase(
        "int8", args.samples, args.model_name, args.seed, args.max_length
    )

    gated_res = int8_full.pop("gated_skip_unsupported")
    realistic_50_res = int8_full.pop("realistic_gated_50_requests")

    p50_speedup = fp32_res["latency"]["p50_s"] / max(int8_full["latency"]["p50_s"], 1e-9)
    p95_speedup = fp32_res["latency"]["p95_s"] / max(int8_full["latency"]["p95_s"], 1e-9)
    mean_speedup = fp32_res["latency"]["mean_s"] / max(int8_full["latency"]["mean_s"], 1e-9)
    ram_reduction_gb = fp32_res["peak_rss_gb"] - int8_full["peak_rss_gb"]
    ram_reduction_pct = (ram_reduction_gb / max(fp32_res["peak_rss_gb"], 1e-9)) * 100.0

    # Compare gated skip on unsupported texts against full INT8 on those same unsupported texts
    unsup_full_int8_p95 = int8_full["by_category"]["unsupported"]["p95_s"]
    gated_speedup = unsup_full_int8_p95 / max(gated_res["latency"]["p95_s"], 1e-9)

    poc_passed = bool(int8_full["target_latency_met"] and int8_full["target_ram_met"])
    if poc_passed:
        decision = (
            "PASS: Proceed with PyTorch dynamic INT8 two-model XLM-RoBERTa-base cascade; "
            "reduce Risk R-01 probability to 1 (low)."
        )
    else:
        decision = (
            "FAIL: Trigger Risk R-01 Contingency Plan (Section 5.4) — export models to "
            "ONNX Runtime INT8 or switch to a distilled multilingual encoder."
        )

    char_lengths = [len(s["text"]) for s in samples]
    final_results: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_name": args.model_name,
            "seed": args.seed,
            "max_length": args.max_length,
            "samples_file": str(args.samples),
            "samples_sha256": samples_sha256,
            "sample_count": len(samples),
            "sample_char_length_min": min(char_lengths),
            "sample_char_length_max": max(char_lengths),
            "sample_char_length_mean": round(float(np.mean(char_lengths)), 1),
            "success_criteria": {
                "p95_latency_max_s": LATENCY_TARGET_S,
                "peak_rss_max_fraction_of_host_ram": RAM_LIMIT_FRACTION,
            },
        },
        "system_info": get_system_info(),
        "fp32_baseline": fp32_res,
        "int8_quantized": int8_full,
        "gated_skip_unsupported": gated_res,
        "realistic_gated_50_requests": realistic_50_res,
        "comparison": {
            "p50_speedup_ratio": round(p50_speedup, 3),
            "p95_speedup_ratio": round(p95_speedup, 3),
            "mean_speedup_ratio": round(mean_speedup, 3),
            "ram_reduction_gb": round(ram_reduction_gb, 4),
            "ram_reduction_pct": round(ram_reduction_pct, 2),
            "gated_skip_p95_speedup_vs_int8": round(gated_speedup, 3),
            "poc_verdict": "PASS" if poc_passed else "FAIL",
            "engineering_decision": decision,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(final_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print_summary_table(final_results)
    print(f"\nSaved full benchmark results to: {args.output}")


if __name__ == "__main__":
    main()
