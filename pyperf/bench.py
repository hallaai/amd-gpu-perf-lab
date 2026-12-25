"""Timing, device facts and result files shared by every experiment.

Timing rules (why the numbers can be trusted):
  * GPU work is asynchronous: a Python timer around `y = f(x)` measures the launch, not the work.
    CUDA/HIP events are timestamps written by the GPU into its own queue, so end - start is GPU time.
  * Warm up first: the first calls pay for kernel compilation (Triton, torch.compile), cuBLAS
    heuristics, memory-pool growth and clock ramp-up.
  * Report the median of many runs; keep p10/p90 to show the spread.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

RESULTS_ROOT = Path(os.environ.get("RESULTS_DIR", Path(__file__).resolve().parents[1] / "results"))

# Vendor spec-sheet peaks (dense, no sparsity). Used only to express measurements as "% of peak".
# RDNA3 FP32 counts dual-issue, which compilers rarely achieve; treat its FP32 % with care.
PEAKS = {
    "T4": {"fp32_tflops": 8.1, "fp16_tflops": 65.0, "dram_gbps": 320.0},
    "V710": {"fp32_tflops": 27.65, "fp16_tflops": 55.0, "dram_gbps": 448.0},
    "A100": {"fp32_tflops": 19.5, "fp16_tflops": 312.0, "dram_gbps": 2039.0},
    "H100": {"fp32_tflops": 67.0, "fp16_tflops": 989.0, "dram_gbps": 3350.0},
    "MI300X": {"fp32_tflops": 163.4, "fp16_tflops": 1307.0, "dram_gbps": 5300.0},
}


def backend() -> str:
    return "hip" if torch.version.hip else "cuda"


def gpu_key(name: str | None = None) -> str:
    name = (name or torch.cuda.get_device_name(0)).upper()
    for key in PEAKS:
        if key in name:
            return key
    if "7461" in name or "RADEON PRO V" in name:
        return "V710"
    return name.split()[-1]


def peaks() -> dict:
    return PEAKS.get(gpu_key(), {"fp32_tflops": float("nan"), "fp16_tflops": float("nan"), "dram_gbps": float("nan")})


def device_info() -> dict:
    p = torch.cuda.get_device_properties(0)
    try:
        import triton
        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    return {
        "backend": backend(),
        "device": p.name,
        "gpu": gpu_key(p.name),
        "arch": getattr(p, "gcnArchName", None) or f"sm_{p.major}{p.minor}",
        "sm_or_cu_count": p.multi_processor_count,
        "memory_gb": round(p.total_memory / 1e9, 1),
        "torch": torch.__version__,
        "gpu_runtime": torch.version.hip or torch.version.cuda,
        "triton": triton_version,
    }


def bench(fn: Callable[[], object], warmup: int = 10, rep: int = 50, flush_l2: bool = False) -> dict:
    """Median/p10/p90 GPU milliseconds of fn() using per-iteration events."""
    # Larger than any last-level cache (V710: 54 MB Infinity Cache, MI300X: 256 MB), else "DRAM"
    # numbers are really cache numbers. Flush by READING it: a write-flush (zero_()) leaves dirty
    # lines whose write-back then runs during the kernel being timed.
    cache = torch.ones(128 * 1024 * 1024, dtype=torch.int32, device="cuda") if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        if cache is not None:
            cache.max()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {"ms": statistics.median(ms), "p10": ms[len(ms) // 10], "p90": ms[(len(ms) * 9) // 10]}


def wall_bench(fn: Callable[[], object], warmup: int = 3, rep: int = 20) -> dict:
    """Wall-clock per call, synchronizing at both ends: right for end-to-end steps that include
    CPU work (data loading, Python overhead) that GPU events would not see."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.cuda.synchronize()
    return {"ms": (time.perf_counter() - t0) * 1e3 / rep}


def results_dir() -> Path:
    tag = f"{backend()}_{gpu_key().lower()}"
    path = RESULTS_ROOT / tag
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(name: str, payload: dict | list) -> Path:
    out = results_dir() / f"{name}.json"
    body = {"device": device_info(), "results": payload}
    out.write_text(json.dumps(body, indent=2, default=str))
    print(f"saved {out}")
    return out


def table(rows: list[dict], cols: list[str]) -> str:
    """Plain-text table for the console log."""
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    head = "  ".join(c.ljust(widths[c]) for c in cols)
    lines = [head, "  ".join("-" * widths[c] for c in cols)]
    lines += ["  ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:.0f}"
    return "" if v is None else str(v)


def kernel_names(fn: Callable[[], object], top: int = 8) -> list[tuple[str, float]]:
    """Run fn under the profiler and return the GPU kernels it launched, by total device time (us)."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    rows = [(avg.key, self_device_us(avg)) for avg in prof.key_averages() if is_gpu_row(avg)]
    return sorted(rows, key=lambda kv: -kv[1])[:top]


def is_gpu_row(avg) -> bool:
    """True for rows that are GPU kernels/memcpys (ROCm builds also report them as DeviceType.CUDA)."""
    return str(getattr(avg, "device_type", "")).upper().endswith(("CUDA", "HIP"))


def self_device_us(avg) -> float:
    """Self GPU time of a profiler row; the attribute was renamed cuda_* -> device_* in PyTorch 2.4+."""
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(avg, attr, None)
        if v is not None:
            return float(v)
    return 0.0


def sort_key() -> str:
    """Sort key for prof.key_averages().table(): the old name warns or fails on newer PyTorch."""
    probe = torch.autograd.profiler_util.FunctionEventAvg()
    return "self_device_time_total" if hasattr(probe, "self_device_time_total") else "self_cuda_time_total"
