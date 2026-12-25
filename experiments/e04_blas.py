"""E04 - BLAS libraries vs your own kernels, and how PyTorch picks between them.

Levels: CUDA/HIP is the platform + language (any kernel, memory, streams). cuBLAS / rocBLAS /
hipBLASLt are ready-made kernels written in CUDA/HIP (and assembly), for linear algebra only.

  A  PyTorch calls BLAS for you: torch.matmul / @ / nn.Linear -> cuBLAS(Lt) on NVIDIA, rocBLAS or
     hipBLASLt on AMD. The kernel NAME (from the profiler) shows the library picked a different
     kernel for each shape: tile sizes, split-K for a long K, a GEMV for a single row.
  B  torch.backends.cuda.preferred_blas_library: cuBLAS vs cuBLASLt (rocBLAS vs hipBLASLt on AMD).
  C  Your own Triton GEMM vs the library on regular and awkward shapes.
  D  Fusion is where your own kernel wins: Linear + bias + GELU. Eager = GEMM, then a second kernel
     that re-reads C. Triton/CUTLASS = activation applied in registers before the single store.
  E  torch.compile(mode="max-autotune"): Inductor benchmarks cuBLAS against its Triton GEMM
     templates (with the epilogue fused) for your exact shape and keeps the winner. Log saved.
  F  TunableOp (PYTORCH_TUNABLEOP_ENABLED): PyTorch tries every BLAS solution for each GEMM shape
     (rocBLAS + hipBLASLt on AMD, cuBLAS + cuBLASLt on NVIDIA) and stores the fastest in a CSV.
Run: python -m experiments.e04_blas
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

from pyperf.bench import backend, bench, device_info, kernel_names, results_dir, save, table
from pyperf.kernels.triton_matmul import best_config, matmul

SHAPES = [  # (label, M, N, K, dtype)
    ("square 4096 fp16", 4096, 4096, 4096, torch.float16),
    ("square 4096 fp32", 4096, 4096, 4096, torch.float32),
    ("decode GEMV M=1", 1, 4096, 4096, torch.float16),
    ("small batch M=16", 16, 4096, 4096, torch.float16),
    ("odd 4095 fp16", 4095, 4095, 4095, torch.float16),
    ("long K (split-K) 256x256x65536", 256, 256, 65536, torch.float16),
    ("MLP up-proj 8192x4096x1024", 8192, 4096, 1024, torch.float16),
]


def tflops(m: int, n: int, k: int, ms: float) -> float:
    return 2 * m * n * k / (ms * 1e-3) / 1e12


def operands(m: int, n: int, k: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(0)
    return (torch.randn(m, k, device="cuda", dtype=dtype, generator=g),
            torch.randn(k, n, device="cuda", dtype=dtype, generator=g))


def part_a_kernels_per_shape() -> list[dict]:
    rows = []
    for label, m, n, k, dt in SHAPES:
        a, b = operands(m, n, k, dt)
        ms = bench(lambda: a @ b)["ms"]
        names = [name for name, _ in kernel_names(lambda: a @ b, top=3)]
        rows.append({"shape": label, "ms": ms, "tflops": tflops(m, n, k, ms), "blas_kernels": names})
    return rows


def part_b_blas_backends() -> list[dict]:
    api = getattr(torch.backends.cuda, "preferred_blas_library", None)
    if api is None:
        return [{"note": "preferred_blas_library not available in this PyTorch"}]
    default = str(api())
    rows = []
    for lib in ("cublas", "cublaslt", "ck"):   # on ROCm: cublas=rocBLAS, cublaslt=hipBLASLt, ck=Composable Kernel
        try:
            api(backend=lib)
        except Exception as exc:
            rows.append({"library": lib, "note": f"unavailable: {exc}"[:120]})
            continue
        for label, m, n, k, dt in SHAPES:
            if dt != torch.float16:
                continue
            a, b = operands(m, n, k, dt)
            try:
                ms = bench(lambda: a @ b)["ms"]
                rows.append({"library": lib, "active": str(api()), "shape": label, "ms": ms, "tflops": tflops(m, n, k, ms),
                             "kernel": kernel_names(lambda: a @ b, top=1)[0][0][:90]})
            except Exception as exc:
                rows.append({"library": lib, "shape": label, "note": f"failed: {exc}"[:120]})
    api(backend=default.split(".")[-1].lower())   # "_BlasBackend.Cublaslt" -> "cublaslt": restore the default
    return [{"default_library": default}] + rows


def part_c_triton_vs_blas() -> list[dict]:
    rows = []
    for label, m, n, k, dt in SHAPES:
        if dt != torch.float16:
            continue
        a, b = operands(m, n, k, dt)
        ref = a.float() @ b.float()
        out = matmul(a, b)                                     # first call autotunes this (M, N, K)
        ok = bool(torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-1 * (k / 4096) ** 0.5 + 1e-1))
        blas_ms, triton_ms = bench(lambda: a @ b)["ms"], bench(lambda: matmul(a, b))["ms"]
        rows.append({"shape": label, "blas_ms": blas_ms, "triton_ms": triton_ms, "triton_vs_blas": blas_ms / triton_ms,
                     "blas_tflops": tflops(m, n, k, blas_ms), "triton_tflops": tflops(m, n, k, triton_ms),
                     "allclose": ok, "triton_config": best_config()})
    return rows


def part_d_fused_epilogue() -> list[dict]:
    m, k, n = 8192, 1024, 4096
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    lin = torch.nn.Linear(k, n).cuda().half()
    wt = lin.weight.t()                                            # (K, N) view, no copy
    ref = F.gelu(lin(x).float(), approximate="tanh")
    eager = lambda: F.gelu(lin(x), approximate="tanh")
    fused = lambda: matmul(x, wt, lin.bias, act="gelu")
    compiled = torch.compile(eager)
    rows = []
    for name, fn in (("eager: cuBLAS/hipBLAS GEMM + GELU kernel", eager),
                     ("Triton GEMM with fused bias+GELU", fused),
                     ("torch.compile default", compiled)):
        out = fn()
        ms = bench(fn)["ms"]
        rows.append({"variant": name, "ms": ms, "tflops": tflops(m, n, k, ms),
                     "allclose": bool(torch.allclose(out.float(), ref, rtol=2e-2, atol=5e-2)),
                     "kernels": [nm[:70] for nm, _ in kernel_names(fn, top=4)]})
    return rows


_MAX_AUTOTUNE = r"""
import json, torch, torch.nn.functional as F
from pyperf.bench import bench, kernel_names
m, k, n = 8192, 1024, 4096
x = torch.randn(m, k, device="cuda", dtype=torch.float16)
lin = torch.nn.Linear(k, n).cuda().half()
f = torch.compile(lambda: F.gelu(lin(x), approximate="tanh"), mode="max-autotune-no-cudagraphs")
f()
ms = bench(f)["ms"]
print("RESULT_JSON " + json.dumps({"variant": "torch.compile max-autotune", "ms": ms,
      "tflops": 2*m*n*k/(ms*1e-3)/1e12, "kernels": [nm[:70] for nm, _ in kernel_names(f, top=4)]}))
"""


def part_e_max_autotune() -> list[dict]:
    env = dict(os.environ, TORCH_LOGS="+autotuning", PYTHONPATH=os.getcwd())
    proc = subprocess.run([sys.executable, "-c", _MAX_AUTOTUNE], env=env, capture_output=True, text=True, timeout=1800)
    log = proc.stdout + proc.stderr
    (results_dir() / "e04_max_autotune_log.txt").write_text(log)
    rows = [json.loads(line.split(" ", 1)[1]) for line in log.splitlines() if line.startswith("RESULT_JSON ")]
    choices = [ln.strip() for ln in log.splitlines() if "AUTOTUNE" in ln or ("ms" in ln and "%" in ln and len(ln) < 200)]
    return rows + [{"autotune_table": choices[:20]}] if rows else [{"note": "max-autotune failed", "tail": log[-800:]}]


def part_f_tunableop() -> list[dict]:
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None:
        return [{"note": "torch.cuda.tunable not available"}]
    shapes = [s for s in SHAPES if s[4] == torch.float16 and s[0] != "odd 4095 fp16"]
    before = {}
    for label, m, n, k, dt in shapes:
        a, b = operands(m, n, k, dt)
        before[label] = bench(lambda: a @ b)["ms"]
    csv_path = results_dir() / "e04_tunableop_results.csv"
    try:
        tun.enable(True)
        tun.tuning_enable(True)
        tun.set_max_tuning_iterations(30)
        tun.set_filename(str(csv_path))
        rows = []
        for label, m, n, k, dt in shapes:
            a, b = operands(m, n, k, dt)
            _ = a @ b                                           # tuning happens on the first call per shape
            torch.cuda.synchronize()
            after = bench(lambda: a @ b)["ms"]
            rows.append({"shape": label, "default_ms": before[label], "tunableop_ms": after,
                         "speedup": before[label] / after})
        # API drift: write_file() existed in early releases; PyTorch 2.14 has get_results() and writes
        # the CSV itself when the process exits.
        if hasattr(tun, "write_file"):
            tun.write_file()
        chosen = [", ".join(map(str, r)) for r in tun.get_results()] if hasattr(tun, "get_results") else []
    finally:
        tun.enable(False)
    return rows + [{"tuned_solutions": chosen[:12]}]


def main() -> None:
    print(device_info())
    out = {}
    for name, part in (("A_kernels_per_shape", part_a_kernels_per_shape), ("B_blas_backends", part_b_blas_backends),
                       ("C_triton_vs_blas", part_c_triton_vs_blas), ("D_fused_epilogue", part_d_fused_epilogue),
                       ("E_max_autotune", part_e_max_autotune), ("F_tunableop", part_f_tunableop)):
        try:
            out[name] = part()
        except Exception as exc:
            out[name] = [{"note": f"FAILED: {type(exc).__name__}: {exc}"[:300]}]
        print(f"\n== {name} ({backend()}) ==")
        for row in out[name]:
            print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    save("e04_blas", out)


if __name__ == "__main__":
    main()
