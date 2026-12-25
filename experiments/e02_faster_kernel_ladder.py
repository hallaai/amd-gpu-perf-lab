"""E02 - "how to pick a faster kernel", six common steps, each measured on a real op.

  1  ready-made fused op   attention: textbook (4 kernels, T x T scores in DRAM) vs F.scaled_dot_product_attention
  2  algorithm autotuning  3x3 convolution: cudnn.benchmark False vs True (cuDNN on NVIDIA, MIOpen on AMD)
  3  lower precision       4096^3 GEMM: fp32 vs TF32 flag vs fp16 (tensor cores / matrix cores)
  4  torch.compile         a GELU-MLP block with bias + residual + LayerNorm: eager vs compiled (fusion)
  5  own Triton kernel     RMSNorm: eager PyTorch vs Triton
  6  own CUDA/HIP C++      RMSNorm: the same op as a C++ extension (hipified automatically on ROCm)

Every comparison is timed twice: with torch.utils.benchmark.Timer (the common tutorial way) and with GPU
events (pyperf.bench), and checked with torch.allclose against the slow version.
Run: python -m experiments.e02_faster_kernel_ladder
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.utils.benchmark as benchmark

from pyperf.bench import bench, device_info, save, table
from pyperf.kernels.cuda_ext import rmsnorm_cuda
from pyperf.kernels.triton_rowwise import rmsnorm, rmsnorm_torch


def timer_ms(fn) -> float:
    """The tutorial way: torch.utils.benchmark synchronizes the GPU and warms up for you."""
    return benchmark.Timer(stmt="fn()", globals={"fn": fn}).blocked_autorange(min_run_time=0.5).median * 1e3


def compare(step: str, name: str, fn, ref=None, rtol=1e-2, atol=1e-2) -> dict:
    out = fn()
    ok = None if ref is None else bool(torch.allclose(out.float(), ref.float(), rtol=rtol, atol=atol))
    return {"step": step, "variant": name, "ms_events": bench(fn)["ms"], "ms_timer": timer_ms(fn), "allclose": ok}


def step1_attention() -> list[dict]:
    B, H, T, Dh = 8, 12, 1024, 64
    q, k, v = (torch.randn(B, H, T, Dh, device="cuda", dtype=torch.float16) for _ in range(3))
    mask = torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool))

    def textbook():
        s = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)
        return torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1) @ v

    ref = textbook()
    rows = [compare("1 fused op", "attention textbook", textbook),
            compare("1 fused op", "F.scaled_dot_product_attention", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), ref)]
    if torch.version.hip:
        rows.append(_sdpa_aotriton_subprocess())
    return rows


_SDPA_SNIPPET = r'''
import json, torch, torch.nn.functional as F
from pyperf.bench import bench, kernel_names
q, k, v = (torch.randn(8, 12, 1024, 64, device="cuda", dtype=torch.float16) for _ in range(3))
f = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("JSON " + json.dumps({"ms": bench(f)["ms"], "kernels": [n[:60] for n, _ in kernel_names(f, top=2)]}))
'''


def _sdpa_aotriton_subprocess() -> dict:
    """On RDNA3, PyTorch's fused SDPA kernels (AOTriton flash / mem-efficient) are off by default and
    SDPA silently falls back to the unfused math path. The switch is read once at start-up, so it
    has to be measured in a fresh process."""
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="1", PYTHONPATH=os.getcwd())
    proc = subprocess.run([sys.executable, "-c", _SDPA_SNIPPET], env=env, capture_output=True, text=True, timeout=600)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("JSON ")), None)
    if line is None:
        return {"step": "1 fused op", "variant": "SDPA + AOTriton flag: FAILED", "note": proc.stderr[-300:]}
    res = json.loads(line[5:])
    return {"step": "1 fused op", "variant": "SDPA + TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1", "ms_events": res["ms"],
            "ms_timer": None, "allclose": None, "kernels": res["kernels"]}


def step2_conv() -> list[dict]:
    conv = torch.nn.Conv2d(64, 64, 3, padding=1).cuda().half()
    x = torch.randn(32, 64, 56, 56, device="cuda", dtype=torch.float16)
    rows = []
    with torch.inference_mode():
        ref = conv(x)
        for flag in (False, True):
            torch.backends.cudnn.benchmark = flag
            rows.append(compare("2 autotune", f"conv3x3 cudnn.benchmark={flag}", lambda: conv(x), ref))
    torch.backends.cudnn.benchmark = False
    return rows


def step3_precision() -> list[dict]:
    n = 4096
    a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    ref = a @ b
    rows = [compare("3 precision", "matmul fp32", lambda: a @ b, ref, rtol=1e-3, atol=1e-2)]
    torch.backends.cuda.matmul.allow_tf32 = True          # only Ampere+/MI300 have TF32/XF32 paths
    rows.append(compare("3 precision", "matmul fp32 allow_tf32=True", lambda: a @ b, ref, rtol=5e-2, atol=5e-1))
    torch.backends.cuda.matmul.allow_tf32 = False
    ah, bh = a.half(), b.half()
    rows.append(compare("3 precision", "matmul fp16", lambda: ah @ bh, ref, rtol=5e-2, atol=5e-1))
    for r in rows:
        r["tflops"] = 2 * n ** 3 / (r["ms_events"] * 1e-3) / 1e12
    return rows


class Block(torch.nn.Module):
    def __init__(self, d: int = 1024) -> None:
        super().__init__()
        self.fc1, self.fc2, self.ln = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d), torch.nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x + self.fc2(F.gelu(self.fc1(x), approximate="tanh")) * 0.5)


def step4_compile() -> list[dict]:
    blk = Block().cuda().half()
    x = torch.randn(8, 512, 1024, device="cuda", dtype=torch.float16)
    fast = torch.compile(blk)
    with torch.inference_mode():
        ref = blk(x)
        return [compare("4 torch.compile", "block eager", lambda: blk(x)),
                compare("4 torch.compile", "block torch.compile", lambda: fast(x), ref, rtol=2e-2, atol=2e-2)]


def step5_6_rmsnorm() -> list[dict]:
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    w = torch.randn(4096, device="cuda", dtype=torch.float16)
    ref = rmsnorm_torch(x, w)
    rows = [compare("5 Triton", "rmsnorm eager torch", lambda: rmsnorm_torch(x, w)),
            compare("5 Triton", "rmsnorm Triton", lambda: rmsnorm(x, w), ref),
            compare("6 C++ ext", "rmsnorm CUDA/HIP C++ extension", lambda: rmsnorm_cuda(x, w), ref)]
    if hasattr(F, "rms_norm"):
        rows.append(compare("5 Triton", "F.rms_norm (built-in)", lambda: F.rms_norm(x, (4096,), w, 1e-6), ref))
    for r in rows:
        r["gbps"] = 2 * x.numel() * 2 / (r["ms_events"] * 1e-3) / 1e9     # read x + write y, fp16
    return rows


def main() -> None:
    print(device_info())
    rows = []
    for step in (step1_attention, step2_conv, step3_precision, step4_compile, step5_6_rmsnorm):
        try:
            rows += step()
        except Exception as exc:  # report and continue: one missing backend must not hide the rest
            rows.append({"step": step.__name__, "variant": f"FAILED: {type(exc).__name__}: {exc}"[:160]})
        print(table(rows[-4:], ["step", "variant", "ms_events", "ms_timer", "allclose", "tflops", "gbps"]))
    save("e02_faster_kernel_ladder", rows)


if __name__ == "__main__":
    main()
