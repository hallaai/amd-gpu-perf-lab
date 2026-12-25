"""E03 - the classic Triton tutorial, measured: add kernel, then relu(x * scale + b) as
  (a) eager PyTorch: 3 kernels (mul, add, relu), 2 temporaries written to and re-read from DRAM
  (b) hand-written fused Triton kernel: 1 kernel, read x and b once, write y once
  (c) torch.compile: Inductor generates (b) for you; the generated Triton source is saved
The profiler lists the kernels each version launches, and the bytes moved per second show why fusion
wins for memory-bound chains. Run: python -m experiments.e03_fusion
"""
from __future__ import annotations

import os
import subprocess
import sys

import torch

from pyperf.bench import bench, device_info, kernel_names, peaks, results_dir, save, table
from pyperf.kernels.triton_basic import add, eager_scale_bias_relu, fused_scale_bias_relu

N = 64 * 1024 * 1024  # 64 Mi floats = 256 MiB per tensor, far larger than any cache

_CODEGEN_SNIPPET = """
import torch
def f(x, b, scale):
    return torch.relu(x * scale + b)
g = torch.compile(f)
x = torch.randn(1 << 20, device="cuda"); b = torch.randn(1 << 20, device="cuda")
g(x, b, 0.5); torch.cuda.synchronize()
"""


def main() -> None:
    print(device_info())
    x = torch.randn(N, device="cuda")
    y = torch.randn(N, device="cuda")
    assert torch.allclose(add(x, y), x + y), "Triton add disagrees with torch"

    b, scale = torch.randn(N, device="cuda"), 0.5
    ref = eager_scale_bias_relu(x, b, scale)
    compiled = torch.compile(eager_scale_bias_relu)
    variants = {
        "eager torch (3 kernels)": lambda: eager_scale_bias_relu(x, b, scale),
        "Triton fused (hand-written)": lambda: fused_scale_bias_relu(x, b, scale),
        "torch.compile (generated Triton)": lambda: compiled(x, b, scale),
    }
    min_bytes = 3 * N * 4  # the unavoidable traffic: read x, read b, write y
    rows = []
    for name, fn in variants.items():
        assert torch.allclose(fn(), ref), name
        ms = bench(fn, flush_l2=True)["ms"]
        kernels = kernel_names(fn)
        rows.append({"variant": name, "ms": ms, "kernels": len(kernels),
                     "useful_gbps": min_bytes / (ms * 1e-3) / 1e9,
                     "pct_peak_bw": 100 * min_bytes / (ms * 1e-3) / 1e9 / peaks()["dram_gbps"],
                     "kernel_names": [k for k, _ in kernels]})
    rows.append({"variant": "add (Triton, tutorial example)", "ms": bench(lambda: add(x, y), flush_l2=True)["ms"]})
    print(table(rows, ["variant", "ms", "kernels", "useful_gbps", "pct_peak_bw"]))
    for r in rows[:3]:
        print(f"  {r['variant']}: {r['kernel_names']}")

    # What torch.compile generated: run a fresh process with TORCH_LOGS=output_code (a useful tip).
    env = dict(os.environ, TORCH_LOGS="output_code")
    proc = subprocess.run([sys.executable, "-c", _CODEGEN_SNIPPET], env=env, capture_output=True, text=True, timeout=600)
    code_file = results_dir() / "e03_inductor_output_code.txt"
    code_file.write_text(proc.stdout + proc.stderr)
    print(f"generated code saved to {code_file} ({len(proc.stderr.splitlines())} lines)")
    save("e03_fusion", rows)


if __name__ == "__main__":
    main()
