"""Triton GEMM with a fused epilogue: C = act(A @ B + bias).

Why this kernel matters (the "BLAS vs your own kernel" story):
  * cuBLAS / rocBLAS / hipBLASLt are hand-tuned GEMMs. For a plain large matmul they are hard to beat.
  * But a linear layer is GEMM + bias + activation. Eager PyTorch runs the GEMM (writes C to DRAM),
    then a second kernel reads C, adds bias, applies GELU, writes it again. The fused kernel applies
    bias + activation to the accumulator tile while it is still in registers: one write of C.
  * cuBLASLt/hipBLASLt have a few built-in epilogues (bias, ReLU, GELU) for exactly this reason;
    Triton/CUTLASS let you fuse anything.

Structure (same as the official Triton tutorial and Inductor's mm template):
  each program computes a BLOCK_M x BLOCK_N tile of C, walking K in BLOCK_K steps; tl.dot lowers to
  tensor-core MMA on NVIDIA and WMMA/MFMA matrix instructions on AMD. GROUP_M reorders tiles so
  neighbouring programs reuse the same A rows from L2 ("tile swizzling").
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 1}, num_stages=2, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 4}, num_stages=2, num_warps=2),
]


@triton.jit
def _gelu_tanh(x):
    # GELU, tanh approximation (as F.gelu(approximate="tanh")); tanh(z) = 2*sigmoid(2z) - 1 keeps it
    # in portable Triton ops (no vendor libdevice).
    z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + (2.0 * tl.sigmoid(2.0 * z) - 1.0))


@triton.autotune(configs=_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, bias_ptr, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                   HAS_BIAS: tl.constexpr, ACT: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % group) % size_m)
    pid_n = (pid % group) // size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ---- fused epilogue: still in registers ----
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    if ACT == "relu":
        acc = tl.maximum(acc, 0.0)
    elif ACT == "gelu":
        acc = _gelu_tanh(acc)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def matmul(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None, act: str = "none") -> torch.Tensor:
    """act(a @ b + bias) with a: (M, K), b: (K, N). Any strides (so b can be weight.T without a copy)."""
    assert a.shape[1] == b.shape[0], "inner dimensions differ"
    assert act in ("none", "relu", "gelu")
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _matmul_kernel[grid](a, b, c, bias if bias is not None else a, M, N, K,
                         a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                         HAS_BIAS=bias is not None, ACT=act)
    return c


def best_config() -> str:
    """The autotuner's choice for the last (M, N, K) it saw, for the logs."""
    cfg = _matmul_kernel.best_config
    return str(cfg) if cfg is not None else "n/a"
