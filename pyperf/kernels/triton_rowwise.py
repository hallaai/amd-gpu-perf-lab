"""Row-wise fused kernels used in every transformer: softmax (attention) and RMSNorm (Llama-style
norm). One program per row: the row is loaded into registers once, reduced, normalized and written
once, so DRAM traffic is the minimum (read N + write N) instead of one round trip per PyTorch op.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


def _num_warps(block: int) -> int:
    # More warps for longer rows so each thread holds a manageable slice of the row in registers.
    return 4 if block < 2048 else 8 if block < 8192 else 16


@triton.jit
def _softmax_kernel(x_ptr, y_ptr, stride_x, stride_y, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)          # subtract the row max: exp never overflows
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    rows, cols = x2.shape
    y = torch.empty_like(x2)
    block = triton.next_power_of_2(cols)
    _softmax_kernel[(rows,)](x2, y, x2.stride(0), y.stride(0), cols, BLOCK=block, num_warps=_num_warps(block))
    return y.view_as(x)


def softmax_naive_torch(x: torch.Tensor) -> torch.Tensor:
    """Softmax spelled out in PyTorch ops: max, sub, exp, sum, div = 5 kernels, ~4 extra passes."""
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)   # accumulate in fp32 even for fp16 inputs
    tl.store(y_ptr + row * stride + offs, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    rows, cols = x2.shape
    y = torch.empty_like(x2)
    block = triton.next_power_of_2(cols)
    _rmsnorm_kernel[(rows,)](x2, weight, y, x2.stride(0), cols, eps, BLOCK=block, num_warps=_num_warps(block))
    return y.view_as(x)


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The usual eager implementation (as in Hugging Face Llama/Qwen): ~6 kernels."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)
