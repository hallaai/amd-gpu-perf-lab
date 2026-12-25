"""Two introductory Triton kernels, runnable.

Triton's model: you write ONE program that processes a BLOCK of elements; the grid launches many
copies of it; `tl.program_id(0)` says which block this copy owns. Inside the block the compiler maps
the work onto threads, vectorizes loads and decides how to use registers - the things you do by hand
in CUDA/HIP.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # the element indices this block owns
    mask = offs < n                            # the last block may run past the end
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor, block: int = 1024) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
    return out


@triton.jit
def fused_scale_bias_relu_kernel(x_ptr, b_ptr, out_ptr, scale, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)       # one read of x
    b = tl.load(b_ptr + offs, mask=mask)       # one read of b
    y = tl.maximum(x * scale + b, 0.0)         # multiply, add, ReLU in registers
    tl.store(out_ptr + offs, y, mask=mask)     # one write


def fused_scale_bias_relu(x: torch.Tensor, b: torch.Tensor, scale: float, block: int = 1024) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    fused_scale_bias_relu_kernel[(triton.cdiv(n, block),)](x, b, out, scale, n, BLOCK=block)
    return out


def eager_scale_bias_relu(x: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    """What plain PyTorch runs: three kernels, two temporaries round-tripping through DRAM."""
    return torch.relu(x * scale + b)
