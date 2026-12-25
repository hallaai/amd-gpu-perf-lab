"""Fused "embedding lookup + masked mean" (an EmbeddingBag) with forward and backward in Triton.

The notebook model (examples/torch_embeddings.ipynb) does:
    emb = embedding(ids)            # materializes a (B, L, D) tensor in DRAM
    out = masked_mean(emb, ids)     # reads it back, multiplies by a mask, sums, divides
The fused kernel gathers each needed table row straight into registers and accumulates the mean, so
the (B, L, D) intermediate never exists. Backward scatters grad/len into the table rows with atomic
adds - the same thing recommender-system frameworks (TorchRec/FBGEMM) do in CUDA.

Atomics are why the backward is not bit-reproducible: float additions to a hot row (frequent token)
arrive in a different order each run.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(ids_ptr, w_ptr, out_ptr, cnt_ptr, L, D, stride_ids, stride_w, stride_out,
         PAD: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    dblk = tl.program_id(1)
    offs_d = dblk * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    cnt = tl.zeros([BLOCK_L], dtype=tl.float32)
    for l0 in range(0, L, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        lmask = offs_l < L
        ids = tl.load(ids_ptr + b * stride_ids + offs_l, mask=lmask, other=PAD)
        valid = (ids != PAD) & lmask
        rows = tl.load(w_ptr + ids[:, None].to(tl.int64) * stride_w + offs_d[None, :],
                       mask=valid[:, None] & dmask[None, :], other=0.0)
        acc += tl.sum(rows.to(tl.float32), axis=0)
        cnt += valid.to(tl.float32)
    n = tl.maximum(tl.sum(cnt, axis=0), 1.0)
    tl.store(out_ptr + b * stride_out + offs_d, acc / n, mask=dmask)
    if dblk == 0:
        tl.store(cnt_ptr + b, n)


@triton.jit
def _bwd(ids_ptr, gout_ptr, cnt_ptr, gw_ptr, L, D, stride_ids, stride_gout, stride_gw,
         PAD: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    dblk = tl.program_id(1)
    offs_d = dblk * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D
    g = tl.load(gout_ptr + b * stride_gout + offs_d, mask=dmask, other=0.0).to(tl.float32) / tl.load(cnt_ptr + b)
    for l0 in range(0, L, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        lmask = offs_l < L
        ids = tl.load(ids_ptr + b * stride_ids + offs_l, mask=lmask, other=PAD)
        valid = (ids != PAD) & lmask
        upd = tl.zeros([BLOCK_L, BLOCK_D], dtype=tl.float32) + g[None, :]
        tl.atomic_add(gw_ptr + ids[:, None].to(tl.int64) * stride_gw + offs_d[None, :], upd,
                      mask=valid[:, None] & dmask[None, :])


def _blocks(D: int) -> tuple[int, int]:
    return 16, min(128, triton.next_power_of_2(D))


class _EmbBagMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids: torch.Tensor, weight: torch.Tensor, pad: int) -> torch.Tensor:
        B, L = ids.shape
        D = weight.shape[1]
        out = torch.empty((B, D), device=weight.device, dtype=torch.float32)
        cnt = torch.empty((B,), device=weight.device, dtype=torch.float32)
        bl, bd = _blocks(D)
        _fwd[(B, triton.cdiv(D, bd))](ids, weight, out, cnt, L, D, ids.stride(0), weight.stride(0), out.stride(0),
                                      PAD=pad, BLOCK_L=bl, BLOCK_D=bd)
        ctx.save_for_backward(ids, cnt)
        ctx.shape, ctx.pad = weight.shape, pad
        return out.to(weight.dtype)

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        ids, cnt = ctx.saved_tensors
        B, L = ids.shape
        V, D = ctx.shape
        gout = gout.contiguous()
        gw = torch.zeros((V, D), device=gout.device, dtype=torch.float32)
        bl, bd = _blocks(D)
        _bwd[(B, triton.cdiv(D, bd))](ids, gout, cnt, gw, L, D, ids.stride(0), gout.stride(0), gw.stride(0),
                                      PAD=ctx.pad, BLOCK_L=bl, BLOCK_D=bd)
        return None, gw, None


def embedding_bag_mean(ids: torch.Tensor, weight: torch.Tensor, pad: int = 0) -> torch.Tensor:
    """Mean of weight[ids[b, l]] over non-pad positions l, for each row b. ids: (B, L) int, weight: (V, D)."""
    return _EmbBagMean.apply(ids.contiguous(), weight, pad)
