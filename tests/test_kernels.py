"""Correctness tests for every hand-written kernel against PyTorch references (GPU required).

Each test covers awkward sizes on purpose: non-power-of-two lengths (masking paths), a single row,
and padding-only bags (the divide-by-zero guard).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed")
import torch.nn.functional as F  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")


@pytest.mark.parametrize("n", [1, 1000, 1024, 1_000_003])
def test_add_and_fused_relu(n: int) -> None:
    from pyperf.kernels.triton_basic import add, eager_scale_bias_relu, fused_scale_bias_relu

    x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    assert torch.allclose(add(x, y), x + y)
    # Not bit-identical, by design: the fused kernel computes x*scale+b as one FMA (one rounding),
    # eager PyTorch rounds after the multiply and again after the add. Measured on V710: max 1 ulp
    # (4.8e-7 at 4.16), and results next to zero can land on either side of the ReLU. Hence atol.
    assert torch.allclose(fused_scale_bias_relu(x, y, 0.7), eager_scale_bias_relu(x, y, 0.7), atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 7), (33, 1000), (128, 4096), (4, 16384)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_softmax(shape: tuple[int, int], dtype: torch.dtype) -> None:
    from pyperf.kernels.triton_rowwise import softmax

    x = torch.randn(*shape, device="cuda", dtype=dtype) * 5
    out = softmax(x)
    assert torch.allclose(out.float(), torch.softmax(x.float(), -1), atol=2e-3)
    assert torch.allclose(out.float().sum(-1), torch.ones(shape[0], device="cuda"), atol=1e-2)  # invariant


@pytest.mark.parametrize("shape", [(1, 896), (77, 1000), (64, 4096)])
def test_rmsnorm_triton_and_cuda_ext(shape: tuple[int, int]) -> None:
    from pyperf.kernels.cuda_ext import rmsnorm_cuda
    from pyperf.kernels.triton_rowwise import rmsnorm, rmsnorm_torch

    x = torch.randn(*shape, device="cuda", dtype=torch.float16)
    w = torch.randn(shape[1], device="cuda", dtype=torch.float16)
    ref = rmsnorm_torch(x, w).float()
    assert torch.allclose(rmsnorm(x, w).float(), ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(rmsnorm_cuda(x, w).float(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("mnk", [(128, 128, 128), (1, 256, 512), (100, 300, 70), (512, 512, 1024)])
@pytest.mark.parametrize("act", ["none", "relu", "gelu"])
def test_triton_matmul_epilogue(mnk: tuple[int, int, int], act: str) -> None:
    from pyperf.kernels.triton_matmul import matmul

    m, n, k = mnk
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    bias = torch.randn(n, device="cuda", dtype=torch.float16)
    ref = a.float() @ b.float() + bias.float()
    ref = {"none": ref, "relu": torch.relu(ref), "gelu": F.gelu(ref, approximate="tanh")}[act]
    out = matmul(a, b, bias, act=act).float()
    assert torch.allclose(out, ref, atol=0.1 * (k / 128) ** 0.5, rtol=2e-2)


def test_embedding_bag_forward_backward_and_padding() -> None:
    from pyperf.kernels.triton_embbag import embedding_bag_mean

    V, D = 1000, 72                                      # D not a power of two: masked columns
    ids = torch.randint(1, V, (37, 19), device="cuda")
    ids[:, 10:] = 0                                      # padding tail
    ids[5] = 0                                           # a bag with only padding -> must give zeros, not NaN
    w = torch.randn(V, D, device="cuda", requires_grad=True)
    out = embedding_bag_mean(ids, w)
    ref = F.embedding_bag(ids, w, mode="mean", padding_idx=0)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.isfinite(out).all() and torch.count_nonzero(out[5]) == 0
    g = torch.randn_like(out)
    (gw,) = torch.autograd.grad(out, w, g)
    (gref,) = torch.autograd.grad(ref, w, g)
    assert torch.allclose(gw, gref, atol=1e-5)
    assert torch.count_nonzero(gw[0]) == 0               # padding row receives no gradient
