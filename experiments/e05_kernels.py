"""E05 - our Triton kernels against PyTorch eager, PyTorch's built-in kernels and torch.compile.

  softmax         rows=8192, cols 1024/4096/16384, fp16. Memory-bound: the ceiling is read + write
                  of the tensor once; report achieved GB/s.
  embedding bag   B=2048 bags of up to 64 ids from a 200k x 128 fp32 table: forward and
                  forward+backward for nn.Embedding + masked mean, nn.EmbeddingBag, our Triton
                  kernel and torch.compile.
Run: python -m experiments.e05_kernels
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from pyperf.bench import bench, device_info, peaks, save, table
from pyperf.kernels.triton_embbag import embedding_bag_mean
from pyperf.kernels.triton_rowwise import softmax, softmax_naive_torch
from pyperf.models import make_text_data


def softmax_rows() -> list[dict]:
    rows = []
    compiled = torch.compile(softmax_naive_torch)
    for cols in (1024, 4096, 16384):
        x = torch.randn(8192, cols, device="cuda", dtype=torch.float16)
        ref = torch.softmax(x.float(), dim=-1)
        for name, fn in (("torch.softmax", lambda: torch.softmax(x, dim=-1)),
                         ("naive torch (5 ops)", lambda: softmax_naive_torch(x)),
                         ("Triton fused", lambda: softmax(x)),
                         ("torch.compile(naive)", lambda: compiled(x))):
            ok = bool(torch.allclose(fn().float(), ref, atol=2e-3))
            ms = bench(fn, flush_l2=True)["ms"]
            gbps = 2 * x.numel() * 2 / (ms * 1e-3) / 1e9
            rows.append({"op": f"softmax 8192x{cols}", "variant": name, "ms": ms, "gbps": gbps,
                         "pct_peak_bw": 100 * gbps / peaks()["dram_gbps"], "allclose": ok})
    return rows


def embbag_rows() -> list[dict]:
    V, D = 200_000, 128
    ids = make_text_data(2048, V, 64, seed=0)[0].cuda()
    w = torch.randn(V, D, device="cuda")
    w[0] = 0
    bag = torch.nn.EmbeddingBag(V, D, mode="mean", padding_idx=0).cuda()
    with torch.no_grad():
        bag.weight.copy_(w)

    def masked_mean(weight):
        emb = F.embedding(ids, weight, padding_idx=0)
        mask = (ids != 0).unsqueeze(-1).float()
        return (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)

    compiled = torch.compile(masked_mean)
    impls = {
        "Embedding + masked mean": lambda wt: masked_mean(wt),
        "nn.EmbeddingBag": lambda wt: F.embedding_bag(ids, wt, mode="mean", padding_idx=0),
        "Triton fused bag": lambda wt: embedding_bag_mean(ids, wt),
        "torch.compile(masked mean)": lambda wt: compiled(wt),
    }
    wr = w.clone().requires_grad_(True)
    ref = masked_mean(wr)
    g_out = torch.randn_like(ref)
    ref_grad = torch.autograd.grad(ref, wr, g_out)[0]
    rows = []
    for name, fn in impls.items():
        wp = w.clone().requires_grad_(True)
        out = fn(wp)
        grad = torch.autograd.grad(out, wp, g_out)[0]
        ok = bool(torch.allclose(out, ref, atol=1e-4) and torch.allclose(grad, ref_grad, atol=1e-4))
        with torch.no_grad():
            fwd_ms = bench(lambda: fn(w))["ms"]
        both_ms = bench(lambda: torch.autograd.grad(fn(wp), wp, g_out))["ms"]
        rows.append({"op": "embedding bag 2048x64 from 200k x 128", "variant": name, "fwd_ms": fwd_ms,
                     "fwd_bwd_ms": both_ms, "allclose_out_and_grad": ok})
    return rows


def main() -> None:
    print(device_info())
    sm, eb = softmax_rows(), embbag_rows()
    print(table(sm, ["op", "variant", "ms", "gbps", "pct_peak_bw", "allclose"]))
    print(table(eb, ["variant", "fwd_ms", "fwd_bwd_ms", "allclose_out_and_grad"]))
    save("e05_kernels", {"softmax": sm, "embedding_bag": eb})


if __name__ == "__main__":
    main()
