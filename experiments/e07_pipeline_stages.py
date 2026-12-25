"""E07 - the num_stages sweet spot (software pipelining) and num_warps, measured on a Triton GEMM.

What is being swept:
  num_stages  how many K-tiles of A and B the kernel keeps "in flight" in shared memory (LDS on AMD).
              1 = no pipelining: load a tile, wait, compute, load the next one.
              2 = double buffering: while tile k is multiplied, tile k+1 is already being loaded.
              s = (s-1) tiles prefetched ahead. More stages hide more memory latency, but each stage
              costs one more (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N)*bytes of shared memory, so fewer
              workgroups fit on a compute unit (lower occupancy), and past the hardware limit
              (64 KB LDS per workgroup on RDNA3) the kernel does not compile at all.
  num_warps   how many warps (NVIDIA: 32 threads) / wavefronts (AMD: 32 on RDNA wave32, 64 on CDNA)
              execute one Triton program, i.e. one output tile. More warps = more threads to share the
              tile's work and more independent instructions to hide latency, but more registers per
              workgroup and more synchronisation.

Every config is compiled separately (no autotuner) so the compile-time resource numbers
(shared bytes, registers, spills) can be recorded next to the time. Configs are timed in several
shuffled rounds and the median of the round medians is kept: this virtualized GPU varies ~20%.
Run: python -m experiments.e07_pipeline_stages
"""
from __future__ import annotations

import random
import statistics

import torch
import triton
import triton.language as tl

from pyperf.bench import bench, save, table

SHAPES = [  # (label, M, N, K)  - all fp16 in, fp32 accumulate
    ("square 4096", 4096, 4096, 4096),
    ("MLP up-proj 8192x4096x1024", 8192, 4096, 1024),
    ("long K 256x256x65536", 256, 256, 65536),
]
TILES = [  # (BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
    (128, 128, 32, 4),
    (128, 128, 64, 4),
    (64, 64, 64, 4),
    (128, 128, 32, 8),
]
STAGES = [1, 2, 3, 4, 5]
WARPS = [1, 2, 4, 8, 16]
ROUNDS = 3


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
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
    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):   # the loop the compiler software-pipelines
        a = tl.load(a_ptrs)                    # shapes here are tile multiples: no masks needed
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * sak
        b_ptrs += BLOCK_K * sbk
    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc.to(tl.float16))


def _tflops(m, n, k, ms):
    return 2 * m * n * k / (ms * 1e-3) / 1e12


def _launcher(a, b, c, bm, bn, bk, warps, stages):
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    group = 8 if m >= 8 * bm else 1

    def run():
        return _mm[grid](a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                         c.stride(0), c.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group,
                         num_warps=warps, num_stages=stages)
    return run, grid[0]


def _compile(run) -> dict:
    """First launch compiles; returns resource metadata or the compiler's refusal."""
    try:
        ck = run()
        torch.cuda.synchronize()
    except Exception as e:  # triton.runtime.errors.OutOfResources and friends
        msg = str(e).splitlines()[0][:160]
        return {"ok": False, "error": type(e).__name__ + ": " + msg}
    md = getattr(ck, "metadata", None)
    return {"ok": True, "shared_bytes": getattr(md, "shared", None),
            "regs": getattr(ck, "n_regs", None), "spills": getattr(ck, "n_spills", None)}


def _sweep(cases: list[dict], tensors: dict) -> list[dict]:
    """Compile every case, then time all compiled ones in ROUNDS shuffled rounds."""
    runs = {}
    for c in cases:
        a, b, out = tensors[c["shape"]]
        run, programs = _launcher(a, b, out, c["BLOCK_M"], c["BLOCK_N"], c["BLOCK_K"], c["num_warps"], c["num_stages"])
        c.update(programs=programs, **_compile(run))
        if c["ok"]:
            if c["num_stages"] == 2:   # correctness check: one per tile/warps setting
                ref = (a.float() @ b.float()).half()
                c["max_abs_err"] = float((out.float() - ref.float()).abs().max())
            runs[id(c)] = run
        print(f"compiled {c['shape']:<28} {c['BLOCK_M']}x{c['BLOCK_N']}x{c['BLOCK_K']} w{c['num_warps']} "
              f"s{c['num_stages']}: {'ok ' + str(c.get('shared_bytes')) + ' B LDS' if c['ok'] else c['error']}")
    per_round: dict[int, list[float]] = {k: [] for k in runs}
    for r in range(ROUNDS):
        order = list(runs)
        random.Random(r).shuffle(order)
        for key in order:
            per_round[key].append(bench(runs[key], warmup=5, rep=30)["ms"])
    for c in cases:
        if c["ok"]:
            ms = per_round[id(c)]
            c["ms"] = statistics.median(ms)
            c["ms_min"], c["ms_max"] = min(ms), max(ms)
            m, n, k = c["M"], c["N"], c["K"]
            c["tflops"] = _tflops(m, n, k, c["ms"])
    return cases


def _tensors():
    out = {}
    g = torch.Generator(device="cuda").manual_seed(0)
    for label, m, n, k in SHAPES:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=g)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16, generator=g)
        out[label] = (a, b, torch.empty(m, n, device="cuda", dtype=torch.float16))
    return out


def main():
    tensors = _tensors()
    dims = {label: (m, n, k) for label, m, n, k in SHAPES}
    stage_cases = [dict(part="stages", shape=s, M=dims[s][0], N=dims[s][1], K=dims[s][2],
                        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=w, num_stages=st)
                   for s, *_ in SHAPES for bm, bn, bk, w in TILES for st in STAGES]
    warp_cases = [dict(part="warps", shape=s, M=dims[s][0], N=dims[s][1], K=dims[s][2],
                       BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=w, num_stages=2)
                  for s in ("square 4096", "long K 256x256x65536") for w in WARPS]
    rows = _sweep(stage_cases, tensors) + _sweep(warp_cases, tensors)

    blas = {}
    for label, (a, b, _) in tensors.items():
        m, n, k = dims[label]
        ms = bench(lambda: a @ b, warmup=5, rep=30)["ms"]
        blas[label] = {"ms": ms, "tflops": _tflops(m, n, k, ms)}
    props = torch.cuda.get_device_properties(0)
    info = {"warp_size": getattr(props, "warp_size", None),
            "shared_per_block_bytes": getattr(props, "shared_memory_per_block", None),
            "triton": triton.__version__}
    print(table([r for r in rows if r.get("ok")],
                ["part", "shape", "BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages", "shared_bytes", "ms", "tflops"]))
    for r in rows:
        if not r.get("ok"):
            print("refused:", r["shape"], r["BLOCK_M"], r["BLOCK_N"], r["BLOCK_K"], r["num_warps"], r["num_stages"], r["error"])
    print("blas:", blas, "\ninfo:", info)
    save("e07_pipeline_stages", {"rows": rows, "blas": blas, "info": info})


if __name__ == "__main__":
    main()
