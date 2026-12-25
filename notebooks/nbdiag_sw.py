"""Schema diagrams for kernels, compilers, profiling and training loops.

Pure drawing / closed-form models (no GPU): numbers quoted on the figures are the V710 measurements
from results/hip_v710 already shown in notebooks 01-06; curves (occupancy, roofline) are computed from
the formulas written next to them, not measured.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import nbplot
from nbdiag import (AQUA, BLUE, BLUE_DARK, GREY, ORANGE, RED, TEXT, TEXT_2, YELLOW, arrow, box, canvas,
                    cell, label, tint, title)


def faster_kernel_ladder():
    """Order in which to try speed-ups for the heaviest op: cheapest first."""
    fig, ax = canvas(12, 46)
    title(ax, "Picking a faster kernel: try the cheap rungs first, measure after each",
          "profile → take the heaviest op → climb until the profiler says the bottleneck moved")
    steps = [
        ("1  ready-made fused op", "F.scaled_dot_product_attention, nn.EmbeddingBag, fused=True optimizers", BLUE),
        ("2  algorithm search", "TunableOp · hipBLASLt heuristic list · cudnn.benchmark (conv)", BLUE),
        ("3  lower precision", "autocast bf16/fp16 → matrix cores (WMMA/MFMA); TF32 on NVIDIA", AQUA),
        ("4  torch.compile", "fuses elementwise chains into Triton; mode='max-autotune' benchmarks GEMMs", AQUA),
        ("5  your own Triton kernel", "only when the compiler did not fix it (custom attention, norm, loss)", YELLOW),
        ("6  HIP/CUDA C++, CK / CUTLASS", "full control of LDS, registers, instructions; most effort", ORANGE),
    ]
    for i, (name, ex, c) in enumerate(steps):
        y = 38 - i * 6.6
        x = 2 + i * 3
        box(ax, x, y, 30, 5.4, name, c, fs=9, weight="bold", ha="left")
        label(ax, x + 32, y + 2.7, ex, fs=8.5, color=TEXT)
    arrow(ax, 97, 42, 97, 3, color=TEXT_2, text="more effort,\nmore control", fs=7.5)
    label(ax, 2, 1.0, "Project evidence: rung 1-2 gave the big wins (fused Adam 1.7×, TunableOp/algo search 2-2.9×); "
          "rung 4 matched a hand-written Triton kernel.", fs=8, color=TEXT_2)
    return fig


def thread_vs_block_programming():
    """CUDA/HIP programs one thread; Triton programs one block of data."""
    fig, ax = canvas(12, 40)
    title(ax, "HIP/CUDA vs Triton: who decides what",
          "same vector add; in Triton you write per-block code, the compiler maps it onto lanes, LDS and vector loads")
    box(ax, 1, 3, 47, 30, "", ORANGE, fill=tint(ORANGE, 0.92))
    label(ax, 3, 30.5, "HIP / CUDA: you program ONE THREAD", fs=9.5, weight="bold", color=TEXT)
    code = ("__global__ void add(float* x, float* y, float* o, int n) {\n"
            "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "  if (i < n) o[i] = x[i] + y[i];\n}\n"
            "add<<<(n + 255) / 256, 256>>>(x, y, o, n);")
    label(ax, 3, 22, code, fs=7.5, color=TEXT, family="monospace")
    for i in range(16):
        cell(ax, 3 + i * 2.6, 8, 2.4, 3, ORANGE if i == 5 else tint(ORANGE, 0.6))
    label(ax, 3, 13, "you choose: block size, indexing, LDS, vector width, sync", fs=8, color=TEXT_2)
    label(ax, 3, 5.5, "one lane = one element (highlighted)", fs=8, color=TEXT_2)
    box(ax, 52, 3, 47, 30, "", AQUA, fill=tint(AQUA, 0.92))
    label(ax, 54, 30.5, "Triton: you program ONE BLOCK of data", fs=9.5, weight="bold", color=TEXT)
    code = ("@triton.jit\ndef add(x, y, o, n, BLOCK: tl.constexpr):\n"
            "  offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)\n"
            "  m = offs < n\n  tl.store(o+offs, tl.load(x+offs, mask=m)\n"
            "           + tl.load(y+offs, mask=m), mask=m)")
    label(ax, 54, 21.5, code, fs=7.5, color=TEXT, family="monospace")
    for i in range(16):
        cell(ax, 54 + i * 2.6, 8, 2.4, 3, AQUA if 4 <= i < 12 else tint(AQUA, 0.6))
    label(ax, 54, 13, "compiler chooses: lanes per block (num_warps), vector loads,\nLDS staging, WMMA/MFMA for tl.dot",
          fs=8, color=TEXT_2)
    label(ax, 54, 5.5, "one program = one BLOCK (highlighted)", fs=8, color=TEXT_2)
    return fig


def fusion_roundtrips():
    """Unfused GEMM -> bias -> GELU vs one fused kernel: count DRAM round trips."""
    fig, ax = canvas(12, 54)
    title(ax, "Fusion: Linear + bias + GELU, x 8192×1024 · W 4096×1024 (y = 8192×4096 = 64 MB in fp16)",
          "every separate kernel writes its result to DRAM and the next one reads it back")
    dram_y = 3
    box(ax, 1, dram_y, 98, 5, "DRAM (448 GB/s on the V710)", BLUE, fs=9, weight="bold")
    label(ax, 1, 50, "eager PyTorch: 3 kernels  → 2.87 ms", fs=9.5, weight="bold", color=TEXT)
    ks = [("GEMM\nx @ W.T", 3), ("+ bias", 19), ("GELU", 35)]
    for name, x in ks:
        box(ax, x, 26, 12, 8, name, ORANGE, fs=8.5)
        arrow(ax, x + 3, dram_y + 5, x + 3, 26, color=BLUE, text="read", fs=7)
        arrow(ax, x + 9, 26, x + 9, dram_y + 5, color=RED, text="write y", fs=7)
    label(ax, 52, 50, "max-autotune: 1 fused Triton kernel  → 1.87 ms (1.5×)", fs=9.5, weight="bold", color=TEXT)
    box(ax, 56, 26, 38, 8, "triton_tem_fused_addmm_gelu\nGEMM tile → +b → GELU while still in registers", AQUA, fs=8.5)
    arrow(ax, 60, dram_y + 5, 60, 26, color=BLUE, text="read x, W once", fs=7)
    arrow(ax, 90, 26, 90, dram_y + 5, color=RED, text="write y once", fs=7)
    label(ax, 52, 42, "Catch (measured): my hand-written fused Triton kernel was 2.94 ms:\n"
          "fusion saved ~0.3 ms of traffic, but its GEMM was slower than rocBLAS.\n"
          "Fusion pays only if the GEMM inside is as fast as the library's.", fs=8, color=TEXT_2, va="center")
    return fig


def split_k():
    """Small output, long K: tiles vs CUs, and split-K."""
    fig, ax = canvas(12, 44)
    title(ax, "Split-K: when C is small and K is long, there are too few tiles to fill the GPU",
          "256×256×65536 on the V710: 128×128 tiles → 4 workgroups on 54 CUs; split-K or 64×64 tiles fix it")
    # without split-K
    label(ax, 1, 39, "without split-K (GSU1)", fs=9.5, weight="bold", color=TEXT)
    for i in range(4):
        box(ax, 2 + i * 6, 28, 5, 8, f"WG{i}", BLUE, fs=7.5)
    label(ax, 2, 25.5, "4 tiles of C, each walks all\nK = 65 536 alone", fs=8, color=TEXT_2, va="top")
    for i in range(54):
        r, c = divmod(i, 18)
        cell(ax, 2 + c * 2.3, 6 + (2 - r) * 3, 2.1, 2.6, BLUE if i < 4 else tint(GREY, 0.75))
    label(ax, 2, 3, "4 / 54 CUs busy", fs=8.5, color=RED)
    # with split-K
    label(ax, 50, 39, "split-K = 4 (GSU4) + reduction", fs=9.5, weight="bold", color=TEXT)
    for t in range(4):
        for s in range(4):
            box(ax, 51 + s * 6, 32 - t * 2.4, 5, 2.0, f"t{t}·k{s}", AQUA, fs=6, round_=False)
    label(ax, 76, 30, "each tile's K is cut in 4\nchunks → 16 workgroups,\npartial sums added at the end",
          fs=8, color=TEXT_2, va="center")
    for i in range(54):
        r, c = divmod(i, 18)
        cell(ax, 51 + c * 2.3, 6 + (2 - r) * 3, 2.1, 2.6, AQUA if i < 16 else tint(GREY, 0.75))
    label(ax, 51, 3, "16 / 54 CUs busy · measured: heuristic 0.968 ms → best split-K 0.338 ms (2.9×)", fs=8.5,
          color=BLUE_DARK)
    return fig


def stages_pipeline():
    """num_stages: overlap the next tile's load with this tile's math; each stage costs LDS."""
    fig, ax = canvas(12, 46)
    title(ax, "num_stages: how many K-slabs are in flight; each stage costs LDS",
          "measured on the V710 (128×128×32 tile, 4096³ fp16): 1 stage 43.8, 2 stages 44.5, 3 stages 37.8 TFLOP/s")
    tile, ld, mm = 4, 7.0, 4.5

    def lane(y, stages, name):
        label(ax, 1, y + 4.5, name, fs=9, weight="bold", color=TEXT)
        t_load, t_comp = [], []
        for k in range(tile):
            if stages == 1:
                s = k * (ld + mm)
                t_load.append(s)
                t_comp.append(s + ld)
            else:
                t_load.append(k * ld)
                t_comp.append(max(ld + k * ld, (t_comp[-1] + mm) if t_comp else 0))
        for k in range(tile):
            box(ax, 18 + t_load[k], y + 1.8, ld - 0.3, 2.2, f"load k{k}", BLUE, fs=7, round_=False)
            box(ax, 18 + t_comp[k], y - 1.2, mm - 0.3, 2.2, f"math k{k}", ORANGE, fs=7, round_=False)
        end = t_comp[-1] + mm
        label(ax, 18 + end + 1, y + 0.4, f"done at t={end:.0f}", fs=8, color=TEXT_2)

    lane(32, 1, "1 stage")
    lane(20, 2, "2 stages")
    label(ax, 1, 12.5, "LDS budget per workgroup (64 KB):", fs=9, weight="bold", color=TEXT)
    for i, (name, kb) in enumerate([("128×128×32, 2 stages", 32), ("128×128×64, 4 stages", 96)]):
        y = 8 - i * 3
        label(ax, 1, y + 1, name, fs=8, color=TEXT)
        fill = min(kb, 64)
        cell(ax, 24, y, 64 * 0.5, 2.2, tint(GREY, 0.8))
        cell(ax, 24, y, fill * 0.5, 2.2, AQUA if kb <= 64 else RED)
        if kb > 64:
            cell(ax, 24 + 64 * 0.5, y, (kb - 64) * 0.5, 2.2, tint(RED, 0.4))
        label(ax, 24 + 96 * 0.5 + 2, y + 1,
              f"{kb} KB" + ("  ✗ compile error 'Required: 98304, Hardware limit: 65536'" if kb > 64 else
                            "  fits; best config on the V710 (44.5 TFLOP/s)"), fs=8, color=TEXT_2)
    return fig


def cpu_gpu_timeline():
    """The CPU enqueues kernels ahead; a sync (.item()) drains the queue and the GPU idles."""
    fig, ax = canvas(12, 40)
    title(ax, "CPU and GPU run asynchronously: launches queue up, a sync drains the queue",
          "GPU busy % = kernel time ÷ step time; the embedding classifier started at 69%")

    def lanes(y0, sync_each_step, name):
        label(ax, 1, y0 + 9.5, name, fs=9, weight="bold", color=TEXT)
        label(ax, 1, y0 + 5.5, "CPU", fs=8.5, color=TEXT_2)
        label(ax, 1, y0 + 1.5, "GPU", fs=8.5, color=TEXT_2)
        t_cpu, t_gpu, busy = 8.0, 8.0, 0.0
        for step in range(4):
            for k in range(3):
                box(ax, t_cpu, y0 + 4.5, 2.0, 2.2, "", GREY, round_=False, lw=0.5)
                start = max(t_gpu, t_cpu + 1.0)
                box(ax, start, y0 + 0.5, 3.2, 2.2, "", BLUE, round_=False, lw=0.5)
                arrow(ax, t_cpu + 1, y0 + 4.5, start + 0.5, y0 + 2.7, color=tint(TEXT_2, 0.5), lw=0.6, style="-")
                t_cpu += 2.2
                t_gpu = start + 3.2
                busy += 3.2
            if sync_each_step:
                box(ax, t_cpu, y0 + 4.5, t_gpu - t_cpu + 0.5, 2.2, ".item()", RED, fs=6.5, round_=False, lw=0.5)
                t_cpu = t_gpu + 0.5
                box(ax, t_cpu, y0 + 4.5, 3.5, 2.2, "data", YELLOW, fs=6.5, round_=False, lw=0.5)
                t_cpu += 3.5
        label(ax, 97, y0 + 1.5, f"schematic: GPU busy {busy / (t_gpu - 9):.0%}", fs=8.5, color=BLUE_DARK, ha="right")

    lanes(22, True, "v0: DataLoader + .cuda() + loss.item() every step")
    lanes(4, False, "v1: data already on the GPU, loss read rarely → 2.3× with the same kernels")
    label(ax, 52, 15.5, "too far ahead is also bad: MiniGPT fp32 crashed libhsa-runtime64 after ~25 queued steps\n"
          "→ torch.cuda.synchronize() every 8 steps (no speed cost)", fs=7.5, color=TEXT_2, va="center")
    return fig


def profiling_funnel():
    """Each step asks a narrower question with a heavier tool."""
    fig, ax = canvas(12, 46)
    title(ax, "Profiling funnel on AMD (NVIDIA equivalent in brackets)",
          "stop as soon as the question is answered; heavier tools re-run the program many times")
    rows = [
        ("Is the GPU waiting for the CPU? Which ops cost most?", "torch.profiler + Perfetto", "(same)", BLUE),
        ("Which kernels ran, how long, gaps, HIP API calls?", "rocprofv3 --kernel-trace --hip-trace --stats",
         "(Nsight Systems)", BLUE),
        ("Whole program: CPU threads, RCCL/MPI, I/O, GPU", "rocprof-sys (Omnitrace)", "(Nsight Systems)", AQUA),
        ("Why is THIS kernel slow? caches, LDS, occupancy", "rocprofv3 --pmc · rocprof-compute (Omniperf)",
         "(Nsight Compute)", YELLOW),
        ("Which instructions?", "--save-temps ISA · thread trace · rocgdb", "(SASS / ncu source)", ORANGE),
    ]
    for i, (q, tool, nv, c) in enumerate(rows):
        y = 37 - i * 7.5
        inset = i * 4
        box(ax, 1 + inset, y, 98 - 2 * inset, 6, "", c)
        label(ax, 3 + inset, y + 4.0, q, fs=8.5, color=TEXT, weight="bold")
        label(ax, 3 + inset, y + 1.7, f"{tool}   {nv}", fs=8.2, color=TEXT_2, family="monospace")
    label(ax, 1, 0.8, "Lessons: don't nest profilers (rocprofv3 on a script that runs torch.profiler crashed at exit); "
          "Omniperf is Instinct-only (refused on gfx1101).", fs=8, color=TEXT_2)
    return fig


def occupancy_vs_vgpr():
    """Waves per SIMD vs VGPRs per thread (closed-form), with the GEMM ladder kernels marked."""
    nbplot.style()
    v = np.arange(8, 257)
    v710 = np.minimum(16, 1536 // (np.ceil(v / 16) * 16))
    mi300 = np.minimum(8, 512 // (np.ceil(v / 8) * 8))
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=110)
    ax.step(v, v710, where="post", color=BLUE, lw=2, label="V710 (RDNA3): min(16, ⌊1536 / VGPR⌋), granule 16")
    ax.step(v, mi300, where="post", color=BLUE_DARK, lw=2, ls="--",
            label="MI300X (CDNA3): min(8, ⌊512 / (VGPR+AGPR)⌋), granule 8")
    for name, regs, speed in [("k3", 24, "1.8"), ("k6", 96, "9.45"), ("k5", 144, "7.0")]:
        w = min(16, 1536 // (int(np.ceil(regs / 16)) * 16))
        ax.plot(regs, w, "o", color=ORANGE, ms=7, zorder=5)
        ax.annotate(f"{name}: {regs} VGPR → {w} waves\n{speed} TFLOP/s", (regs, w), xytext=(8, 8),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel("VGPRs per thread")
    ax.set_ylabel("waves per SIMD (occupancy)")
    ax.set_ylim(0, 18)
    ax.set_title("Occupancy vs registers: k5 has fewer waves than k3 yet is 3.9× faster (reuse beats occupancy)",
                 loc="left")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig


def prefill_vs_decode():
    """Roofline model for one 4096×4096 fp16 layer: decode (few tokens) is memory-bound, prefill is not."""
    nbplot.style()
    gpus = [("V710", 55e12, 448e9, BLUE), ("MI300X", 1307e12, 5.3e12, BLUE_DARK)]
    d = 4096
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=110)
    x = np.logspace(-0.5, 4, 200)
    for name, peak, bw, c in gpus:
        ax.plot(x, np.minimum(peak, bw * x) / 1e12, color=c, lw=2, label=f"{name}: ridge at {peak / bw:.0f} FLOP/byte")
    for tokens, tag in [(1, "decode, batch 1"), (8, "decode, batch 8"), (64, "decode, batch 64"),
                        (2048, "prefill, 2048 tokens")]:
        flops = 2 * tokens * d * d
        bytes_ = 2 * (d * d + 2 * tokens * d)                 # fp16 weights + activations in/out
        ai = flops / bytes_
        perf = min(55e12, 448e9 * ai) / 1e12
        ax.plot(ai, perf, "o", color=ORANGE, ms=7, zorder=5)
        ax.annotate(f"{tag}\nAI = {ai:,.0f}", (ai, perf), xytext=(6, -22 if tokens > 8 else 6),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte of DRAM traffic)")
    ax.set_ylabel("attainable TFLOP/s")
    ax.set_title("LLM inference on the roofline (model, one 4096×4096 fp16 layer; points on the V710 roof)",
                 loc="left")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig
