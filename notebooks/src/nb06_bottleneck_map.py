NAME = "06_bottleneck_map"

CELLS = [
("md", r"""
# 06 · Bottleneck map: where each slowdown was, in pictures

Notebooks 01–04 explain each case in text and tables. This notebook puts all of them on **pictures**:

1. what **Omniperf** (rocprof-compute) is and how its analysis works, and the hand-made substitute used here
2. **the GPU data path** (from Python down to the matrix cores) with every case pinned to the level where its bottleneck was
3. a **bottleneck matrix**: case × kind of bottleneck, with the evidence that proved it
4. a **roofline** with before → after arrows: how far each fix moved a kernel and which ceiling it hit
5. **parallelism schemas**: how many of the 54 compute units a kernel actually used
6. **training step breakdowns**: GPU busy vs idle, and how much of the GPU's peak a model reached

All numbers are loaded from `../results/hip_v710` (Radeon PRO V710, RDNA3). Nothing here needs a GPU to re-run.
"""),
("code", r"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import nbplot as nb
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]
LAB = nb.labs(TAG)
LAB = LAB[LAB.build == "default"] if "build" in LAB else LAB
PEAK_FP16, PEAK_FP32, BW = 55.0, 27.6, 448.0          # TFLOP/s, TFLOP/s, GB/s (V710 spec)
def lab(variant, col):
    s = LAB[LAB.variant == variant]
    return float(s[col].iloc[0]) if len(s) else float("nan")
def box(ax, x, y, w, h, text, fc, ec="white", fs=9, color=None, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.08", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color or nb.TEXT, weight=weight, wrap=True)
nb.style()
print("results:", TAG)
"""),
("md", r"""
## 1. What is Omniperf?

**Omniperf** (renamed **rocprof-compute** in ROCm 6.2+) is AMD's *kernel-level performance analyzer*, the AMD
counterpart of **NVIDIA Nsight Compute**. Where a tracer (rocprofv3, Nsight Systems) answers *"which kernels ran
and how long?"*, Omniperf answers *"**why** is this one kernel slow?"*.

How it works:

* **Profile.** `rocprof-compute profile -n run1 -- ./app` runs your application **many times** (one pass per group
  of hardware counters, because the GPU can only count a few events at once) and collects hundreds of counters
  per kernel dispatch: waves launched, instructions by type, cache hits/misses at every level, LDS bank
  conflicts, stalls, bytes moved.
* **Analyze.** `rocprof-compute analyze -p workloads/run1/...` (text, or a web GUI) turns the counters into
  standard views:

| View | Question it answers |
|---|---|
| **Speed of Light** | how close is the kernel to each hardware limit (% of peak FLOP/s, % of peak bandwidth at each cache level)? |
| **Memory chart** | how many bytes went register ↔ LDS ↔ L1 ↔ L2 ↔ Infinity Cache ↔ HBM, and the hit rate at each level |
| **Roofline** | where the kernel sits relative to the memory and compute ceilings (empirical, measured per GPU) |
| **Wavefront / occupancy** | waves resident per CU, and what limited them (VGPRs, LDS, workgroup size) |
| **Instruction mix** | VALU vs SALU vs MFMA vs memory instructions; stall reasons |

**On this project's GPU it refused to run:** `rocprof-compute` reported *"gfx1101 is currently NOT supported"*.
It targets **Instinct** (MI100/MI200/MI300) datacenter GPUs, which is what production AI workloads use. So the same analysis
was done by hand: `rocprofv3 --pmc <counters>` collected the raw counters (notebook 03), and this notebook draws
the views Omniperf would have drawn.
"""),
("code", r"""
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
# Omniperf pipeline (top row)
ax.text(0.1, 4.3, "Omniperf / rocprof-compute (Instinct GPUs)", fontsize=11, weight="bold", color=nb.TEXT)
box(ax, 0.1, 2.9, 2.2, 1.1, "your app\n./train.py", "#eef4fc")
box(ax, 2.8, 2.9, 3.0, 1.1, "profile: replay the app\nN times, one counter\ngroup per pass", "#d4e5fa")
box(ax, 6.3, 2.9, 2.0, 1.1, "workload\ndatabase\n(CSV per pass)", "#d4e5fa")
box(ax, 8.8, 2.9, 4.1, 1.1, "analyze: Speed of Light · Memory chart\nRoofline · Occupancy · Instruction mix", nb.BLUE, color="white", weight="bold")
for x0, x1 in [(2.3, 2.8), (5.8, 6.3), (8.3, 8.8)]:
    ax.annotate("", (x1, 3.45), (x0, 3.45), arrowprops=dict(arrowstyle="-|>", color=nb.TEXT_2, lw=1.5))
# manual path used here (bottom row)
ax.text(0.1, 2.25, "What was done here on the V710 (gfx1101 is not supported by Omniperf)", fontsize=11, weight="bold", color=nb.TEXT)
box(ax, 0.1, 0.6, 2.2, 1.2, "lab binary or\nPyTorch script", "#fff1e8")
box(ax, 2.8, 0.6, 3.0, 1.2, "rocprofv3 --pmc\nSQ_WAVES SQ_INSTS_VALU\nGL2C_HIT GL2C_MISS ...\n(1 group per run)", "#fde0cc")
box(ax, 6.3, 0.6, 2.0, 1.2, "counter CSV\n→ pandas:\nmedian / dispatch", "#fde0cc")
box(ax, 8.8, 0.6, 4.1, 1.2, "hand-made views: counter ladders (nb 03),\nroofline, occupancy from ISA metadata,\nbottleneck map (this notebook)", nb.ORANGE, color="white", weight="bold")
for x0, x1 in [(2.3, 2.8), (5.8, 6.3), (8.3, 8.8)]:
    ax.annotate("", (x1, 1.2), (x0, 1.2), arrowprops=dict(arrowstyle="-|>", color=nb.TEXT_2, lw=1.5))
plt.tight_layout(); plt.show()
"""),
("md", r"""
## 2. The GPU data path, with every bottleneck pinned to its level

Work flows **down** this stack: Python on the CPU launches kernels; a kernel's data travels from DRAM through the
caches into LDS and registers, and is consumed by the vector ALUs or matrix cores; how the work is split over the
54 compute units decides how much of the chip participates. A program runs at the speed of its **narrowest level**.
Each orange label is a case from this project, placed at the level where its bottleneck was found.
"""),
("code", r"""
levels = [  # (level, what limits it on the V710, cases found there)
 ("CPU / Python / data loading", "launch ≈ µs per kernel; .item()/.cpu() stall the CPU until the GPU drains",
  ["embedding v0: DataLoader + .item(), GPU busy 69% → data on GPU: 22.5 → 9.7 ms",
   "DCNv2 v1: .to(cuda) per batch + float(loss)"]),
 ("Library algorithm choice", "BLAS heuristic picks a kernel per shape; may be wrong for odd shapes",
  ["hipBLASLt 256x256x65536: heuristic #0 0.97 ms vs best 0.34 ms (2.9x)",
   "TunableOp: ~2x on GEMV / skinny / long-K"]),
 ("Work distribution over 54 CUs", "a grid with fewer workgroups than CUs leaves the chip idle",
  ["DCNv2: 35x8192x35 weight-grad GEMM on 1 workgroup", "long-K Triton: 4 programs (128x128 tiles) → 64x64: 16"]),
 ("DRAM (GDDR6, 448 GB/s)", "every byte read/written; extra kernels = extra round trips",
  ["pointwise relu(x*s+b): 3 kernels 5.4 ms → fused 2.3 ms", "decode GEMV M=1: at the memory roof (fine)",
   "Linear+bias+GELU: GEMM writes C, GELU re-reads it"]),
 ("Infinity Cache 54 MB / L2 4 MB", "coalescing decides how many cache lines a wave touches",
  ["uncoalesced copy: 11x L2 requests, 373 → 96 GB/s", "benchmark pitfall: 64 MB flush < 54 MB cache"]),
 ("LDS (64 KB / workgroup)", "bank conflicts, barriers, and the size limit",
  ["num_stages: 4 x 32 KB tiles refused (98 KB > 64 KB)", "GEMM k5 → k6: LDS bank conflicts halved",
   "smem_tree: barrier-bound; wave64 build 1.7x faster"]),
 ("Registers (VGPRs) / occupancy", "≤ 256 VGPRs per lane; more VGPRs → fewer waves per SIMD",
  ["num_warps=1: 710 spills → 3 TFLOP/s; 8 warps: 0 spills, 44.6", "GEMM k5: 144 VGPRs but 3.9x faster than k3"]),
 ("ALUs / matrix cores (WMMA)", "fp32: 27.6 TF (dual-issue); fp16 WMMA: 55 TF",
  ["MiniGPT fp32: no matrix cores, MFU 9% → AMP fp16 + AOTriton 30%", "GEMM k1 → k6: data reuse, 455 → 9 450 GFLOP/s"]),
]
fig, ax = plt.subplots(figsize=(14, 10.5))
n = len(levels); H = 1.0
ax.set_xlim(0, 14); ax.set_ylim(-0.2, n * 1.25 + 0.4); ax.axis("off")
for i, (name, limit, cases) in enumerate(levels):
    y = (n - 1 - i) * 1.25
    shade = ["#eef4fc", "#e1ecfb", "#d4e5fa", "#c2d9f7", "#a9c9f3", "#8fb8ef", "#6fa3ea", "#4a8be4"][i]
    box(ax, 0.1, y, 4.6, H, f"{name}", shade, fs=10, weight="bold", color=nb.TEXT if i < 6 else "white")
    ax.text(0.25, y + 0.1, limit, fontsize=7.2, color=nb.TEXT_2 if i < 6 else "white", va="bottom", wrap=True)
    for j, c in enumerate(cases):
        ax.plot([4.8, 5.15], [y + H / 2, y + 0.82 - j * 0.3], color=nb.ORANGE, lw=1)
        ax.add_patch(Rectangle((5.15, y + 0.7 - j * 0.3), 0.12, 0.2, color=nb.ORANGE))
        ax.text(5.4, y + 0.8 - j * 0.3, c, fontsize=8.6, va="center", color=nb.TEXT)
    if i < n - 1:
        ax.annotate("", (2.4, y - 0.22), (2.4, y + 0.0), arrowprops=dict(arrowstyle="-|>", color=nb.TEXT_2, lw=1.2))
ax.text(0.1, n * 1.25 + 0.15, "The GPU data path (top: CPU side → bottom: compute units) and where each case's bottleneck was",
        fontsize=12, weight="bold", color=nb.TEXT)
plt.tight_layout(); plt.show()
"""),
("md", r"""
## 3. Bottleneck matrix: case × kind of bottleneck

The same cases as a grid. ● = the primary bottleneck that the fix removed, ○ = a secondary one that also
mattered. The table under it gives the evidence that pinned each one down, and what kind of change fixed it.
"""),
("code", r"""
kinds = ["CPU / sync", "algorithm\nchoice", "parallelism\n(CUs idle)", "DRAM\ntraffic", "cache /\ncoalescing",
         "LDS", "registers /\nspills", "no matrix\ncores", "data reuse\nin kernel"]
cases = [  # case, {kind: 2 primary / 1 secondary}, evidence, fix, what changed
 ("Uncoalesced copy (lab 01)", {"cache /\ncoalescing": 2, "DRAM\ntraffic": 1}, "rocprofv3: 11x L2 requests, 96 vs 373 GB/s", "map neighbouring threads to neighbouring addresses", "kernel index math"),
 ("GEMM k1 → k6 (lab 03)", {"data reuse\nin kernel": 2, "LDS": 1, "registers /\nspills": 1}, "455 GFLOP/s = 1.6% of fp32 peak; bank-conflict counter", "LDS tiles, 8x8 register blocking, float4", "kernel code"),
 ("smem_tree reduction (lab 02)", {"LDS": 2}, "SQ_INSTS -46%, SQ_WAVES /2 in wave64", "-mwavefrontsize64 (or a shuffle reduction)", "compile flag"),
 ("Pointwise chain (e03)", {"DRAM\ntraffic": 2}, "3 kernels, 33% of peak bandwidth", "one fused Triton kernel", "new kernel / torch.compile"),
 ("Long-K GEMM 256x256x65536", {"algorithm\nchoice": 2, "parallelism\n(CUs idle)": 1}, "heuristic #0 2.9x slower than best", "hipBLASLt algorithm search / split-K", "library algorithm"),
 ("Linear+bias+GELU", {"DRAM\ntraffic": 2, "algorithm\nchoice": 1}, "GEMM + 2 extra kernels; 2.87 ms", "max-autotune fused Triton template", "generated kernel"),
 ("Triton num_stages / num_warps", {"LDS": 2, "registers /\nspills": 2}, "compiler: 98 KB > 64 KB; 710 spills", "2 stages, 4-8 warps", "kernel config"),
 ("Embedding classifier", {"CPU / sync": 2, "DRAM\ntraffic": 1}, "GPU busy 69%; per-step .item()", "data on GPU, EmbeddingBag, fused Adam", "Python data code + library"),
 ("DCNv2 ranker", {"parallelism\n(CUs idle)": 2, "algorithm\nchoice": 2, "CPU / sync": 1}, "GPU busy 94%; 35x8192x35 GEMM on 1 workgroup", "AMP / TunableOp / max-autotune", "library choice + precision"),
 ("MiniGPT", {"no matrix\ncores": 2, "DRAM\ntraffic": 1}, "fp32 Tensile kernels (SB, no MI); MFU 9%", "AMP fp16, fused AdamW, AOTriton attention", "precision + env flag"),
]
fig, ax = plt.subplots(figsize=(13, 6.4))
for i, (name, marks, *_ ) in enumerate(cases):
    for j, k in enumerate(kinds):
        v = marks.get(k, 0)
        if v == 2:
            ax.scatter(j, i, s=260, color=nb.BLUE_DARK, zorder=3)
        elif v == 1:
            ax.scatter(j, i, s=200, facecolor="white", edgecolor=nb.BLUE, linewidth=2, zorder=3)
ax.set_xticks(range(len(kinds)), kinds, fontsize=9)
ax.set_yticks(range(len(cases)), [c[0] for c in cases], fontsize=9.5)
ax.invert_yaxis(); ax.xaxis.tick_top()
ax.set_xlim(-0.6, len(kinds) - 0.4); ax.set_ylim(len(cases) - 0.5, -0.5)
ax.grid(True, color=nb.GRID); ax.set_axisbelow(True)
ax.scatter([], [], s=200, color=nb.BLUE_DARK, label="primary bottleneck (removed by the fix)")
ax.scatter([], [], s=160, facecolor="white", edgecolor=nb.BLUE, linewidth=2, label="secondary")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, fontsize=9)
plt.tight_layout(); plt.show()
pd.set_option("display.max_colwidth", 80)
pd.DataFrame([(c[0], c[2], c[3], c[4]) for c in cases], columns=["case", "evidence", "fix", "what changed"])
"""),
("md", r"""
**Pattern to notice:** in the C++ labs the bottleneck was *inside* the kernel (memory access pattern, LDS,
registers). In the real training jobs it was almost never the kernel code: it was the **CPU feeding the GPU**,
the **library's choice of algorithm** for an awkward shape, or **precision** (fp32 cannot use the matrix cores).
That is the typical order to check in practice: is the GPU busy → which kernels dominate → are they at a ceiling.

## 4. Roofline with before → after arrows

The roofline model: a kernel's speed is capped by **min(peak FLOP/s, bandwidth × arithmetic intensity)**, where
arithmetic intensity (AI) = FLOPs per byte that must move from DRAM. Left of the **ridge point** (peak ÷ bandwidth
= 123 FLOP/byte for fp16 here, 62 for fp32) a kernel is **memory-bound**; right of it, **compute-bound**.

Each arrow starts at the "before" measurement and ends at the "after". The AI uses the *minimum* bytes (each
input read once, output written once), so a kernel that moves extra bytes, like an unfused chain, sits *below*
its roof by that factor. The fixes either move a point **up** towards its roof (better kernel, fusion, right
algorithm) or switch it to a **higher roof** (fp32 → fp16 matrix cores).
"""),
("code", r"""
def gemm_ai(m, n, k, b):   # minimal DRAM bytes: read A, B once, write C once
    return 2 * m * n * k / ((m * k + k * n + m * n) * b)
e04 = nb.load("e04_blas", TAG) or {}
e03 = nb.load("e03_fusion", TAG) or []
e07 = nb.load("e07_pipeline_stages", TAG) or {}
def e03ms(prefix): return next(r["ms"] for r in e03 if r["variant"].startswith(prefix))
def fused_ms(sub):
    rows = e04.get("D_fused_epilogue", []) + e04.get("E_max_autotune", [])
    return next(r["ms"] for r in rows if sub in r["variant"])
n_pw = 64 * 2**20                   # e03: relu(x*s+b) on 64 Mi fp32 elements -> 3 FLOP, 12 bytes each (read x, b; write y)
pw_eager_tf = 3 * n_pw / (e03ms("eager") * 1e-3) / 1e12
pw_fused_tf = 3 * n_pw / (e03ms("torch.compile") * 1e-3) / 1e12
lk_flops = 2 * 256 * 256 * 65536
lb = LAB[LAB.variant == "256x256x65536"]
lk_before = lk_flops / (float(lb.heuristic0_ms.iloc[0]) * 1e-3) / 1e12 if len(lb) else np.nan
lk_after = lk_flops / (float(lb.ms.iloc[0]) * 1e-3) / 1e12 if len(lb) else np.nan
lin_flops = 2 * 8192 * 4096 * 1024
st = pd.DataFrame(e07.get("rows", []))
def st_tf(bk, s):
    r = st[(st["shape"] == "square 4096") & (st.part == "stages") & (st.BLOCK_K == bk) & (st.num_stages == s) & (st.num_warps == 4) & (st.BLOCK_M == 128)]
    return float(r.tflops.iloc[0]) if len(r) else np.nan
arrows = [  # label, AI, before TF/s, after TF/s, roof
 ("FP32 GEMM 4096³: k1 naive → k6 tiled", gemm_ai(4096, 4096, 4096, 4), lab("k1_naive", "gflops") / 1e3, lab("k6_vectorized", "gflops") / 1e3, "fp32"),
 ("pointwise relu(x*s+b): 3 kernels → fused", 3 / 12, pw_eager_tf, pw_fused_tf, "mem"),
 ("long-K GEMM: hipBLASLt heuristic → best", gemm_ai(256, 256, 65536, 2), lk_before, lk_after, "fp16"),
 ("Linear+bias+GELU: eager → max-autotune", gemm_ai(8192, 4096, 1024, 2), lin_flops / (fused_ms("eager") * 1e-3) / 1e12, lin_flops / (fused_ms("max-autotune") * 1e-3) / 1e12, "fp16"),
 ("Triton 128x128x64: 1 stage → 2 stages", gemm_ai(4096, 4096, 4096, 2), st_tf(64, 1), st_tf(64, 2), "fp16"),
]
colors = [nb.BLUE, nb.ORANGE, nb.AQUA, nb.YELLOW, nb.BLUE_DARK]
fig, ax = plt.subplots(figsize=(12, 6.4))
ai = np.logspace(-1.5, 4, 300)
ax.plot(ai, np.minimum(PEAK_FP16, BW * ai / 1e3), color=nb.TEXT, lw=2)
ax.plot(ai, np.minimum(PEAK_FP32, BW * ai / 1e3), color=nb.TEXT_2, lw=1.5, ls="--")
ax.text(9e3, PEAK_FP16 * 1.08, "fp16 WMMA roof 55 TF/s", ha="right", fontsize=9, color=nb.TEXT)
ax.text(9e3, PEAK_FP32 * 0.6, "fp32 roof 27.6 TF/s (no matrix cores)", ha="right", fontsize=9, color=nb.TEXT_2)
ax.text(0.05, BW * 0.05 / 1e3 * 1.6, "memory roof 448 GB/s", rotation=33, fontsize=9, color=nb.TEXT)
ax.axvline(PEAK_FP16 * 1e3 / BW, color=nb.GRID, lw=1); ax.text(PEAK_FP16 * 1e3 / BW * 1.05, 0.012, "ridge 123", fontsize=8, color=nb.TEXT_2)
rows = []
for (label, x, b, a, roof), c in zip(arrows, colors):
    ax.scatter([x], [b], s=70, facecolor="white", edgecolor=c, linewidth=2, zorder=4)
    ax.scatter([x], [a], s=80, color=c, zorder=4, label=label)
    ax.annotate("", (x, a), (x, b), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=5, shrinkB=5))
    left = label.startswith("Linear")          # two points share the same AI decade: label one on the left
    ax.text(x / 1.12 if left else x * 1.12, a, f"{b:.2g} → {a:.3g}", fontsize=8, va="center", ha="right" if left else "left", color=nb.TEXT)
    rows.append({"case": label, "AI (FLOP/byte)": x, "before TF/s": b, "after TF/s": a, "speed-up": a / b})
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.03, 1e4); ax.set_ylim(0.01, 120)
ax.set_xlabel("arithmetic intensity (FLOP per DRAM byte, log)"); ax.set_ylabel("achieved TFLOP/s (log)")
ax.set_title("Roofline, Radeon PRO V710: hollow = before, filled = after", loc="left")
ax.legend(loc="upper left", fontsize=8.5)
plt.tight_layout(); plt.show()
nb.show(pd.DataFrame(rows), digits=3)
"""),
("md", r"""
How to read it:

* **Pointwise chain (far left):** AI 0.25, deep in memory-bound territory. Eager ran 3 kernels, each a full trip
  through DRAM, so it reached only 33% of the memory roof; the fused kernel does one trip and reached 78%. No kernel can go
  above that roof: further speed only comes from moving fewer bytes (e.g. fp16 data).
* **Long-K GEMM (AI ≈ 128, right at the ridge):** the heuristic's kernel was far below both roofs; the best
  candidate moved up 2.9x. Same math, same bytes, different algorithm (tiling and split-K).
* **FP32 GEMM ladder:** k1 sat at 1.6% of the fp32 roof although it is compute-bound by AI: the *minimum* bytes are
  small, but the naive kernel re-read A and B from cache/DRAM for every output. Tiling made the real traffic close
  to the minimum, and k6 reached ~34% of the fp32 roof (the rest is instruction issue and latency).
* **Linear+bias+GELU and Triton stages:** compute-bound GEMMs moving up towards the fp16 roof (~65% of it after).
  The remaining gap to the roof is normal; vendor GEMMs reach ~75% of peak here.
* The **fp32 → fp16 switch** (MiniGPT, DCNv2 AMP) is the jump from the dashed roof to the solid one: the
  kernel may be equally good, but fp32 cannot use the WMMA matrix cores on RDNA3.

### The MLP from `torch_profiler.py` (D = 4096) on the roofline: batch size moves the point

One `nn.Linear(4096, 4096)` with batch B is a `B x 4096 x 4096` GEMM. Its AI grows with B (the weight is read once
and reused B times), so small batches are memory-bound and large ones compute-bound:
"""),
("code", r"""
sw = pd.DataFrame((nb.load("e01_profile_mlp", TAG) or {}).get("batch_sweep", []))
if len(sw):
    fig, ax = plt.subplots(figsize=(10, 5))
    ai = np.logspace(0, 4, 200)
    ax.plot(ai, np.minimum(PEAK_FP16, BW * ai / 1e3), color=nb.TEXT, lw=2)
    ax.text(9e3, PEAK_FP16 * 1.1, "fp16 roof 55 TF/s", ha="right", fontsize=9, color=nb.TEXT)
    ax.text(3, BW * 3 / 1e3 * 1.5, "memory roof 448 GB/s", rotation=30, fontsize=9, color=nb.TEXT)
    ax.text(PEAK_FP16 * 1e3 / BW * 1.05, 0.12, "ridge 123", fontsize=8, color=nb.TEXT_2)
    ax.plot(sw.flop_per_byte, sw.tflops, marker="o", markersize=8, color=nb.BLUE, lw=2)
    for _, r in sw.iterrows():
        ax.annotate(f"B={int(r.batch)}", (r.flop_per_byte, r.tflops), textcoords="offset points", xytext=(6, -12), fontsize=8, color=nb.TEXT)
    ax.axvline(PEAK_FP16 * 1e3 / BW, color=nb.GRID, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP/byte, log)"); ax.set_ylabel("achieved TFLOP/s (log)")
    ax.set_title("torch_profiler.py MLP (D=4096): batch-size sweep on the roofline", loc="left")
    plt.tight_layout(); plt.show()
    display(nb.show(sw[["batch", "flop_per_byte", "ms", "tflops", "gbps", "pct_peak"]], digits=2))
"""),
("md", r"""
What the sweep shows (fp16 autocast forward of the two-layer MLP):

* **Batch 1, 8 and 64 all take the same ~0.73–0.75 ms.** The time does not depend on the amount of math, so it is
  set by **moving the weights** (2 × 4096 × 4096), not by computing. At batch 64 (the script's default) AI ≈ 62:
  **left of the ridge, memory-bound**, which is why the original profile showed only ~11% of peak FLOP/s.
  That is not a slow kernel: it reads all the weights to do a little math.
* The points sit **below** the memory roof (≈ 91 GB/s of *minimum* traffic), so more bytes moved than the minimum.
  A likely contributor (not verified in a trace) is autocast casting the fp32 weights to fp16 on each call.
  Keeping the weights in fp16 (`model.half()`) would test it.
* **Batch 512 and 4096 reach ~22.6 TF/s (41% of peak) and stop rising**: right of the ridge, compute-bound.
* This is also the core reason LLM *decoding* (1 new token per sequence, a GEMV) is memory-bound, and why
  serving systems batch many requests together.

## 5. Parallelism: how many of the 54 compute units actually worked

A GEMM kernel launches one workgroup per output tile. If there are fewer tiles than compute units, the rest of
the chip has nothing to do, whatever the kernel's quality. Each square below is one of the V710's 54 CUs;
coloured = has a workgroup.
"""),
("code", r"""
cfgs = [
 ("DCNv2 weight-grad GEMM 35x8192x35,\nrocBLAS fp32 kernel: 1 workgroup", 1, "fixed by AMP / TunableOp / max-autotune:\nstep 3.87 → 1.17 ms"),
 ("long-K 256x256x65536, Triton\n128x128 tiles: 4 programs", 4, "2.44 ms (3.5 TF/s)"),
 ("same, 64x64 tiles: 16 programs", 16, "0.98 ms (8.8 TF/s)"),
 ("square 4096³, 128x128 tiles:\n1 024 programs (19 waves of 54)", 54, "3.09 ms (44.5 TF/s): chip full"),
]
fig, axes = plt.subplots(len(cfgs), 1, figsize=(12, 1.55 * len(cfgs)))
for ax, (title, used, note) in zip(axes, cfgs):
    for c in range(54):
        col = c % 27; row = c // 27
        ax.add_patch(Rectangle((col, 1 - row), 0.85, 0.85, color=nb.BLUE if c < used else "#e9eef5"))
    ax.set_xlim(-0.2, 27); ax.set_ylim(-0.1, 2.0); ax.axis("off")
    ax.text(-0.2, 1.95, title.replace("\n", " "), fontsize=9.5, weight="bold", color=nb.TEXT, va="bottom")
    ax.text(27, 1.95, note.replace("\n", " "), fontsize=9, color=nb.TEXT_2, va="bottom", ha="right")
plt.tight_layout(); plt.show()
"""),
("md", r"""
* **DCNv2:** its cross-network layer has 35-wide weight matrices. The weight gradient is a `35 x 8192 x 35` GEMM:
  a tiny 35x35 output with a long K. rocBLAS's fp32 kernel computed it with a **single workgroup** walking all
  8192 rows, so 1 of 54 CUs worked. Split-K (spread K over many workgroups and add the partial sums), which
  hipBLASLt / TunableOp / max-autotune picked, is the standard fix. GPU busy was 94%, so this was not a CPU problem,
  and CUDA graphs did nothing.
* **long-K:** the same story, measured on Triton: 4x more programs → 2.5x faster.
* **The first check for any small-output GEMM:** compute `ceil(M/BM) * ceil(N/BN)` and compare it to the CU count.

## 6. Training steps: is the GPU busy, and how much of its peak is used?

*GPU busy* = time the GPU spends in kernels ÷ step time. If it is below 100%, the GPU is waiting for the CPU, and
no kernel optimization can help until that is fixed. Once it is ~100%, the question becomes how much *useful*
work each kernel does (MFU = model FLOP/s ÷ peak).
"""),
("code", r"""
emb = pd.DataFrame((nb.load("e06_training_embedding", TAG) or {}).get("embedding", []))
gpt = pd.DataFrame((nb.load("e06_training_minigpt", TAG) or {}).get("minigpt", []))
gao = pd.DataFrame((nb.load("e06_training_minigpt_aotriton", TAG) or {}).get("minigpt", []))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
if len(emb):
    e = emb.copy()
    e["label"] = e.variant.str.split(":").str[0].str[:52]
    e["gpu"] = e.step_ms * e.gpu_busy_pct / 100
    e["idle"] = e.step_ms - e.gpu
    ax = axes[0]
    y = range(len(e))
    ax.barh(y, e.gpu, color=nb.BLUE, height=0.6, edgecolor="white", linewidth=2, label="GPU running kernels")
    ax.barh(y, e.idle, left=e.gpu, color=nb.ORANGE, height=0.6, edgecolor="white", linewidth=2, label="GPU idle (waiting for the CPU)")
    for i, r in e.reset_index().iterrows():
        ax.text(r.step_ms, i, f" {r.step_ms:.1f} ms ({r.gpu_busy_pct:.0f}% busy)", va="center", fontsize=8, color=nb.TEXT)
    ax.set_yticks(list(y), e.label, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, e.step_ms.max() * 1.45); ax.set_xlabel("ms per training step (lower is better)")
    ax.set_title("Embedding classifier: step time split", loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5); ax.grid(axis="y", visible=False)
if len(gpt):
    g = pd.concat([gpt.assign(flag="default"), gao[gao.variant.str.match(r"v[234]")].assign(flag="AOTriton")])
    g["label"] = g.variant.str.split(" ").str[0] + " " + g.variant.str.split(" ", n=1).str[1].map(lambda t: t if len(t) <= 26 else t[:25] + "…") + g.flag.map({"default": "", "AOTriton": " +AOTriton"})
    ax = axes[1]
    bi = g.mfu_pct_fp16_peak.values.argmax()
    ax.barh(range(len(g)), g.mfu_pct_fp16_peak, color=[nb.BLUE_DARK if i == bi else nb.BLUE for i in range(len(g))], height=0.6, edgecolor="white", linewidth=2)
    for i, (m, s) in enumerate(zip(g.mfu_pct_fp16_peak, g.step_ms)):
        ax.text(m, i, f" {m:.0f}%  ({s:.0f} ms)", va="center", fontsize=8, color=nb.TEXT)
    ax.set_yticks(range(len(g)), g.label, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, 45); ax.set_xlabel("MFU, % of the 55 TF/s fp16 peak (higher is better)")
    ax.set_title("MiniGPT: GPU always ~100% busy, so look at MFU", loc="left", pad=28); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
"""),
("md", r"""
* **Embedding classifier:** v0 is 69% busy, so 31% of every step the GPU waits for the CPU (DataLoader collate,
  per-step `.item()`). Moving the data to the GPU and removing the sync made it 100% busy (22.5 → 9.7 ms) *before
  any kernel changed*. After that, the blue bars shrink: fewer, fused kernels (EmbeddingBag, fused Adam, a Triton
  bag kernel, torch.compile).
* **MiniGPT:** busy is ~100% from the start, so the CPU is not the problem. MFU shows the GPU does little useful
  math per second in fp32 (9%): its GEMMs are `..._SB_...` Tensile kernels (single precision, no `MI` matrix
  instruction in the name). AMP switches them to `..._HHS_..._MI16x16x16...` (fp16 WMMA). With AOTriton fused
  attention it reached 30%. `torch.compile` on top *lowered* it (26%) because attention fell back to the
  unfused path: always check which kernels actually ran.

The kernel names are the evidence; decoding them (notebook 02, section 3):
"""),
("code", r"""
def first_kernel(df, prefix):
    r = df[df.variant.str.startswith(prefix)]
    return r.top_kernels.iloc[0] if len(r) else []
pd.DataFrame([
    ("MiniGPT v0 fp32", first_kernel(gpt, "v0")[0][:70] if len(gpt) else "", "SB = fp32 in/out; MT64x128x8; no MI → plain FMA, no matrix cores"),
    ("MiniGPT v3 fp16 + AOTriton", next((k for k in first_kernel(gao, "v3") if k.startswith("Cijk")), "")[:70] if len(gao) else "", "HHS = fp16 in, fp32 accumulate; MI16x16x16 = WMMA matrix instruction"),
    ("MiniGPT v3 + AOTriton", first_kernel(gao, "v3")[0][:70] if len(gao) else "", "AOTriton fused attention backward kernel (no T x T matrix in DRAM)"),
], columns=["variant", "top kernel", "what the name says"])
"""),
("md", r"""
## 7. The method in one picture

```
 1. Is the GPU busy?            torch.profiler / rocprofv3 trace ── no ──► fix the CPU side: data on GPU,
        │ yes                     (GPU busy %, gaps between kernels)         no .item()/.cpu() per step, CUDA graphs
        ▼
 2. Which kernels dominate?     --stats / kernel table, decode the names (Tensile, triton_*, AOTriton)
        │
        ▼
 3. Enough parallelism?         grid size vs CUs (54 here, 304 on MI300X) ── no ──► split-K, smaller tiles, batching
        │ yes
        ▼
 4. Which roof? (roofline)      AI vs ridge point
        ├── memory-bound ──► move fewer bytes: fusion, lower precision, coalescing, caching
        └── compute-bound ─► use the matrix cores (fp16/bf16/fp8), better algorithm (search, TunableOp,
                              max-autotune), kernel tuning (tiles, num_stages, num_warps)
        ▼
 5. Why below the roof?         counters (Omniperf / rocprofv3 --pmc): cache hit rates, LDS bank conflicts,
                                occupancy (VGPRs, LDS), stalls, instruction mix → change the kernel
```

Every case in this project stopped at one of these five steps; section 3's matrix shows which.
"""),
]
