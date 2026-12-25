NAME = "02_blas_rocblas_hipblaslt"

CELLS = [
("md", r"""
# 02 · GEMM and BLAS on AMD: rocBLAS, hipBLASLt, TunableOp, Triton, fusion

There are two levels of GPU programming:

* **CUDA/HIP = cooking yourself.** You write the kernel: threads, memory, tiles. Full control, full responsibility.
* **BLAS = ordering from the menu.** You call `gemm(A, B)`; the library's chef (cuBLAS / rocBLAS / hipBLASLt)
  picks a pre-written, pre-tuned kernel for your shape, dtype and GPU.

This notebook shows what the chef actually picked on the V710, when the pick was wrong, how to make a
better pick (algorithm search, TunableOp, max-autotune), and when cooking yourself (Triton, fusion) wins.

**BLAS levels.** Level 1 = vector-vector (`axpy`, `dot`), Level 2 = matrix-vector (`gemv`),
Level 3 = matrix-matrix (`gemm`). Only Level 3 does enough math per byte to keep a GPU busy.
"""),
("code", r"""
import sys, re, json, subprocess, shutil
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import nbplot as nb
pd.set_option("display.max_colwidth", 90)
REPO = Path.cwd().parent
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]
E04 = nb.load("e04_blas", TAG) or {}
LABS = nb.labs(TAG)
PEAK_FP16_TF, PEAK_BW_GBS = 55.0, 448.0          # Radeon PRO V710 spec (WMMA fp16, GDDR6)
SHAPES = {"square 4096 fp16": (4096, 4096, 4096, 2), "square 4096 fp32": (4096, 4096, 4096, 4),
          "decode GEMV M=1": (1, 4096, 4096, 2), "small batch M=16": (16, 4096, 4096, 2),
          "odd 4095 fp16": (4095, 4095, 4095, 2), "long K (split-K) 256x256x65536": (256, 256, 65536, 2),
          "MLP up-proj 8192x4096x1024": (8192, 4096, 1024, 2)}
print("results:", TAG, "| sections:", list(E04))
"""),
("md", r"""
## 1. Who calls what

```
y = x @ W.T            (PyTorch, any GPU tensor op that is a matmul / linear / bmm / conv-as-GEMM)
  -> at::cuda::blas::gemm         same C++ code on CUDA and ROCm builds ("cuda" = "GPU" in PyTorch)
     -> preferred_blas_library = "cublas"   : cuBLAS on NVIDIA | rocBLAS (+ Tensile kernels) on AMD
        preferred_blas_library = "cublaslt" : cuBLASLt on NVIDIA | hipBLASLt on AMD
        preferred_blas_library = "ck"       : Composable Kernel (AMD, Instinct only)
     -> TunableOp (optional): time every rocBLAS/hipBLASLt solution for this shape, keep the fastest
  torch.compile(mode="max-autotune") can replace the call by a Triton GEMM template (with fused epilogue)
```

In C++ the equivalent calls are `cublasGemmEx` / `rocblas_gemm_ex` / `hipblasLtMatmul`; lab 03 calls
`hipblasSgemm` and lab 05 calls `hipblasLtMatmul` directly.

## 2. GEMM math: FLOPs, bytes and the roofline

`C[M,N] = A[M,K] @ B[K,N]` does `2·M·N·K` FLOPs and must move at least `(M·K + K·N + M·N)·bytes` through DRAM.
Their ratio is the **arithmetic intensity** (FLOP/byte). The V710 can do 55 TFLOP/s (fp16) but read only
448 GB/s, so a kernel needs **≥ 55e12 / 448e9 ≈ 123 FLOP/byte** to be compute-bound. Below that it is
memory-bound and TFLOP/s is the wrong metric: use GB/s.
"""),
("code", r"""
A = pd.DataFrame(E04.get("A_kernels_per_shape", []))
if len(A):
    A["M"], A["N"], A["K"], A["bytes_per_el"] = zip(*A["shape"].map(SHAPES.get))
    A["flop_per_byte"] = 2 * A.M * A.N * A.K / ((A.M * A.K + A.K * A.N + A.M * A.N) * A.bytes_per_el)
    A["gbps"] = (A.M * A.K + A.K * A.N + A.M * A.N) * A.bytes_per_el / (A.ms * 1e-3) / 1e9
    A["bound"] = np.where(A.flop_per_byte < PEAK_FP16_TF * 1e12 / (PEAK_BW_GBS * 1e9), "memory", "compute")
    nb.style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = np.logspace(-0.3, 4, 200)
    ax.plot(xs, np.minimum(PEAK_FP16_TF, xs * PEAK_BW_GBS / 1000), color=nb.TEXT_2, lw=1.5)
    ax.text(1.2, 0.75, "448 GB/s DRAM roof", color=nb.TEXT_2, rotation=37, fontsize=8)
    ax.text(900, 60, "55 TFLOP/s fp16 roof", color=nb.TEXT_2, fontsize=8)
    # label offsets (points) for the crowded upper-right corner; everything else goes to the right of its dot
    offsets = {"MLP up-proj 8192x4096x1024": (-8, -14, "right"), "square 4096 fp16": (8, 2, "left"), "odd 4095 fp16": (8, -6, "left")}
    names = {"MLP up-proj 8192x4096x1024": "MLP up-proj"}            # full shape is in the table below
    for _, r in A.iterrows():
        dx, dy, ha = offsets.get(r["shape"], (6, -3, "left"))
        ax.scatter(r.flop_per_byte, r.tflops, s=60, color=nb.BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(names.get(r["shape"], r["shape"]), (r.flop_per_byte, r.tflops), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=8, color=nb.TEXT)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.1, 120)
    ax.set_xlabel("arithmetic intensity (FLOP per DRAM byte, log)"); ax.set_ylabel("TFLOP/s (log)")
    ax.set_title("Roofline of the V710 with the GEMMs PyTorch ran (rocBLAS default)", loc="left")
    plt.tight_layout(); plt.show()
    display(A[["shape", "ms", "tflops", "flop_per_byte", "gbps", "bound"]].round(2))
"""),
("md", r"""
**Reading it.** The decode GEMV (`M=1`, one token of LLM inference) reaches only 0.35 TFLOP/s, yet it is
*fine*: it streams the 32 MB weight matrix at ~350 GB/s, close to the DRAM roof. That is why LLM decode
is optimized with **bytes** (quantized weights, batching more tokens per weight read), not with faster math.
The square fp16 GEMM reaches ~42 TFLOP/s (~77% of peak). The fp32 GEMM is capped near 7.5 TFLOP/s: no
fp32 matrix cores on RDNA3, so it runs on the vector ALUs.

## 3. Decoding a rocBLAS / Tensile kernel name

rocBLAS kernels are generated by **Tensile**, and the kernel name lists the tuning parameters. Reading it
tells you which algorithm the library picked. The names below are the ones the profiler recorded.
"""),
("code", r"""
FIELDS = [
    (r"^Cijk_(A[il]{2}k)_(B[lj]{2}k)", lambda m: f"index order A={m[1]} B={m[2]} (Alik = A transposed: x @ W.T)"),
    (r"_(HHS|SB|S_B|HSS|BBS|BSS)_", lambda m: {"HHS": "fp16 in, fp16 out, fp32 accumulate", "SB": "fp32 in/out",
                                               "S_B": "fp32 in/out", "HSS": "fp16 in, fp32 out", "BBS": "bf16 in/out, fp32 acc",
                                               "BSS": "bf16 in, fp32 out"}[m[1]]),
    (r"_Bias_", lambda m: "fused bias epilogue (hipBLASLt kernel)"),
    (r"UserArgs", lambda m: "hipBLASLt-style kernel (UserArgs)"),
    (r"_MT(\d+)x(\d+)x(\d+)_", lambda m: f"macro tile {m[1]}x{m[2]} outputs per workgroup, depth {m[3]} per K step"),
    (r"_MI(\d+)x(\d+)x(\d+)x\d+_", lambda m: f"matrix instruction {m[1]}x{m[2]}x{m[3]} (WMMA on RDNA3, MFMA on CDNA)"),
    (r"_GSU(\d+)", lambda m: "no split-K" if m[1] == "1" else f"split-K into {m[1]} pieces"),
    (r"_ISA(\d+)_", lambda m: f"compiled for gfx{m[1]}"),
    (r"_WS(\d+)_", lambda m: f"wavefront size {m[1]}"),
    (r"_WG(\d+)_(\d+)_(\d+)", lambda m: f"workgroup {m[1]}x{m[2]}x{m[3]} = {int(m[1])*int(m[2])*int(m[3])} threads"),
    (r"_TT(\d+)_(\d+)", lambda m: f"thread tile {m[1]}x{m[2]} (outputs per thread)"),
    (r"_DTL[AB]1|_DTVA1", lambda m: "direct-to-LDS loads"),
]

def decode(name: str) -> list[str]:
    out = []
    for pat, fmt in FIELDS:
        m = re.search(pat, name)
        if m:
            out.append(fmt(m))
    return out

if len(A):
    for _, r in A.iterrows():
        k = r.blas_kernels[0] if r.blas_kernels else ""
        print(f"{r['shape']:<32} {k[:60]}...")
        for d in decode(k):
            print(f"{'':<34}- {d}")
"""),
("md", r"""
Takeaways, all visible above:

* fp16 GEMMs use `MI16x16x16` = the RDNA3 **WMMA** instruction (`v_wmma_f32_16x16x16_f16`), wave32 (`WS32`).
* The **fp32 kernel is wave64 (`WS64`)** with no matrix instruction: Tensile builds RDNA fp32 kernels in
  wave64 mode, the same `-mwavefrontsize64` choice notebook 01 tested. Wave width is a *per-kernel* compile choice.
* Small/skinny shapes get small tiles (`MT64x64`, `MT32x32`) so that there are enough workgroups to fill 54 CUs.
* `GSU1` for the long-K shape: rocBLAS chose **no split-K** for 256x256x65536. With a 32x32 tile that is
  only 64 workgroups for 54 CUs, each looping over K = 65536 alone. Section 5 shows what that costs.

## 4. rocBLAS vs hipBLASLt: `torch.backends.cuda.preferred_blas_library`

```python
torch.backends.cuda.preferred_blas_library("cublaslt")   # on ROCm: hipBLASLt ; "cublas" = rocBLAS
```
"""),
("code", r"""
B = pd.DataFrame([r for r in E04.get("B_blas_backends", []) if r.get("shape")])
notes = [r for r in E04.get("B_blas_backends", []) if r.get("note") or r.get("default_library")]
if len(B):
    piv = B.pivot_table(index="shape", columns="library", values="ms", sort=False).reset_index()
    piv["hipblaslt_vs_rocblas"] = piv["cublas"] / piv["cublaslt"]
    nb.grouped(piv, "shape", ["cublas", "cublaslt"], ["rocBLAS (\"cublas\")", "hipBLASLt (\"cublaslt\")"],
               "Same GEMMs through the two AMD BLAS libraries", "ms (lower is better)", colors=[nb.BLUE, nb.AQUA], fmt="{:.2f}")
    plt.show(); display(piv.round(3))
for n in notes:
    print(n)
"""),
("md", r"""
* Neither library wins everywhere: hipBLASLt was better on long-K, rocBLAS on the odd 4095 shape and the
  MLP shape. The default (`_BlasBackend.Cublas` = rocBLAS here) is a heuristic, not a law: **benchmark
  your real shapes.**
* hipBLASLt is the library AMD optimizes most for MI300X (and the one vLLM/PyTorch prefer there), because
  it supports fused epilogues (bias, GELU), scaling factors for fp8 and a searchable algorithm list.
* `ck` (Composable Kernel) refused: "architecture supported" is false on gfx1101; CK targets Instinct.

## 5. hipBLASLt algorithm search (lab 05, C++)

cuBLASLt and hipBLASLt expose the chef's shortlist: `hipblasLtMatmulAlgoGetHeuristic` returns up to N
candidate algorithms, ranked by the library's heuristic. Lab 05 asks for 32, times every one (with a
cache flush between runs), and compares the heuristic's #0 with the measured best.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): why the long-K shape needs split-K
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.split_k(); plt.show()
"""),
("code", r"""
print(subprocess.run(f"grep -n 'AlgoGetHeuristic\\|requested\\|hipblasLtMatmul(' {REPO}/labs/05_blaslt/blaslt_search.cu | head -8",
                     shell=True, capture_output=True, text=True).stdout)
S = LABS[LABS.lab == "blaslt_search"].copy() if len(LABS) else pd.DataFrame()
if len(S):
    S["speedup_best_vs_heuristic"] = S.heuristic0_ms / S.ms
    nb.grouped(S.rename(columns={"ms": "best_ms"}), "shape", ["heuristic0_ms", "best_ms", "worst_ms"],
               ["heuristic #0 (what you get by default)", "best of 32 (measured)", "worst of 32"],
               "hipBLASLt: heuristic pick vs measured best (fp16, cache flushed)", "ms (lower is better)",
               colors=[nb.BLUE, nb.AQUA, nb.YELLOW], fmt="{:.2f}")
    plt.yscale("log"); plt.ylabel("ms, log scale (lower is better)"); plt.show()
    display(S[["shape", "candidates", "heuristic0_ms", "ms", "best_index", "worst_ms", "speedup_best_vs_heuristic"]].round(3))
"""),
("md", r"""
* For big square GEMMs the heuristic is right (best = #0).
* For the **long-K shape the heuristic's #0 was 2.9x slower** than candidate #25 (a split-K kernel).
  That is the classic "cuBLASLt manual algorithm search": the heuristic is a cost model, and cost
  models are weakest on unusual shapes. Production code searches once per shape and caches the winner.
* The worst candidate is 3-4x slower than the best: picking an algorithm *is* the optimization.

## 6. TunableOp: the same search, done by PyTorch for every GEMM

```python
torch.cuda.tunable.enable(True)            # or PYTORCH_TUNABLEOP_ENABLED=1
torch.cuda.tunable.tuning_enable(True)     # first call per (shape, dtype, layout) benchmarks all solutions
torch.cuda.tunable.set_filename("tuned.csv")   # results are saved and reloaded next run (no re-tuning)
```
"""),
("code", r"""
Fv = pd.DataFrame([r for r in E04.get("F_tunableop", []) if r.get("shape")])
if len(Fv):
    nb.ladder(Fv, "shape", "speedup", "TunableOp speed-up over the default rocBLAS pick (1.0 = same)", "x faster", fmt="{:.2f}x")
    plt.axvline(1.0, color=nb.TEXT_2, lw=1); plt.show(); display(Fv.round(3))
csv = nb.RESULTS / TAG / "e04_tunableop_results.csv"
if csv.exists():
    rows = [l.split(",") for l in csv.read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith("GemmTunableOp")]
    display(pd.DataFrame(rows, columns=["op", "shape (m_n_k + leading dims)", "chosen solution", "tuned ms"]))
"""),
("md", r"""
* TunableOp replaced rocBLAS's pick by a **hipBLASLt** solution for the GEMV, M=16 and long-K shapes
  and got about **2x** on each. It kept `Default` (rocBLAS's own choice) for the big square and MLP shapes.
* Read the ~0.8x bars for those two shapes carefully. The *same* `Default` kernel ran at 3.2 ms in section A
  and 3.9 ms in section B of the same run. That spread comes from clocks and power on this shared,
  virtualized GPU, not from TunableOp. **A difference under ~20% on a big compute-bound GEMM is noise on this VM.**
  The 2x wins are real. On a bare-metal MI300X you would fix clocks first (`amd-smi set --perf-determinism`).
* The same switch made the DCNv2 training step 1.8x faster (notebook 04).

## 7. Writing the GEMM yourself in Triton vs calling BLAS

`pyperf/kernels/triton_matmul.py` is a standard autotuned Triton GEMM: each program computes one
`BLOCK_M x BLOCK_N` tile, loops over K with `tl.dot` (which becomes WMMA on RDNA3, MFMA on CDNA, mma on NVIDIA),
and `GROUP_M` reorders tiles so neighbours share cached rows.
"""),
("md", r"""
### Triton in five minutes

Triton is a language for GPU kernels written in Python (from OpenAI, now inside PyTorch: `torch.compile`
emits Triton). In CUDA/HIP you program one *thread*; in Triton you program one *block of data*, and the
compiler decides how threads, LDS and vector loads are used. The code is several times shorter and often
close to hand-written speed.

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # which block this program handles
    offs = pid * BLOCK + tl.arange(0, BLOCK)   # element indices of the block
    mask = offs < n                            # do not run past the end in the last block
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

grid = (triton.cdiv(n, 1024),)                 # how many programs to launch
add_kernel[grid](x, y, out, n, BLOCK=1024)
assert torch.allclose(out, x + y)
```

A plain add is already fast in PyTorch. Triton pays off when several ops are **fused** into one kernel that
reads memory once (section 8), and for **tailored** ops PyTorch lacks or runs slowly (a special attention,
an unusual norm, a custom loss).

**Triton GEMM vs the lab 03 ladder.** The same rungs that were hand-written in HIP C++ appear in one Triton
kernel, and `tl.dot` becomes WMMA on RDNA3, MFMA on CDNA and Tensor Cores on NVIDIA:

| Lab 03 rung (HIP C++) | In Triton |
|---|---|
| k3 LDS tiles | blocks `BM×BK` and `BK×BN`; the compiler uses LDS itself |
| k4-k5 register blocking | the `acc` tile of `BM×BN` lives in registers |
| k6 vector loads | `tl.load` of a block; the compiler picks the vector width |
| k7 matrix instructions (WMMA) | `tl.dot` |
| hand-picked tile sizes | `@triton.autotune(configs=[...], key=["M", "N", "K"])` |

`triton.testing.do_bench(fn)` flushes the cache between runs by default, which is the honest
"cache-flushed" measurement: without it, on the V710's 54 MB Infinity Cache the matrices partly stay in cache
and the result is inflated.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): one thread (HIP) vs one block of data (Triton)
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.thread_vs_block_programming(); plt.show()
"""),
("code", r"""
C = pd.DataFrame(E04.get("C_triton_vs_blas", []))
if len(C):
    nb.grouped(C, "shape", ["blas_tflops", "triton_tflops"], ["rocBLAS (default)", "Triton (autotuned)"],
               "Triton GEMM vs vendor BLAS, fp16", "TFLOP/s (higher is better)", colors=[nb.BLUE, nb.AQUA], fmt="{:.1f}")
    plt.show(); display(C[["shape", "blas_ms", "triton_ms", "triton_vs_blas", "allclose", "triton_config"]].round(3))
"""),
("md", r"""
Triton reached **79-87% of rocBLAS** on every shape, with a 60-line kernel. That is typical: hand-tuned
assembly-level libraries win the plain GEMM. Triton earns its keep when the GEMM is **not plain**: fused
epilogues, odd layouts, quantized inputs, or a chain of ops that BLAS cannot express.

## 8. Linear + bias + GELU: fusing the epilogue

`y = GELU(x @ W.T + b)` with x = 8192x1024 and W = 4096x1024 (an MLP up-projection). Eager PyTorch runs
a GEMM kernel that writes the 64 MB `y`, then a GELU kernel that reads it back and writes it again. A
fused epilogue applies bias and GELU while the tile is still in registers.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): DRAM round trips, eager vs fused
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.fusion_roundtrips(); plt.show()
"""),
("md", r"""
**Fusion in a few lines of Triton, or none at all.** `relu(x * scale + b)` is three kernels in eager PyTorch
and one in Triton:

```python
@triton.jit
def fused_kernel(x_ptr, b_ptr, out_ptr, scale, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)       # one read
    b = tl.load(b_ptr + offs, mask=mask)
    y = tl.maximum(x * scale + b, 0.0)         # multiply, add and ReLU in registers
    tl.store(out_ptr + offs, y, mask=mask)     # one write
```

Usually you do not write it: `f_fast = torch.compile(f)` finds the chain and emits the same fused Triton
kernel. To read what it generated, run with `TORCH_LOGS=output_code`. Write your own only when the compiler
did not fix it and the profiler still shows the bottleneck.
"""),
("code", r"""
D = pd.DataFrame(E04.get("D_fused_epilogue", []) + [r for r in E04.get("E_max_autotune", []) if r.get("ms")])
if len(D):
    D["n_kernels"] = D.kernels.map(len)
    nb.ladder(D, "variant", "ms", "Linear+bias+GELU, 8192x4096x1024 fp16", "ms (lower is better)", best="min", fmt="{:.2f} ms")
    plt.show()
    for _, r in D.iterrows():
        print(f"{r.variant:<45} {r.ms:6.2f} ms  kernels: {[k[:50] for k in r.kernels]}")
log = nb.RESULTS / TAG / "e04_max_autotune_log.txt"
if log.exists():
    print("\nmax-autotune log (TORCH_LOGS=+autotuning), first lines:"); print(log.read_text(encoding="utf-8", errors="replace")[:600])
"""),
("md", r"""
What happened, in order:

1. **Eager** = rocBLAS GEMM (`Cijk_Alik...`; `Alik` because Linear computes `x @ W.T`) + GELU kernel + a bias/copy kernel.
2. **Hand-written Triton with fused bias+GELU**: one kernel, but no faster. The saved epilogue traffic
   (~0.3 ms) was eaten by Triton's slower main loop (section 7: ~85% of rocBLAS).
   Fusion only pays when the fused kernel's main loop is as good as the library's.
3. **torch.compile default** kept the rocBLAS GEMM and generated a Triton kernel for the pointwise part
   (`triton_poi_fused_gelu`): pointwise fusion, but still two DRAM round trips.
4. **torch.compile max-autotune** benchmarked Triton GEMM *templates* with the epilogue inside
   (`triton_tem_fused_addmm_gelu`) against the BLAS call and kept the template: **1.87 ms vs 2.87 ms
   eager (1.5x)**, one kernel. This is the "mix cuBLAS with Triton/CUTLASS when the shape or epilogue
   is special" advice, done automatically.

On NVIDIA the C++ route to the same fusion is a **CUTLASS** GEMM with an epilogue functor
(`LinearCombinationGELU`), or cuBLASLt with `CUBLASLT_EPILOGUE_GELU_BIAS`. On AMD it is hipBLASLt's
`HIPBLASLT_EPILOGUE_GELU_BIAS` or a Composable Kernel template. `labs/04_cutlass` contains the CUTLASS
example (it builds only with nvcc).

## 9. Summary: when to use which

| Situation | Use |
|---|---|
| plain GEMM, common shape | the default BLAS (rocBLAS/hipBLASLt). Do not write your own |
| unusual shape (skinny, long K, odd sizes) | algorithm search (hipBLASLt/cuBLASLt API) or **TunableOp**; cache the result |
| GEMM + epilogue (bias, activation, scaling, quantize) | hipBLASLt/cuBLASLt epilogue, CUTLASS/CK template, or `torch.compile(mode="max-autotune")` |
| chain of memory-bound ops around GEMMs | fusion with Triton / `torch.compile` (notebooks 01, 04) |
| fp32 on RDNA3 | AMP (fp16/bf16): fp32 has no matrix cores here (7.5 vs 42 TFLOP/s) |
"""),
("md", r"""
## 10. Kernel stages (`num_stages`) and warps (`num_warps`): finding the sweet spot

A GEMM kernel walks the K dimension in chunks. In each step it **loads** a `BLOCK_M x BLOCK_K` tile of A and
a `BLOCK_K x BLOCK_N` tile of B from DRAM into shared memory (LDS), then into registers, then **computes**
with matrix instructions (WMMA here), and at the end **stores** C. A load from DRAM takes hundreds of
cycles, so a kernel that waits for each load before computing leaves the math units idle.

**Software pipelining** overlaps the two: while tile *k* is multiplied, tile *k+1* (and *k+2*, ...) is already
on its way. Triton exposes the depth as `num_stages`:

| `num_stages` | what the loop does | shared memory (LDS) used |
|---|---|---|
| 1 | load, wait, compute, repeat (no overlap) | the minimum |
| 2 | double buffering: compute one tile while the next one loads | 2 tiles |
| s | s−1 tiles in flight ahead of the compute | s × (BLOCK_M·BLOCK_K + BLOCK_K·BLOCK_N) × 2 bytes (fp16) |

The cost is **LDS**: each stage adds 16 KB for a 128x128x32 fp16 tile and 32 KB for 128x128x64. More LDS per
workgroup means fewer workgroups fit on a compute unit at once (lower occupancy), and above the hardware limit
(64 KB per workgroup on the V710) the kernel does not compile at all. So there is a sweet spot, and it
depends on the GPU (LDS size, memory latency, how many waves already hide latency) and on the tile shape.

**`num_warps`** is the other knob in every Triton config: how many **warps** run one program (one output
tile). A *warp* (NVIDIA) or *wavefront* (AMD) is the group of threads that executes one instruction together:
32 threads on NVIDIA and on RDNA (this GPU, `warp_size` = 32 below), 64 on AMD CDNA (MI300X). So
`num_warps=4` means 128 threads per tile here and 256 on an MI300X. More warps split the tile's work (fewer
registers per thread, more independent instructions to hide latency); too many add synchronisation and
LDS traffic.

`experiments/e07_pipeline_stages.py` compiled every config **separately** (no autotuner), recorded the
compiler's LDS size, registers and spills, and timed them in 3 shuffled rounds (median of round medians), on
three shapes: square 4096³, the MLP up-projection 8192x4096x1024, and a long-K 256x256x65536.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): load/compute overlap and the LDS budget
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.stages_pipeline(); plt.show()
"""),
("code", r"""
import numpy as np
E7 = nb.load("e07_pipeline_stages", TAG)
if E7 is None:
    print("no e07 results yet: run python -m experiments.e07_pipeline_stages on a GPU box")
else:
    R7 = pd.DataFrame(E7["rows"])
    R7["tile"] = R7.apply(lambda r: f"{r.BLOCK_M}x{r.BLOCK_N}x{r.BLOCK_K}, {r.num_warps} warps", axis=1)
    print("device info:", E7["info"])
    print("rocBLAS (a @ b) for reference:", {k: f"{v['ms']:.2f} ms / {v['tflops']:.1f} TF" for k, v in E7["blas"].items()})
    S = R7[R7.part == "stages"]
    shapes = list(dict.fromkeys(S["shape"]))
    tiles = list(dict.fromkeys(S["tile"]))
    colors = dict(zip(tiles, [nb.BLUE, nb.ORANGE, nb.AQUA, nb.YELLOW]))
    nb.style()
    fig, axes = plt.subplots(1, len(shapes), figsize=(15, 4.4), sharex=True)
    for ax, shape in zip(axes, shapes):
        for t in tiles:
            d = S[(S["shape"] == shape) & (S.tile == t)].sort_values("num_stages")
            ok = d[d.ok]
            ax.plot(ok.num_stages, ok.tflops, marker="o", markersize=7, lw=2, color=colors[t], label=t)
            if len(ok):
                b = ok.loc[ok.tflops.idxmax()]
                ax.annotate(f"{b.tflops:.1f}", (b.num_stages, b.tflops), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=8, color=nb.TEXT)
            for _, r in d[~d.ok].iterrows():       # refused by the compiler: does not fit in 64 KB LDS
                ax.plot(r.num_stages, 0, marker="x", markersize=9, color=colors[t], mew=2)
        ref = E7["blas"][shape]["tflops"]
        ax.axhline(ref, color=nb.TEXT_2, lw=1, ls="--")
        ax.text(5.1, ref, " rocBLAS", va="center", fontsize=8, color=nb.TEXT_2)
        ax.set_title(shape, loc="left")
        ax.set_xlabel("num_stages")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("TFLOP/s (higher is better)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("num_stages sweep, Triton fp16 GEMM on the V710  (x on the axis = refused: needs more than 64 KB LDS)",
                 x=0.01, ha="left", fontsize=11)
    plt.tight_layout(); plt.show()
"""),
("code", r"""
if E7 is not None:
    cols = ["shape", "tile", "num_stages", "shared_bytes", "regs", "spills", "programs", "ms", "tflops", "error"]
    T = S[cols].copy()
    T["LDS KB"] = (T.shared_bytes / 1024).round(0)
    T["error"] = T.error.fillna("").str.replace("OutOfResources: out of resource: ", "", regex=False).str[:60]
    display(nb.show(T.drop(columns="shared_bytes"), digits=2))
    best = S[S.ok].loc[S[S.ok].groupby("shape").tflops.idxmax(), ["shape", "tile", "num_stages", "ms", "tflops"]]
    print("best config per shape:"); display(nb.show(best, digits=2))
"""),
("md", r"""
**What the sweep shows** (the numbers are in the table above):

1. **The sweet spot on this GPU is `num_stages = 2` (double buffering)** for the big 128x128 tiles: square
   4096³ ran at 44.5 TFLOP/s with 2 stages, 37.8 with 3 and about 35.6 with 4–5 (~20% slower). Going **past 2 hurts**
   here: each extra stage takes another 16 KB of LDS, fewer workgroups fit per compute unit, and the latency
   was already hidden by 2 stages plus the other resident waves.
2. **Going from 1 to 2 stages can be the biggest win, if the tile is large.** With `BLOCK_K = 64`, 1 stage ran at
   11.6 TFLOP/s and 2 stages at 35.6 (**3x**). For 128x128x32, 1 and 2 stages were within noise: a small
   K-tile is cheap to load, and other resident waves on the same CU already cover its latency.
3. **The LDS limit is a hard wall.** 128x128x64 needs 32 KB per stage; with 4 stages it needs 96 KB, and the
   compiler refuses: `out of resource: shared memory, Required: 98304, Hardware limit: 65536`. On an
   NVIDIA H100 (up to 228 KB shared memory per SM) or with smaller tiles, deeper pipelines fit. That is why the
   best `num_stages` differs per GPU, and why the configs in `pyperf/kernels/triton_matmul.py` use 2–3.
4. **Smaller tiles prefer fewer stages.** The 64x64x64 tile was fastest at 1 stage on all three shapes: many small
   workgroups already hide latency by occupancy, so extra LDS buffers only cost.
5. **The long-K shape is not about stages at all.** 256x256 output with 128x128 tiles is **4 programs** on a 54-CU GPU:
   ~7% of the GPU works. The fix is more parallelism (64x64 tiles → 16 programs, 0.98 ms; or split-K, which
   rocBLAS uses: 0.92 ms), not pipelining. Always check `programs` (grid size) against the number of CUs first.

(The earlier autotuned Triton GEMM in section 7 picked `num_stages=3` for 4096³, which this sweep shows
to be ~18% slower than 2 on this GPU (3.63 vs 3.09 ms; that kernel also had boundary masks). With ~20% clock noise the autotuner's single timing can pick the wrong one.
This sweep repeats every config in 3 shuffled rounds; its spread per config was small (e.g. 3.00–3.12 ms).)
"""),
("code", r"""
if E7 is not None:
    W = R7[(R7.part == "warps") & R7.ok]
    nb.style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, shape in zip(axes, list(dict.fromkeys(W["shape"]))):
        d = W[W["shape"] == shape].sort_values("num_warps")
        bi = d.tflops.idxmax()
        ax.bar([str(w) for w in d.num_warps], d.tflops, width=0.6, edgecolor="white", linewidth=2,
               color=[nb.BLUE_DARK if i == bi else nb.BLUE for i in d.index])
        for x, (v, sp) in enumerate(zip(d.tflops, d.spills)):
            ax.text(x, v, f"{v:.1f}" + (f"\n{int(sp)} spills" if sp else ""), ha="center", va="bottom", fontsize=8, color=nb.TEXT)
        ax.set_title(f"{shape}: 128x128x32 tile, 2 stages", loc="left")
        ax.set_xlabel("num_warps (x 32 threads on the V710)")
        ax.set_ylim(0, d.tflops.max() * 1.3)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("TFLOP/s (higher is better)")
    plt.tight_layout(); plt.show()
    display(nb.show(W[["shape", "num_warps", "regs", "spills", "ms", "tflops"]], digits=2))
"""),
("md", r"""
**What the warps sweep shows:**

* **1–2 warps: catastrophic** (3–4 TFLOP/s instead of 44). A 128x128 fp32 accumulator spread over only 32 or 64
  threads needs 256–512 accumulator values per thread; the compiler hits the 256-VGPR cap and **spills**
  hundreds of registers to memory (710 and 303 spills in the table).
* **4–8 warps: the sweet spot.** Registers fit (224 → 141 VGPRs) with no spills. 8 warps was best on both shapes
  (on the square shape within noise of 4; on long-K clearly, 1.39 vs 2.39 ms, because with only 4 programs on the GPU,
  more warps per program is the only parallelism left).
* **16 warps: slower again.** 512 threads per tile means more barrier synchronisation and LDS traffic per
  unit of work, for latency that was already hidden.

**In one paragraph:** *"`num_stages` is software-pipelining depth: it trades shared memory (occupancy) for
latency hiding, and the hardware LDS size caps it. On the V710 the sweet spot was 2 stages for 128x128 tiles;
4 stages of a 128x128x64 tile did not even fit in 64 KB. `num_warps` trades registers per thread against
synchronisation: 1–2 warps spilled hundreds of registers, 4–8 was best. Both optima are per GPU and per shape,
which is why Triton, Inductor and rocBLAS/Tensile autotune them, and why the autotuner itself needs repeated,
noise-aware timing."*
"""),
("md", r"""
### How to autotune, three ways

1. **Let PyTorch do it.** `torch.compile(model, mode="max-autotune")` generates several Triton GEMM variants
   per matmul (sometimes with the epilogue fused), adds the plain BLAS call as a candidate, benchmarks them on
   your GPU and shapes and keeps the fastest. The first run is slow (minutes) and the choice is cached. Modes:
   `default`, `reduce-overhead` (CUDA/HIP graphs), `max-autotune`, `max-autotune-no-cudagraphs`. In this project
   it won twice: Linear+bias+GELU 1.5× faster, and DCNv2 training at 1.17 ms/step. For BLAS only,
   `PYTORCH_TUNABLEOP_ENABLED=1` picks between rocBLAS and hipBLASLt solutions.
2. **Your own Triton kernel:** `@triton.autotune(configs=[triton.Config({...}, num_warps=8, num_stages=2), ...],
   key=["M", "N", "K"])`. On the first call with new M, N, K Triton compiles every candidate, times it and
   remembers the winner.
3. **A manual sweep** (more honest on a noisy cloud GPU): compile each config separately, time with
   `triton.testing.do_bench`, several rounds in shuffled order, take the median. The built-in autotuner times
   each candidate once; here that picked 3 stages instead of 2 (~18% slower).

Advice: start with `torch.compile`; write your own candidate list only for your own kernel; on virtual GPUs
re-check the winner with repeated timings.
"""),
]
