NAME = "05_qa_from_measurements"

CELLS = [
("md", r"""
# 05 · Q&A: GPU performance questions, answered with this project's measurements

Each answer is short, and ends with **evidence from this project** where there is
some. Numbers come from the Radeon PRO V710 (RDNA3, gfx1101) runs in `results/hip_v710`.

## The project in one paragraph

A small GPU performance lab, run on an AMD Radeon PRO V710 on Azure with ROCm and PyTorch (the NVIDIA side is
written too, but no NVIDIA GPU quota was available). It has three layers. First, C++/HIP kernels that compile
for both CUDA and HIP from one source: bandwidth, reductions, a six-step GEMM ladder that beat hipBLAS SGEMM,
a hipBLASLt algorithm search, and a wave32 vs wave64 lab that reproduces typical porting bugs. Second, BLAS and
Triton experiments: rocBLAS vs hipBLASLt, TunableOp, Triton GEMMs, and fusing Linear+bias+GELU. Third, training
optimization of three models: 6.9x on an embedding classifier, 3.3x on a DCNv2 ranker by fixing a GEMM shape
rocBLAS handled badly, and 3.4x on a small GPT with AMP and AMD's AOTriton attention. Everything was profiled
with torch.profiler and rocprofv3 traces and counters. Real ROCm issues found along the way (missing driver
firmware, a runtime crash when the CPU ran too far ahead, hipCUB returning wrong results under wave64) were
each isolated and documented.
"""),
("code", r"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd
import nbplot as nb
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]
lab = nb.labs(TAG)
def lab_v(variant, col, build="default"):
    s = lab[(lab.variant == variant) & (lab.get("build", "default") == build)] if len(lab) else lab
    return float(s[col].iloc[0]) if len(s) else float("nan")
def step(name, key, prefix):
    rows = (nb.load(name, TAG) or {}).get(key, [])
    return next((r["step_ms"] for r in rows if r["variant"].startswith(prefix) and "step_ms" in r), float("nan"))
facts = {
    "copy bandwidth (GB/s, spec 448)": lab_v("copy_naive", "gbps"),
    "uncoalesced copy (GB/s)": lab_v("copy_uncoalesced", "gbps"),
    "GEMM k1 naive (GFLOP/s)": lab_v("k1_naive", "gflops"),
    "GEMM k6 vectorized (GFLOP/s)": lab_v("k6_vectorized", "gflops"),
    "hipBLAS SGEMM (GFLOP/s)": lab_v("blas_sgemm", "gflops"),
    "smem_tree wave32 (GB/s)": lab_v("smem_tree", "gbps"),
    "smem_tree wave64 (GB/s)": lab_v("smem_tree", "gbps", "wave64"),
    "embedding step v0 -> v5 (ms)": f"{step('e06_training_embedding', 'embedding', 'v0'):.2f} -> {step('e06_training_embedding', 'embedding', 'v5'):.2f}",
    "DCNv2 step v1 -> v10 (ms)": f"{step('e06_training_dcnv2', 'dcnv2', 'v1'):.2f} -> {step('e06_training_dcnv2_v10', 'dcnv2', 'v10'):.2f}",
    "MiniGPT step v0 -> v3+AOTriton (ms)": f"{step('e06_training_minigpt', 'minigpt', 'v0'):.0f} -> {step('e06_training_minigpt_aotriton', 'minigpt', 'v3'):.0f}",
}
pd.DataFrame({"measured on the V710": facts}).style.format(lambda v: f"{v:,.0f}" if isinstance(v, float) else v)
"""),
("md", r"""
## The main answer: "How would you optimize training or inference?"

Answer with a **method**, not a list of tricks: measure first, then narrow down.

**Clarify first:** training or inference? Which model and hardware? Which metric matters: latency,
throughput or memory?

**Five steps, in order:**

1. **Is the GPU busy?** Scheduled profiler, Perfetto trace, GPU busy % = kernel time ÷ step time. Below 100% →
   fix the CPU side: input pipeline, syncs (`.item()`, `.cpu()`), launch overhead (HIP graphs, `torch.compile`).
2. **Which kernels dominate?** Profiler table or `rocprofv3 --stats`. Read the kernel names: precision, are
   matrix instructions used, is fused attention running?
3. **Is there enough parallelism?** Workgroups vs CUs (54 on the V710, 304 on MI300X). Too few → split-K,
   smaller tiles, bigger batch.
4. **Which roof is it under?** Memory-bound → move fewer bytes: fusion, lower precision, coalescing.
   Compute-bound → matrix cores (bf16, fp8), a better algorithm (TunableOp, hipBLASLt, max-autotune), kernel
   tuning (tiles, `num_stages`, `num_warps`).
5. **Why below the roof?** Counters, Omniperf on Instinct: cache hits, LDS bank conflicts, occupancy, stall
   reasons.

**Training:** bf16/fp16 mixed precision; fused optimizer (`fused=True`); flash attention (AOTriton or CK);
`torch.compile`, max-autotune if needed; for big models activation checkpointing and sharding; on several GPUs
overlap RCCL communication with compute.

**Inference:** **prefill** (the prompt) is compute-bound; **decode** (one token at a time) is memory-bound,
because every step reads all the weights. Speed decode up by moving fewer bytes: fp8/int4 quantization,
request batching, an efficient KV cache (paged attention, vLLM), HIP graphs against launch overhead. MI300X's
192 GB of HBM fits large models and large batches.

**Back it with the project:**

* Embedding classifier: GPU busy 69% → data on the GPU, no `.item()` → 2.3× with the same kernels; 6.9× in total.
* DCNv2: already 94% busy, so graphs did not help; the kernel name showed a 35×8192×35 GEMM on one workgroup
  of 54 CUs → TunableOp / max-autotune → 3.3×.
* MiniGPT: FP32 without matrix cores → AMP + AOTriton → MFU 9% → 30%, 3.4×.

**Short version:** *"I measure first and find the bottleneck, then optimize. Most often it is not in the
kernel code but in the input pipeline, the algorithm choice or the precision."*
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): why decode is memory-bound and prefill is not (roofline model)
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.prefill_vs_decode(); plt.show()
"""),
("md", r"""
## A. GPU architecture and memory hierarchy

**Q: What is the memory hierarchy of an AMD Instinct GPU?**
Registers (VGPRs per lane, SGPRs per wave, AGPRs for MFMA on CDNA) → LDS, 64 KB per CU, explicitly
managed → L1/vector cache per CU → L2 per XCD (4 MB on MI300X) → Infinity Cache / MALL (256 MB on MI300X,
54 MB on the V710) → HBM3 (5.3 TB/s on MI300X). Each level is roughly an order of magnitude more bandwidth
and less capacity than the next. Optimization means keeping data as high in this list as possible.
*Evidence:* my benchmark's cache flush had to grow from 64 MB to 512 MB before "DRAM" numbers stopped
beating the DRAM spec. The 54 MB Infinity Cache was absorbing a 32 MB operand.

**Q: What is a wavefront and why does its width matter?**
The group of lanes that executes one instruction together: 64 on CDNA (MI300X), 32 by default on RDNA
(wave64 optional), 32 on NVIDIA. It matters for correctness (ballot masks, shuffle offsets, `% 32`
assumptions) and for performance (divergence granularity, LDS/barrier cost per element, occupancy).
*Evidence:* the same source gave a wrong ballot count in wave64 and a wrong hard-coded-64 reduction in
wave32. A barrier-heavy LDS reduction ran **1.7x faster** in wave64 because it issued 46% fewer
instructions. And hipCUB's `DeviceReduce` returned a wrong sum when compiled with `-mwavefrontsize64`
on RDNA (the library is not validated for that mode).

**Q: What limits occupancy, and is more occupancy always better?**
VGPRs per thread, LDS per workgroup, workgroup size, and the per-SIMD wave limit. More occupancy hides
latency, but register blocking deliberately trades occupancy for reuse. *Evidence:* my GEMM k5 used 144 VGPRs
(10 waves/SIMD) and was 4x faster than k3 with 24 VGPRs (16 waves/SIMD).

**Q: CDNA vs RDNA?**
Same programming model (HIP, LLVM AMDGPU backend), different hardware. CDNA: compute-only, wave64, MFMA
matrix cores, HBM, chiplets (8 XCDs on MI300X, so workgroups land on different L2s). RDNA: graphics,
wave32 default, dual-issue VALU, WMMA, GDDR. Tuning numbers (tile sizes, occupancy) do not transfer; code does.

## B. Kernels, CUDA/HIP, portability

**Q: How do you port a CUDA kernel to HIP?**
`hipify-perl`/`hipify-clang` for a mechanical port, or a portability header for a single source (my
`gpu_compat.h`). Then review the things that are not just renames: warp size (never hard-code 32), 64-bit
lane masks (`__ballot` returns `uint64_t`), `__shfl_*_sync` masks, inline PTX (needs a rewrite), CUB → hipCUB,
cuBLAS → hipBLAS/rocBLAS, and launch bounds. Then **test on both wave widths**.

**Q: How do you optimize a GEMM kernel from scratch?**
Coalesced loads → tile into shared memory/LDS (reuse each load 32x) → register blocking (each thread
computes a 2-D tile, e.g. 8x8: 16 loads feed 64 FMAs) → vectorized 128-bit loads, transposed tiles against bank
conflicts → double buffering/pipelining → matrix instructions (MFMA/WMMA/mma) → autotune tile sizes per
shape → split-K for small-output shapes. *Evidence:* k1 455 → k6 9 450 GFLOP/s fp32 (20x), above
hipBLAS SGEMM (7 744) on this GPU.

**Q: Memory-bound or compute-bound: how do you tell?**
Arithmetic intensity vs the ridge point (peak FLOP/s ÷ bandwidth; ~123 FLOP/byte fp16 on the V710, ~250 on
MI300X). Then confirm with the profiler: % of peak bandwidth vs % of peak FLOP/s. *Evidence:* the decode
GEMV (M=1) reached only 0.35 TFLOP/s but ~350 GB/s, so it was at the memory roof and already fine.

**Q: What can the ISA show that the source cannot?**
The AMDGPU **atomic optimizer**: `atomicAdd(out, x)` from every lane compiled into a wave-level reduction
(`s_ctz_i32_b32` + `v_readlane_b32` loop) and **one** `global_atomic_add_f32` per wave. That is why the
naive atomic reduction was not catastrophically slow on AMD. Also the `v_dual_fmac_f32` instructions in the GEMM:
RDNA3 dual-issue, the source of the V710's FP32 peak.

## C. BLAS, Triton, CUTLASS

**Q: When would you not use cuBLAS/rocBLAS?**
When the shape is unusual (the heuristic picks badly), when you need a fused epilogue (bias, activation,
quantization), or when the GEMM sits in a chain BLAS cannot express. Options: algorithm search
(cuBLASLt/hipBLASLt `MatmulAlgoGetHeuristic`), TunableOp, CUTLASS/Composable Kernel templates with custom
epilogues, Triton, `torch.compile(mode="max-autotune")`. *Evidence:* hipBLASLt's heuristic #0 was **2.9x
slower** than the best of 32 candidates for a 256x256x65536 GEMM. TunableOp got ~2x on GEMV/skinny shapes.
max-autotune's fused Triton template ran Linear+bias+GELU 1.5x faster than eager.

**Q: Triton vs CUDA/HIP C++?**
Triton programs a *tile*, not a thread: the compiler handles thread mapping, vectorization, shared
memory/LDS, and matrix instructions, and it targets NVIDIA and AMD from one source. C++ gives full control
(warp-specialization, exotic synchronization, inline assembly). *Evidence:* my Triton GEMM reached 79-87%
of rocBLAS. Triton RMSNorm beat eager by 10x (4.0 → 0.39 ms), and my hand-written HIP C++ extension was
*slower* than the Triton one (0.49 ms). More control does not help when you lack the time to tune it.

**Q: What does CUTLASS give you, and what is the AMD equivalent?**
C++ templates for GEMM/conv building blocks (tile iterators, warp-level MMA, epilogue functors such as
`LinearCombinationGELU`), so you can compose a near-cuBLAS kernel with a custom epilogue. AMD's
equivalents: **Composable Kernel (CK)** and hipBLASLt epilogues. Triton covers the same use cases at a
higher level.

## D. Profiling

**Q: A training job is slow. What do you do first?**
`torch.profiler` with a schedule (skip warm-up steps) and a Perfetto trace. Is the GPU busy? If no → CPU
side: data loading, syncs (`.item()`, `.cpu()`), launch overhead → fix the data path, then graphs/compile.
If yes → which kernels dominate → are they at a roof (bandwidth or FLOPs)? → precision, library choice,
fusion. *Evidence:* the embedding model was at 69% busy (data loader + `.item()`); fixing that gave 2.3x
before touching any kernel. DCNv2 was at 94% busy, so CUDA graphs did nothing. The fix was the GEMM algorithm.

**Q: Which AMD tools would you use?**
`rocprofv3` for traces and per-kernel stats (the Nsight Systems role) and for raw counters (`--pmc`);
`rocprof-compute` (Omniperf) for speed-of-light, memory chart, occupancy and roofline (the Nsight Compute role,
on Instinct GPUs); `rocprof-sys` (Omnitrace) for whole-application timelines. *Evidence:* the counters
showed the uncoalesced copy making 11x more L2 requests, bank conflicts halving from GEMM k5 to k6, and
wave count halving in wave64. rocprof-compute refused gfx1101, so I did its analysis by hand.

**Q: How do you benchmark a kernel honestly?**
GPU events or a profiler (not CPU timers around async launches), warm-up, many repetitions, median, a cache
flush larger than the last-level cache (and *read*, not written), fixed clocks if possible, compare
variants in the same process, check correctness every time. *Evidence:* the same rocBLAS kernel measured
3.2 ms and 3.9 ms in one run on the VM, so I treat <20% differences there as noise.

## E. PyTorch and ML performance

**Q: How does PyTorch reach rocBLAS/hipBLASLt?**
`at::cuda::blas` on ROCm builds calls rocBLAS (`preferred_blas_library("cublas")`) or hipBLASLt
(`"cublaslt"`), optionally through TunableOp. The `torch.cuda` namespace means "the GPU" on ROCm.
`torch.compile` (Inductor) generates Triton kernels and, with max-autotune, benchmarks Triton GEMM
templates against the BLAS call.

**Q: What is MFU and what did you get?**
Model FLOPs utilization = achieved training FLOP/s ÷ hardware peak, using ~6·params + attention FLOPs per
token. MiniGPT reached ~30% of the V710's fp16 peak after AMP, fused AdamW, and AOTriton attention (from 9%).

**Q: What made attention fast on AMD?**
Fused (flash) attention: never materialize the T x T score matrix, tile Q/K/V through LDS, online softmax.
On ROCm, SDPA uses **AOTriton** (ahead-of-time compiled Triton flash attention) or CK kernels. On RDNA3 it is
opt-in (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`). *Evidence:* AMP step 125 → 72 ms. And `torch.compile`
on top was slower (81 ms) because it fell back to the math path, so I verify which kernels actually ran.

## F. Debugging stories

| Situation | What I did | Result |
|---|---|---|
| GPU visible but driver failed: `Fatal error during GPU init` | `dmesg`: missing `gc_11_0_3` firmware and a blacklisted module in the cloud image | installed linux-firmware, removed the blacklist, documented the setup |
| training crashed with a segfault in `libhsa-runtime64` | bisected: one step OK, synced steps OK, crash only when 25+ unsynced steps were queued | bounded run-ahead (sync every 8 steps), no speed cost. Reproducer ready for a ROCm issue |
| HSA hardware exception poisoned the test process | traced it to token ids ≥ vocab in synthetic data (out-of-bounds gather) | fixed the generator, added a regression test |
| hipCUB gave a wrong sum | only in the `-mwavefrontsize64` build on RDNA | treated wave64-on-RDNA as unsupported for header-only libraries; my own kernels pass |
| a GEMV "exceeded" DRAM bandwidth | the cache flush was smaller than the 54 MB Infinity Cache | 512 MB read-flush; numbers became physical |


"""),
]
