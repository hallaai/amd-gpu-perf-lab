# GPU performance lab: full project brief

**Purpose of this file.** A self-contained summary of the project, so a reader (or an AI assistant) with
no access to the code can discuss it, review it, or extend it. It lists what was built, what was measured
(all numbers are real measurements), what went wrong and how it was fixed, the definitions used, and the
nuances and caveats behind each result.

**Scope.** GPU software performance engineering for AI/ML: CUDA/HIP, C++, Triton, BLAS libraries, GPU
profiling, PyTorch training performance, GPU architecture, memory hierarchy and ISA.

**Reading tip.** For each number, the interesting part is *why* it came out that way. Section 9 lists the
caveats. Where this file says "not measured", there is no number.

---

## 1. Hardware and software actually used

| Item | Value |
|---|---|
| GPU | AMD Radeon PRO V710 on Azure (`Standard_NV24ads_V710_v5`, East US), virtualized via SR-IOV (MxGPU) |
| Architecture | RDNA3, `gfx1101` (Navi32). Graphics-line GPU, **not** the datacenter CDNA line |
| Compute | 54 CUs (HIP reports 27 "multiprocessors" = WGPs, two CUs each), wave32 by default (wave64 optional) |
| Memory | 24 GB GDDR6 (25 712 MiB usable), 448 GB/s spec; 4 MB L2; 54 MB Infinity Cache (L3/MALL; rocminfo says 56 MiB) |
| Peaks used for rooflines | ~55 TFLOP/s FP16 with WMMA; ~27.6 TFLOP/s FP32 (needs RDNA3 dual-issue); ridge point ≈ 123 FLOP/byte (fp16) |
| On-chip | 64 KB LDS (shared memory) per workgroup; 1 536 VGPRs per SIMD lane budget (Navi32); up to 16 waves per SIMD |
| Software | Ubuntu 24.04, kernel 7.0, ROCm SDK 10.2 packages (`amdrocm-*`), PyTorch 2.14.1+rocm7.2, Triton 3.8, hipcc |
| NVIDIA | **No NVIDIA measurements.** The T4 quota was refused in 8 Azure regions; the code is written for both vendors |
| Spend | ≈ $7 for the main run + ≈ $2 for a second VM session (the `num_stages` sweep and re-executing the notebooks); cap $15. Resource group deleted after each session |

Comparison point used in explanations (not measured): MI300X = CDNA3, wave64, MFMA matrix cores,
8 XCD chiplets with their own L2, 256 MB Infinity Cache, 5.3 TB/s HBM3, 512 unified VGPR+AGPR per lane,
max 8 waves per SIMD.

---

## 2. Definitions (as used throughout)

| Term | Meaning, and the nuance that matters |
|---|---|
| **Kernel** | A function that runs on the GPU, launched once and executed by thousands of threads; each thread uses its index to pick its data. Every PyTorch GPU op becomes one or more kernels. |
| **Thread / lane** | One instance of the kernel. On AMD a thread is a *lane* of a wavefront. |
| **Warp** (NVIDIA) / **wavefront** (AMD) | The group of threads that executes **one instruction at the same time** (SIMT). NVIDIA: always 32. AMD CDNA (MI-series): 64. AMD RDNA: 32 by default, 64 optional (`-mwavefrontsize64`). Consequences: branch divergence happens *per warp* (both sides of an `if` run, lanes masked), memory coalescing is judged *per warp*, and warp-level primitives (`__shfl`, `__ballot`, reductions) work inside one warp without shared memory. Code that hard-codes 32 breaks on CDNA; `__ballot` returns a 64-bit mask on HIP. |
| **Block / workgroup** | A group of warps scheduled together on one SM/CU; they share shared memory/LDS and can `__syncthreads()`. |
| **Triton `num_warps`** | How many warps (wavefronts on AMD) execute one Triton *program* (one output tile). Threads per program = `num_warps × warp size` (×32 on NVIDIA/RDNA, ×64 on CDNA), so `num_warps=4` means 128 threads on the V710 but 256 on MI300X. |
| **SM / CU / WGP** | NVIDIA Streaming Multiprocessor ≈ AMD Compute Unit. RDNA pairs 2 CUs into a Work-Group Processor. |
| **SIMD** | The vector unit inside a CU that executes wavefronts; waves resident on it are interleaved to hide latency. |
| **Shared memory / LDS** | Fast on-chip scratchpad visible to one block (NVIDIA name / AMD Local Data Share). 64 KB per workgroup here. Has *banks*; lanes hitting the same bank serialize (bank conflicts). |
| **VGPR / SGPR / AGPR** | AMD vector registers (per lane), scalar registers (per wave), accumulation registers for MFMA (CDNA only). |
| **Occupancy** | Resident waves per SIMD, limited by registers, LDS and block size. More waves hide latency, but register blocking deliberately trades occupancy for data reuse. |
| **Coalescing** | Neighbouring lanes reading neighbouring addresses → few wide memory transactions. |
| **GEMM** | GEneral Matrix-Matrix multiply, `C = αAB + βC`. `M×N×K`: A is M×K, B is K×N, C is M×N; cost 2MNK FLOPs. Linear layers, attention matmuls and lowered convolutions are GEMMs. GEMV = matrix-vector (M=1). |
| **`D = 4096`** | In `examples/torch_profiler.py`: the width of the toy MLP. Each `nn.Linear(D, D)` is a 4096×4096 weight (16.8 M params, 64 MB fp32); with batch 64, one layer is a 64×4096×4096 GEMM. Same number as Llama-2-7B's hidden size. |
| **Linear + bias + GELU** | `y = GELU(x Wᵀ + b)`, the first half of a transformer MLP. Eager PyTorch: GEMM writes y to DRAM, a second kernel reads it back. A **fused epilogue** applies bias+GELU while the tile is still in registers. |
| **Epilogue** | The final part of a GEMM kernel that writes C; where bias/activation/quantization can be fused. |
| **Triton** | Python-embedded GPU language (OpenAI, bundled with PyTorch). You program a *tile* (`tl.load`, `tl.dot`, `tl.store`); the compiler handles thread mapping, vector loads, shared memory, matrix instructions and software pipelining. Compiles to PTX (NVIDIA) or AMDGCN (AMD) from one source. `torch.compile` generates Triton. |
| **Kernel stages / `num_stages`** | Software pipelining depth of the K-loop in a GEMM: how many K-tiles of A and B are being loaded ahead while the current one is multiplied. 1 = no overlap, 2 = double buffering, s = s−1 tiles prefetched. Cost: one more `(BM·BK + BK·BN)·bytes` of shared memory per stage → lower occupancy, and above the LDS limit the kernel will not compile. Section 6 measures the sweet spot. |
| **Tile / BLOCK_M, BLOCK_N, BLOCK_K** | The output tile one program computes (BM×BN) and the K-chunk loaded per loop iteration (BK). |
| **GROUP_M / tile swizzling** | Reordering programs so neighbours reuse the same rows of A from L2. |
| **Split-K** | Splitting a long K across workgroups and summing partials, so small-output GEMMs use the whole GPU. |
| **BLAS** | The standard linear-algebra API. NVIDIA: cuBLAS, cuBLASLt. AMD: **rocBLAS** (classic; kernels generated by **Tensile**), **hipBLASLt** (flexible "Lt" API with epilogues and algorithm enumeration, like cuBLASLt), hipBLAS (thin portability wrapper). |
| **Tensile kernel name** | e.g. `Cijk_Ailk_Bljk_HHS_BH_MT128x128x32_MI16x16x16_..._GSU4_..._ISA1101_..._WS32`: layout of A/B, data types (H=half, S=single), macro tile, matrix instruction (MI = WMMA/MFMA shape), GSU = split-K factor, target ISA, wave size. `Bias`/`UserArgs` in the name ⇒ hipBLASLt. |
| **TunableOp** | PyTorch feature (`PYTORCH_TUNABLEOP_ENABLED=1`): times every rocBLAS + hipBLASLt (or cuBLAS + cuBLASLt) solution per GEMM shape and keeps the fastest in a CSV. |
| **torch.compile / Inductor / max-autotune** | PyTorch compiler; its backend that emits Triton; the mode that benchmarks Triton GEMM templates (with fused epilogues) against BLAS per shape. |
| **AMP** | Automatic mixed precision: matmuls in fp16/bf16 on matrix cores, sensitive ops in fp32. |
| **WMMA / MFMA / Tensor Cores** | Matrix instructions: RDNA3 WMMA, CDNA MFMA, NVIDIA Tensor Cores (mma). fp32 GEMMs do not use them on RDNA3. |
| **AOTriton** | AMD's ahead-of-time compiled Triton flash-attention used by PyTorch SDPA on ROCm. Opt-in on RDNA3: `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. |
| **Roofline / arithmetic intensity** | FLOPs per DRAM byte. Below the ridge point (peak FLOP/s ÷ bandwidth) a kernel is memory-bound. |
| **GPU busy %** | Kernel time ÷ step time. Below 100% the GPU is waiting for the CPU. |
| **MFU** | Model FLOPs utilization: achieved training FLOP/s ÷ hardware peak. |
| **rocprofv3** | AMD profiler: kernel/HIP-API/memcopy traces, per-kernel stats, Perfetto output, hardware counters (`--pmc`). Role of Nsight Systems (+ raw counters). |
| **rocprof-compute (Omniperf)** | AMD speed-of-light / roofline / memory-chart analysis. Role of Nsight Compute. **Supports Instinct GPUs only, refused gfx1101.** |
| **rocprof-sys (Omnitrace)** | Whole-application CPU+GPU timeline tracing. |

---

## 3. What was built

```
labs/         C++ kernels, one source for nvcc and hipcc (common/gpu_compat.h maps cuda*→hip*)
  01_bandwidth   copy, uncoalesced copy, vectorized copy
  02_reduction   atomic, shared-memory tree, warp-shuffle, hipCUB/CUB; wave32 and wave64 builds
  03_matmul      six-step FP32 GEMM ladder k1..k6 vs hipBLAS SGEMM
  04_cutlass     CUTLASS GEMM with GELU epilogue (NVIDIA only, not run)
  05_blaslt      hipBLASLt / cuBLASLt algorithm enumeration and timing
  06_wavefront   wave-width porting bugs reproduced (ballot mask, shuffle offsets)
pyperf/       bench.py (GPU-event timing, read-only cache flush), models.py, Triton kernels, C++ extension
experiments/  e01 profiler review, e02 RMSNorm ladder, e03 fusion, e04 BLAS, e05 kernels, e06 training,
              e07 num_stages / num_warps sweep
tests/        pytest: 32 GPU tests (kernels vs references, model regressions; pass on the V710) + repo checks
notebooks/    00..06 executed course notebooks with charts (the deliverable)
scripts/      azure/gpu-vm.ps1 (create/sync/ssh/stop/delete), setup_amd.sh, setup_nvidia.sh, run_all.sh
```

Notebooks: 00 start here (vocabulary, setup story, problem→fix table) · 01 HIP/ROCm and wavefronts ·
02 rocBLAS/hipBLASLt/Triton/fusion (+ the `num_stages` sweep) · 03 profiling with rocprofv3/Omniperf ·
04 training optimization · 05 Q&A from measurements · 06 bottleneck map (Omniperf explained, data-path diagram with
each case pinned to its bottleneck level, roofline with before→after arrows, CU-utilisation schemas).

Bottleneck levels found, top to bottom of the data path: CPU/sync (embedding v0, 69% GPU busy) → library
algorithm choice (hipBLASLt heuristic 2.9×) → work distribution (DCNv2 35×8192×35 GEMM on 1 of 54 CUs; long-K
with 4 programs) → DRAM traffic (unfused pointwise chain, 33% → 78% of bandwidth) → cache/coalescing
(11× L2 requests) → LDS (num_stages limit, bank conflicts, barriers) → registers (num_warps spills) →
matrix cores (fp32 MiniGPT, MFU 9% → 30% with fp16). The MLP of `examples/torch_profiler.py` at batch 64 is
memory-bound (AI ≈ 62 < ridge 123; batch 1–64 all take ~0.73 ms), compute-bound from batch 512 (22.6 TF/s).

---

## 4. Results: kernels and libraries (all measured on the V710)

### 4.1 Memory and reductions
| Measurement | Result | Lesson |
|---|---|---|
| Plain copy | ~373 GB/s (spec 448) | ~83% of spec is a normal achievable fraction |
| Uncoalesced copy (lanes 32 KB apart) | ~96 GB/s, ~4× slower; counters: 11× more L2 requests | coalescing is judged per warp |
| LDS tree reduction, wave32 → wave64 (same source, compile flag) | 224 → 384 GB/s (1.7×) | half the waves, 46% fewer instructions (`SQ_WAVES`, `SQ_INSTS_*` counters) for a barrier-heavy kernel |
| hipCUB `DeviceReduce` under `-mwavefrontsize64` on RDNA | **wrong sum** (error 7.9e3) | header-only rocPRIM is validated for the arch's default wave size; own kernels correct in both |
| Naive `atomicAdd` reduction | not catastrophic | ISA shows the **AMDGPU atomic optimizer**: wave-level reduction (`s_ctz_i32_b32` + `v_readlane_b32` loop, `v_mbcnt`) then **one** `global_atomic_add_f32` per wave |

### 4.2 FP32 GEMM ladder, 4096³ (lab 03)
| Step | Idea | GFLOP/s |
|---|---|---|
| k1 naive | one thread per C element, reads from DRAM | 455 |
| k2 coalesced | better index mapping | 395 (not faster: caches already hid it) |
| k3 LDS tiling | each loaded value reused 32× | 1 801 |
| k4 1-D register blocking | each thread computes a column of outputs | 3 428 |
| k5 register blocking 8×8 | 16 loads feed 64 FMAs; 144 VGPRs (10 waves/SIMD) yet 3.9× faster than k3 (24 VGPRs, 16 waves) | 7 039 |
| k6 vectorized float4, transposed tile | bank conflicts halved vs k5 | **9 450** |
| hipBLAS SGEMM | vendor | 7 744 |
ISA of k6 shows `v_dual_fmac_f32` (RDNA3 dual-issue), the source of the FP32 peak.
Nuance: beating vendor SGEMM at one square size on one GPU is not "better than BLAS" in general;
BLAS must be good on every shape.

### 4.3 BLAS selection and tuning (fp16 unless stated)
| Experiment | Result |
|---|---|
| rocBLAS vs hipBLASLt (`torch.backends.cuda.preferred_blas_library("cublas"/"cublaslt")`; on ROCm `cublas` = rocBLAS, `cublaslt` = hipBLASLt; `ck` unavailable on gfx1101) | similar on square shapes; differences shape-dependent |
| hipBLASLt algorithm search, 256×256×65536 | heuristic #0 = 0.968 ms, best of 32 (#25) = 0.338 ms → **2.9×** |
| TunableOp | ~2× on GEMV / skinny / long-K shapes (picked `Gemm_Hipblaslt_*`); "Default" kept for square shapes |
| Triton GEMM vs BLAS | 79–87% of rocBLAS (e.g. 4096³: 34.2 vs 42.2 TFLOP/s) |
| fp32 rocBLAS kernels | Tensile names end in `WS64`: wave64 kernels even on RDNA |

### 4.4 Fusion
| Workload | Eager | Hand Triton fused | `torch.compile` default | `max-autotune` |
|---|---|---|---|---|
| Linear+bias+GELU 8192×4096×1024 fp16 | 2.87 ms | 2.94 ms | 2.86 ms | **1.87 ms** (`triton_tem_fused_addmm_gelu`) |
| RMSNorm | 4.0 ms (6 kernels) | Triton 0.39 ms (10×) | | hand HIP C++ ext 0.49 ms (slower than Triton) |
Nuance: the hand Triton kernel did *not* win, because its GEMM part is only ~80% of BLAS; the fusion
saving was eaten by the slower mainloop. max-autotune won by searching tile configs for this shape.

---

## 5. Results: training optimization of three models

| Model | Before → after (step time) | Diagnosis (evidence) | Fix | What changed |
|---|---|---|---|---|
| Embedding text classifier (from `examples/torch_embeddings.ipynb`) | 22.5 → 3.25 ms (6.9×) | GPU busy 69%: DataLoader on CPU + per-step `.item()` sync | data kept on GPU, no per-step sync, EmbeddingBag / Triton bag kernel, fused Adam, torch.compile | mostly Python data code + one flag; 2.3× before touching any kernel |
| DCNv2 ranker (tabular ranking) | 3.87 → 1.17 ms (3.3×) | GPU busy 94% (so CUDA graphs did nothing); rocBLAS ran fp32 weight-gradient GEMMs 35×8192×35 on **one workgroup** of a 54-CU GPU (no split-K) | AMP fp16 / hipBLASLt / TunableOp / max-autotune | library kernel choice + precision flag |
| MiniGPT (char-level) | 238 → 70 ms (3.4×), MFU 9% → ~30% | fp32 GEMMs without matrix cores; SDPA silently fell back to unfused math attention on RDNA3 | AMP fp16, fused AdamW, AOTriton flash attention (env flag) | precision flag + environment flag; `torch.compile` on top was slower (81 ms) because it used the math path |

Review of the starter script `examples/torch_profiler.py` (7 findings) included: profile after warm-up with a
schedule, sort by device time not CPU time, export a Perfetto trace, sync correctly, and check GPU busy %.

---

## 6. Kernel stages (`num_stages`) and `num_warps`: the sweet spot

Experiment `experiments/e07_pipeline_stages.py`: a plain Triton fp16 GEMM (fp32 accumulate), every
config compiled separately (no autotuner) so the compiler's LDS bytes, registers and spills are recorded;
timed in 3 shuffled rounds, median of round medians (per-config spread was small, e.g. 3.00–3.12 ms).
Device reports `warp_size = 32`, 64 KB shared memory per block, Triton 3.8.

**What a "stage" is.** Each K-loop iteration loads a BM×BK tile of A and a BK×BN tile of B
(DRAM → LDS → registers) and multiplies them. `num_stages = s` keeps s−1 future tiles loading while the
current one computes. LDS used ≈ s × (BM·BK + BK·BN) × 2 bytes: measured 16 KB/stage for 128×128×32 and
32 KB/stage for 128×128×64 (with s=1 the compiler used only 8 KB / 16 KB, i.e. no prefetch buffer).

**num_stages sweep, TFLOP/s (rocBLAS reference: square 40.7, MLP 41.2, long-K 9.4)**

| Shape | Tile, warps | s=1 | s=2 | s=3 | s=4 | s=5 |
|---|---|---|---|---|---|---|
| square 4096³ | 128×128×32, 4 | 43.8 | **44.5** | 37.8 | 35.8 | 35.6 |
| square 4096³ | 128×128×64, 4 | 11.6 | **35.6** | 32.4 | refused (96 KB) | refused (128 KB) |
| square 4096³ | 64×64×64, 4 | **35.3** | 30.9 | 31.5 | 27.7 | 28.4 |
| square 4096³ | 128×128×32, 8 | 42.1 | **44.3** | 39.8 | 33.3 | 33.2 |
| MLP 8192×4096×1024 | 128×128×32, 4 | 42.6 | **42.8** | 37.4 | 32.7 | 35.0 |
| MLP 8192×4096×1024 | 128×128×64, 4 | 15.4 | **33.1** | 29.3 | refused | refused |
| MLP 8192×4096×1024 | 64×64×64, 4 | **36.4** | 33.7 | 34.1 | 25.8 | 27.4 |
| long-K 256×256×65536 | 64×64×64, 4 | **8.8** | 7.9 | 7.6 | 7.6 | 7.4 |
| long-K 256×256×65536 | 128×128×32, 8 | 3.3 | **6.1** | 4.4 | 4.2 | 4.2 |

Refusal message (verbatim): `out of resource: shared memory, Required: 98304, Hardware limit: 65536.
Reducing block sizes or num_stages may help.`

**Conclusions**
1. Sweet spot on the V710 = **2 stages** (double buffering) for 128×128 tiles; 3+ stages were 15–25% slower
   (more LDS per workgroup → fewer resident workgroups, and latency was already hidden).
2. 1 → 2 stages matters most for large K-tiles: 128×128×64 went 11.6 → 35.6 TFLOP/s (3×). For 128×128×32,
   1 vs 2 stages was within noise.
3. The 64 KB LDS limit is a hard wall (4 stages × 32 KB refused). GPUs with more shared memory
   (H100: up to 228 KB per SM; MI300X LDS is also 64 KB per CU) have different optima → the reason autotuning exists.
4. Small tiles (64×64×64) preferred **1 stage**: occupancy already hid latency.
5. Long-K with 128×128 tiles = only 4 programs on 54 CUs (~7% of the GPU): a parallelism problem, not a
   pipelining one. 64×64 tiles (16 programs, 0.98 ms) or split-K (rocBLAS 0.92 ms) fix it.
6. The earlier autotuned Triton GEMM (section 4.3) chose 3 stages for 4096³, ~18% slower than 2 in this sweep:
   single-shot autotuning on a noisy (virtualized, ~20% clock variance) GPU can pick the wrong config.
7. Best plain Triton config (44.5 TF) matched rocBLAS (40.7 TF) on 4096³ within noise; the 79–87% in 4.3
   came from the autotuner's choice plus boundary masks.

**num_warps sweep (128×128×32, 2 stages)**

| num_warps (threads on V710) | VGPRs | spills | square 4096³ TFLOP/s | long-K TFLOP/s |
|---|---|---|---|---|
| 1 (32) | 256 | 710 | 3.1 | 0.2 |
| 2 (64) | 256 | 303 | 4.4 | 0.6 |
| 4 (128) | 224 | 0 | 40.5 | 3.6 |
| 8 (256) | 141 | 0 | **44.6** | **6.2** |
| 16 (512) | 99 | 0 | 34.6 | 3.7 |

1–2 warps: the 128×128 fp32 accumulator (16 384 values) over 32–64 threads = 256–512 values per thread →
hits the 256-VGPR cap → hundreds of spills → 10× slower. 4–8 warps: fits, no spills. 16: more barrier and
LDS overhead. On long-K, 8 warps helped most because with only 4 programs, warps per program are the only
parallelism. Nuance: on CDNA (wave64) `num_warps=4` is already 256 threads, so the same setting means
different thread counts on different AMD GPUs.

---

## 7. Problems hit and how each was fixed

### Infrastructure
| Problem | Diagnosis | Fix |
|---|---|---|
| New subscription had GPU quota 0 | `az vm list-usage` | quota requests |
| NVIDIA T4 quota refused in 8 regions (`QuotaNotAvailableForResource`) | `az quota request show` | needs a manual support request; not done |
| AMD V710 quota | approved in minutes | — |
| Trusted Launch / Secure Boot blocks unsigned kernel modules | — | `--security-type Standard` |
| `amdgpu` **blacklisted** by the Azure image | `grep -rn amdgpu /etc/modprobe.d` | comment out, `update-initramfs -u` |
| `Fatal error during GPU init`: firmware `gc_11_0_3_*.bin`, `sdma_6_0_3.bin` missing | `dmesg \| grep amdgpu` | `apt install linux-firmware`, reboot |
| ROCm packages renamed (`amdrocm-*`, ROCm 10.2) | `apt-cache search amdrocm` | install new names |
| Second VM: PyTorch said `No CUDA GPUs are available` although `/dev/kfd` existed | `/dev/kfd` and `/dev/dri/renderD128` are `root:render 0660` | add the user to `render,video` (now in `scripts/setup_amd.sh`) |
| Windows `tar` crashed on a non-ASCII file name | exit code | Git's GNU tar |
| `nohup` kept SSH sessions hanging | — | `setsid … </dev/null` |
| `grep -m1` + `pipefail` killed `build.sh` silently | exit codes | capture then parse |
| SSH reset after home IP changed | NSG allowed only the old /32 | update NSG rule |

### Software / GPU
| Bug | Root cause | Fix |
|---|---|---|
| MiniGPT fp32 segfault in `libhsa-runtime64` (autograd thread) | CPU queued 25+ unsynced steps (tens of thousands of kernels) ahead of a slow GPU; bisected: synced or ≤20 steps fine, 30+ crash. ROCm runtime issue | bounded run-ahead: `synchronize()` every 8 steps, no measurable cost (240 vs 235 ms) |
| `HSA_STATUS_ERROR_EXCEPTION`, then all later tests failed | synthetic token ids ≥ vocab → out-of-bounds gather; on AMD a GPU memory fault poisons the process | fix generator, regression test |
| `max-autotune` segfault after tuning a 35×8192×35 GEMM | framework bug | run in its own process |
| MiniGPT loss ~250 at step 0 (expected ln 65 ≈ 4.2) | default N(0,1) embedding tied to output layer | GPT-2 init (std 0.02) + test |
| `.view()` on sliced tensor | non-contiguous | `.reshape()` |
| 1-ulp test failure at n = 1 000 003 | Triton fuses `x*s+b` into FMA (one rounding) | tolerance, documented |
| GEMV "beat" DRAM peak | 64 MB cache flush < 54 MB Infinity Cache + write-flush leaves dirty lines | 512 MB **read** flush |
| rocprofv3 crash at exit on a script using torch.profiler | both hook rocprofiler-sdk | profile a plain target script |
| TunableOp `write_file()` AttributeError | API change in PyTorch 2.14 | `get_results()` |
| rocprof-compute "gfx1101 NOT supported" | Omniperf targets Instinct | manual counter analysis with `rocprofv3 --pmc` |

---

## 8. Profiling workflow demonstrated

1. `torch.profiler` with a schedule (wait/warmup/active), sort by device time, Perfetto trace → GPU busy %.
2. `rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --stats` → per-kernel stats, API stats,
   gaps between kernels (CPU-bound phases visible as gaps).
3. `rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS GL2C_HIT GL2C_MISS SQC_LDS_BANK_CONFLICT SQ_WAIT_INST_ANY`
   → median per dispatch; used to explain wave64 speed-up, uncoalesced L2 traffic, bank conflicts.
   `GRBM_GUI_ACTIVE` reads 0 under MxGPU virtualization.
4. Occupancy by hand from `.amdhsa_next_free_vgpr` / LDS size in the ISA metadata.
5. Kernel-name decoding (Tensile) to see which BLAS algorithm ran.
NVIDIA equivalents named but not run: Nsight Systems (`nsys profile`), Nsight Compute (`ncu --set full`).

---

## 9. Nuances and caveats (important for honest discussion)

* **One RDNA3 GPU, virtualized.** Methods transfer to MI300X; absolute numbers and best configs do not
  (wave64, MFMA, 8 XCDs, 256 MB IC, more LDS bandwidth, different occupancy limits).
* **~20% run-to-run noise** on large compute-bound kernels (same rocBLAS kernel: 3.2 vs 3.9 ms in one run).
  Differences below that are not claimed.
* Numbers are medians of 20–50 repetitions within a run, not distributions across runs.
* fp32 on RDNA3 does not use WMMA; fp16 does. Many "fp32 is slow" findings are really "no matrix cores".
* `torch.compile` is not automatically faster: it lost on MiniGPT when attention fell back to math SDPA.
  Always check which kernels actually ran (profiler kernel names).
* TunableOp gains are shape-specific; for square GEMMs the default heuristic was already best.
* The CUTLASS lab, NVIDIA Nsight runs and T4 numbers do **not** exist.

---

## 10. Suggested follow-ups (not done)

* Run the same suite on NVIDIA (T4/A10/H100) and on MI300X; compare best tiles and `num_stages`.
* Composable Kernel (CK) GEMM with a fused epilogue (CK unavailable on gfx1101 in this PyTorch build).
* File a ROCm issue with the run-ahead crash reproducer.
* FP8 / bf16 paths, and decode-phase LLM inference (memory-bound GEMV, paged attention, vLLM).
