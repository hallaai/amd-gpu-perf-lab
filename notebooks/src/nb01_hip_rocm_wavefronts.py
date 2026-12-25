NAME = "01_hip_rocm_wavefronts"

CELLS = [
("md", r"""
# 01 · HIP, ROCm and wavefronts on a real AMD GPU

Goal: be able to explain **how an AMD GPU executes your code**, what changes between CUDA and HIP, why
**wavefront width (32 vs 64)** matters, and what the C++ labs measured on the Radeon PRO V710.
Cells marked **LIVE** compile and run code on the GPU when the notebook is executed (on the Azure VM);
the other cells read the saved results.
"""),
("code", r"""
import sys, os, re, json, shutil, subprocess, textwrap
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd, matplotlib.pyplot as plt
import nbplot as nb
REPO = Path.cwd().parent
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]
LABS = nb.labs(TAG)
HIPCC, NVCC = shutil.which("hipcc") or "/opt/rocm/bin/hipcc", shutil.which("nvcc")
HAVE_HIP = Path(HIPCC).exists()
def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (p.stdout + p.stderr).strip()
print("results:", TAG, "| hipcc:", HAVE_HIP, "| nvcc:", bool(NVCC))
"""),
("md", r"""
## 1. The ROCm software stack (what was installed on the VM, bottom to top)

```
 your code:     PyTorch (ROCm build)   Triton (AMD backend)   vLLM / SGLang   HIP C++ kernels
 libraries:     rocBLAS (Tensile kernels)   hipBLASLt   MIOpen (convs)   RCCL (collectives)
                rocPRIM / hipCUB (scan, reduce, sort)   Composable Kernel (CK: GEMM/attention templates)
 compiler:      hipcc / amdclang++  ->  LLVM AMDGPU backend  ->  AMDGCN ISA in a code object (.hsaco)
 runtime:       HIP runtime  ->  ROCr (HSA runtime)  ->  KFD (the /dev/kfd compute interface)
 kernel driver: amdgpu (in-kernel module; needs the GPU firmware from linux-firmware)
 tools:         rocminfo, amd-smi, rocprofv3, rocprof-compute (Omniperf), rocprof-sys (Omnitrace), rocgdb
```

The CUDA equivalents: cuBLAS ↔ rocBLAS, cuBLASLt ↔ hipBLASLt, cuDNN ↔ MIOpen,
NCCL ↔ RCCL, CUB ↔ hipCUB/rocPRIM, CUTLASS ↔ Composable Kernel, nvcc ↔ hipcc, PTX/SASS ↔ AMDGCN ISA,
nvidia-smi ↔ amd-smi, Nsight Systems ↔ rocprofv3 traces / rocprof-sys, Nsight Compute ↔ rocprof-compute.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): the stack above as a picture, with the three ways code reaches the GPU
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.rocm_stack(); plt.show()
"""),
("md", r"""
**Where Triton sits.** Triton is at the *your code* level, next to PyTorch. You write the kernel in Python and
Triton compiles it through LLVM straight to AMDGCN, bypassing hipcc and the libraries. `torch.compile`
generates such Triton kernels automatically, but for plain GEMMs PyTorch still calls rocBLAS or hipBLASLt.

**hipcc** is AMD's compiler driver for HIP (the nvcc counterpart, a wrapper around amdclang++). It splits a
file into host code (ordinary C++) and device kernels, which LLVM lowers to AMDGCN for one target
(`--offload-arch=gfx1101`). **Where `warpSize` comes from:** inside a kernel it is a compile-time constant:
the compiler knows the wave width, bakes it into the code and records the mode in the kernel descriptor, and
the GPU launches the kernel in that mode, so device-side `warpSize` is always right. Host-side
`hipDeviceProp_t::warpSize` describes the *card*, not the kernel: on the V710 it says 32 even for a
`-mwavefrontsize64` build.
"""),
("code", r"""
# LIVE: what ROCm reports about this GPU
if HAVE_HIP:
    info = sh("rocminfo")
    keep = [l.strip() for l in info.splitlines() if re.search(r"Marketing Name|Name:\s+gfx|Compute Unit|Wavefront Size|Workgroup Max Size|Max Waves Per CU|LDS|L2|L3|Cache Info", l)]
    print("\n".join(dict.fromkeys(keep)))
    print(sh("amd-smi static --asic --vram 2>/dev/null | head -40"))
else:
    print("not on a ROCm machine; see results/hip_v710/logs/amd_smi.log")
"""),
("md", r"""
How to read it: the first agent is the host CPU (an EPYC with 24 vCPUs on this VM), the second is the GPU.
The GPU lines say `gfx1101`, **54 compute units**, wavefront size 32, **32 waves per CU** (16 per SIMD,
2 SIMDs per CU), 4 MB L2, and an L3 of 57 344 KB (56 MiB), which is the Infinity Cache. AMD's product
page lists 54 MB. Either way, a benchmark's cache flush must be larger than that. `amd-smi` shows GDDR6 with a 224-bit bus, and 25.7 GB of VRAM visible to this VM slice.

## 2. AMD hardware in NVIDIA words

| Concept | NVIDIA | AMD | Notes |
|---|---|---|---|
| core that runs thread blocks | SM (Streaming Multiprocessor) | CU (Compute Unit); RDNA groups 2 CUs into a **WGP** | HIP's `multiProcessorCount` = 27 on the V710: it counts WGPs (rocminfo: 54 CUs) |
| lockstep thread group | warp = 32 | wavefront = **64 on CDNA** (MI100/200/300), **32 by default on RDNA** (Radeon, V710; wave64 optional) | never hard-code the width: use `warpSize` |
| thread block | block / CTA | workgroup | max 1024 threads on both |
| on-chip scratchpad | shared memory | **LDS** (Local Data Share), 64 KB per workgroup here | bank conflicts exist on both |
| registers | per-thread registers | **VGPRs** (one value per lane) + **SGPRs** (one value per wave: loop counters, pointers) | the compiler moves wave-uniform values to SGPRs |
| matrix units | Tensor Cores (HMMA, wgmma) | **MFMA** on CDNA (`v_mfma_*`), **WMMA** on RDNA3 (`v_wmma_*`) | used by rocBLAS/hipBLASLt/Triton/CK |
| divergence | per-thread PCs since Volta | **EXEC mask**: both sides of a branch run, inactive lanes masked | `v_cmpx` + `s_cbranch_execz` in the ISA below |
| last-level cache | L2 | L2 **plus Infinity Cache** (MALL): 54 MB on the V710, 256 MB on MI300X | benchmark flushes must exceed it |
| chiplets | (Blackwell: 2 dies) | MI300X = 8 **XCDs** (38 CUs each, own 4 MB L2) | workgroups are spread round-robin over XCDs, so L2 is not shared: locality-aware tile ordering matters |

| GPU | arch | units | wave | memory | bandwidth | FP16 matrix peak | FP32 peak |
|---|---|---|---|---|---|---|---|
| **AMD Radeon PRO V710** (used here) | RDNA3, gfx1101 | 54 CU | 32 (64 opt.) | 28 GB GDDR6 (+54 MB Infinity Cache) | 448 GB/s | 55 TFLOPS (WMMA) | 27.6 TFLOPS (dual-issue) |
| AMD Instinct MI300X (the datacenter target) | CDNA3, gfx942 | 304 CU / 8 XCD | 64 | 192 GB HBM3 (+256 MB IC) | 5.3 TB/s | 1307 TFLOPS | 163 TFLOPS (matrix) |
| NVIDIA T4 (requested, quota refused) | Turing, sm_75 | 40 SM | 32 | 16 GB GDDR6 | 320 GB/s | 65 TFLOPS | 8.1 TFLOPS |

**CDNA vs RDNA in one sentence:** CDNA (Instinct) is the compute line - wave64, MFMA, HBM, no graphics
hardware; RDNA (Radeon) is the graphics line - wave32 by default, WMMA, GDDR. The V710 is RDNA3, so the
programming model is the same as MI300X but the tuning numbers are not.
"""),
("md", r"""
### The table as pictures

Four views of the same hardware: how your threads are grouped and spread over the CUs; what is inside one CU
on each architecture; the memory pyramid; and why MI300X's chiplets make tile *order* matter.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): thread → wave → workgroup → grid → CUs
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.execution_hierarchy(); plt.show()
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): one compute unit, RDNA3 vs CDNA3 (simplified)
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.cu_anatomy(); plt.show()
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): memory levels with V710 and MI300X sizes
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.memory_hierarchy(); plt.show()
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): MI300X: 8 XCDs, private L2s, shared Infinity Cache
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.mi300x_chiplets(); plt.show()
"""),
("md", r"""
## 3. HIP in five minutes (LIVE)

A HIP kernel is CUDA syntax with a different runtime prefix. The kernel body is identical: `__global__`,
`blockIdx`, `threadIdx`, `__shared__`, `__syncthreads()`. On the host: `hipMalloc`, `hipMemcpy`,
`kernel<<<grid, block>>>(...)`, `hipDeviceSynchronize`. The cell below writes, compiles and runs one.
"""),
("code", r"""
src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
// Every HIP call returns an error code (marked [[nodiscard]]): check all of them.
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  printf("%s failed: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)
__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
  if (i < n) c[i] = a[i] + b[i];                   // guard: the last block may overhang
}
int main() {
  const int n = 1 << 20; size_t bytes = n * sizeof(float);
  float *a, *b, *c, *h = (float*)malloc(bytes);
  CHECK(hipMalloc(&a, bytes)); CHECK(hipMalloc(&b, bytes)); CHECK(hipMalloc(&c, bytes));
  for (int i = 0; i < n; ++i) h[i] = 1.0f;
  CHECK(hipMemcpy(a, h, bytes, hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, h, bytes, hipMemcpyHostToDevice));
  vadd<<<(n + 255) / 256, 256>>>(a, b, c, n);         // 4096 workgroups of 256 threads
  CHECK(hipGetLastError());                           // launch errors are only visible here
  CHECK(hipMemcpy(h, c, bytes, hipMemcpyDeviceToHost)); // waits for the kernel (same stream)
  int warp; CHECK(hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0));
  printf("ok | c[0]=%.1f c[n-1]=%.1f | device warpSize=%d\n", h[0], h[n-1], warp);
  CHECK(hipFree(a)); CHECK(hipFree(b)); CHECK(hipFree(c)); free(h);
  return 0;
}
'''
work = Path("/tmp/nb_hip"); work.mkdir(exist_ok=True)
(work / "vadd.hip").write_text(src)
if HAVE_HIP:
    print(sh(f"cd {work} && {HIPCC} -O3 --offload-arch=gfx1101 vadd.hip -o vadd && ./vadd"))
else:
    print("hipcc not available here")
"""),
("md", r"""
### Porting CUDA code: hipify vs one portable source

* **hipify-perl / hipify-clang** rewrite a `.cu` file into HIP (`cudaMalloc` → `hipMalloc`,
  `__shfl_xor_sync` → `__shfl_xor_sync` (HIP 6.2+, 64-bit mask) ...). Good for a one-off port.
* **One source for both** (this repo, `labs/common/gpu_compat.h`, the llama.cpp approach): a header maps
  `gpuMalloc` → `cudaMalloc` or `hipMalloc`, and wraps the few real differences (shuffles, lane masks).
* PyTorch C++/CUDA extensions are hipified automatically on ROCm (`torch.utils.cpp_extension`): our
  RMSNorm extension (`pyperf/kernels/cuda_ext.py`) compiled unchanged.
"""),
("code", r"""
# LIVE: what hipify-perl does to a CUDA snippet
cuda_snippet = r'''
__global__ void scale(float* x, float s, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] *= s; }
int main() { float* d; cudaMalloc(&d, 1024 * sizeof(float)); scale<<<4, 256>>>(d, 2.f, 1024);
             cudaDeviceSynchronize(); float v = __shfl_xor_sync(0xffffffff, 1.f, 1); cudaFree(d); }
'''
(work / "scale.cu").write_text(cuda_snippet)
hipify = shutil.which("hipify-perl") or "/opt/rocm/bin/hipify-perl"
print(sh(f"{hipify} {work/'scale.cu'}") if Path(hipify).exists() else "hipify-perl not installed")
"""),
("md", r"""
## 4. Wave32 vs wave64: the bugs, measured (lab 06)

`labs/06_wavefront/wavefront.cu` is built twice on the V710: default (wave32) and with
`-mwavefrontsize64` (the MI300X width). Same source, same GPU:

* **32-bit ballot mask.** `__ballot(pred)` returns a 64-bit lane mask on HIP. CUDA code stores it in a
  32-bit `unsigned` → on wave64 lanes 32..63 disappear. Fix: `unsigned long long` + `__popcll`.
* **Hard-coded 64 lanes.** AMD-first code starts a reduction at `shfl_down(v, 32)`. On a 32-wide wave that
  offset is out of range and returns the lane's *own* value, so values are counted twice. Fix: start at
  `warpSize / 2`.
* **Host-side trap.** `hipDeviceProp_t::warpSize` (host) still says 32 for the wave64 binary: only the
  kernel knows the width it was compiled for. Read `warpSize` inside the kernel.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): the two porting bugs, lane by lane
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.wave_masks(); plt.show()
"""),
("code", r"""
w = LABS[LABS.lab == "wavefront"] if len(LABS) else pd.DataFrame()
corr = w[w.variant == "correctness"]
if len(corr):
    t = corr[["build", "warp_size", "ballot_full_ok", "ballot_32bit_ok", "sum_hardcoded64_ok", "sum_generic_ok"]]
    display(t.rename(columns={"ballot_full_ok": "ballot, 64-bit mask OK", "ballot_32bit_ok": "ballot, 32-bit mask OK",
                              "sum_hardcoded64_ok": "sum, hard-coded 64 OK", "sum_generic_ok": "sum, warpSize-generic OK"}))
    copies = w[w.variant.str.startswith("copy_block")][["build", "block", "warp_size", "gbps"]]
    display(copies)
print(sh(f"sed -n '/^__global__ void count_positive_truncated/,/^}}/p;/^__global__ void sum_hardcoded64/,/^}}/p' {REPO}/labs/06_wavefront/wavefront.cu"))
"""),
("md", r"""
**Reading the table.** The wave32 build gets the hard-coded-64 sum wrong, the wave64 build gets the 32-bit
ballot wrong, and the `warpSize`-generic versions are right in both. Blocks of 32 threads on wave64 leave
half of every wavefront idle, but for a *memory-bound* copy the bandwidth barely moves: DRAM is the limit,
not the lanes. That cost shows up in compute-bound kernels.

The reduction lab was also built for wave64; compare the two builds below (same kernels, same GPU).
"""),
("code", r"""
red = LABS[LABS.lab == "reduction"] if len(LABS) else pd.DataFrame()
if len(red):
    piv = red.pivot_table(index="variant", columns="build", values="gbps", sort=False).reset_index()
    cols = [c for c in ("default", "wave64") if c in piv]
    nb.grouped(piv, "variant", cols, [f"{c} build" for c in cols], "Reduction bandwidth, wave32 (default) vs wave64 build",
               "GB/s (higher is better)", colors=[nb.BLUE, nb.AQUA][: len(cols)], fmt="{:,.0f}")
    plt.show(); display(piv.round(1))
"""),
("md", r"""
Two results to remember:

* **`smem_tree` is 1.7x faster in the wave64 build** (224 → 384 GB/s). It does one element per thread and
  then 8 barrier-separated LDS steps per block, so it is limited by instructions, not DRAM. A 256-thread
  block is 8 waves in wave32 and 4 in wave64, and each wave instruction covers twice the elements.
  Notebook 03 confirms it with counters: half the waves, 46% fewer instructions. The shuffle versions are
  DRAM-bound and do not change.
* **hipCUB's `DeviceReduce` returns a wrong sum in the wave64 build** (`ok = False`, error ~7.9e3). The likely
  cause (not traced in the rocPRIM source): rocPRIM is header-only and picks its kernel configuration by
  target architecture, and for gfx1101 that configuration assumes wave32. Compiling the same headers with
  `-mwavefrontsize64` breaks the assumption silently. A vendor library is only
  validated for the configurations it is tested in. Our own `warpSize`-generic kernels are correct in both builds.

## 5. Lab 01 · memory bandwidth

A memory-bound kernel can only be as fast as DRAM. Expectations on the V710: ~448 GB/s spec.
`copy_uncoalesced` reads the same bytes column-by-column (neighbouring threads 32 KB apart), so every
fetched 32-byte sector delivers one useful float.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): lanes vs 32-byte sectors, coalesced and not
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.coalescing(); plt.show()
"""),
("code", r"""
bw = LABS[(LABS.lab == "bandwidth")] if len(LABS) else pd.DataFrame()
if len(bw):
    bw = bw[bw.build == "default"] if "build" in bw else bw
    nb.ladder(bw, "variant", "gbps", f"Lab 01 · effective bandwidth on {TAG} (spec 448 GB/s)", "GB/s", fmt="{:,.0f}")
    plt.show(); display(bw[["variant", "ms", "gbps"]].round(3))
"""),
("md", r"""
**Takeaway:** coalescing is the first thing to check in any slow kernel: a warp/wavefront's 32 or 64
loads should cover contiguous bytes. On the V710 the column-wise read lost ~4x (373 → 96 GB/s). A surprise worth noting:
the "grid-stride with a few blocks per CU" idiom was *slower* than one-thread-per-element here, because
`multiProcessorCount` counts WGPs (27), so the grid had too few waves in flight to cover DRAM latency
(Little's law: bytes in flight = latency x bandwidth). Vector loads (`float4` → `global_load_b128`)
recover most of it.

## 6. Lab 02 · reduction ladder
"""),
("code", r"""
if len(red):
    r0 = red[red.build == "default"] if "build" in red else red
    nb.ladder(r0, "variant", "gbps", "Lab 02 · sum of 64 Mi floats (atomic_naive uses 1/16 of the data)", "GB/s", fmt="{:,.0f}")
    plt.show(); display(r0[["variant", "ms", "gbps", "max_err", "ok"]])
"""),
("md", r"""
* **smem_tree**: classic shared-memory/LDS tree, 8 barrier-separated steps per block.
* **warp_shuffle**: each thread sums many elements in a register, then the wavefront combines values with
  register-to-register shuffles (`ds_swizzle` / DPP on AMD) - no LDS, no barrier.
* **hipCUB** (rocPRIM underneath) is the yardstick; the f4 version gets within a few percent.
* **atomic_naive is fast on AMD** - the ISA in section 8 shows why.

## 7. Lab 03 · the GEMM ladder (FP32, 4096³)
"""),
("code", r"""
mm = LABS[LABS.lab == "matmul"] if len(LABS) else pd.DataFrame()
if len(mm):
    mm = mm.assign(tflops=mm.gflops / 1000)
    nb.ladder(mm, "variant", "tflops", "Lab 03 · FP32 GEMM 4096x4096x4096 (spec 27.6 TFLOPS with dual-issue)", "TFLOP/s", fmt="{:,.2f}")
    plt.show(); display(mm[["variant", "ms", "tflops", "max_err", "ok"]].round(4))
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): what a tile, a K-slab and a register block are
import matplotlib.pyplot as plt, nbdiag_hw
nbdiag_hw.gemm_tiling(); plt.show()
"""),
("md", r"""
**About the names k1-k6.** "kernel 1 … kernel 6" are version numbers of one GEMM kernel in
`labs/03_matmul/matmul.cu`, chosen for this lab (not an AMD term, and not the K dimension). The "ladder" is a
classic teaching device: start from the simplest GEMM and add one optimization at a time, measuring after
each (Simon Boehm's CUDA matmul write-up numbers its kernels the same way).

**Workgroups vs CUs.** k3 cuts the 4096×4096 result into 32×32 tiles → 128 × 128 = 16 384 workgroups for
54 CUs. The GPU hands workgroups to CUs; several are resident per CU and the rest wait in a queue. The more
LDS a workgroup takes, the fewer fit on a CU at once. A Triton *program* is exactly one workgroup, and its
`num_stages` is how many K-slabs of A and B it keeps in LDS at the same time (notebook 02, section 10).
"""),
("md", r"""
| Rung | Idea | Why it is faster |
|---|---|---|
| k1 naive | one thread per output, `threadIdx.x` walks rows | every FMA needs 2 global loads |
| k2 coalesced | `threadIdx.x` walks columns | B loads/C stores coalesced. **On the V710 k2 was not faster (395 vs 455 GFLOP/s)**: in k1 each lane's cache line of A is reused over 32 iterations of the k-loop, and the counters (notebook 03) show k1 hitting L2 71% vs 47% for k2. The textbook 5-8x gap of NVIDIA did not appear: measure, don't assume |
| k3 LDS tiling | 32x32 tiles of A and B staged in LDS | each global load reused 32 times |
| k4 1-D register blocking | each thread computes 8 outputs | B value kept in a register, reused 8x |
| k5 2-D register blocking | 8x8 outputs per thread | 16 LDS loads feed 64 FMAs |
| k6 vectorized | `float4` global loads, A transposed in LDS | 128-bit loads (`global_load_b128`, `ds_load_b128`) |
| hipBLAS sgemm | vendor library (rocBLAS/Tensile) | **k6 beat it** on this GPU: FP32 GEMM on RDNA3 is not where the library is tuned hardest |

The FP16 tensor-core rung (`k7_wmma_fp16`) uses the CUDA WMMA API and is NVIDIA-only in this repo; on AMD
the same idea is `rocWMMA` or the `__builtin_amdgcn_wmma_*` (RDNA3) / `__builtin_amdgcn_mfma_*` (CDNA)
intrinsics, which is what rocBLAS, hipBLASLt, Triton and CK emit.

## 8. Reading AMDGCN assembly (LIVE)

`hipcc --save-temps` keeps the `.s` file. Instruction families to recognise:

| Prefix | Unit | Example |
|---|---|---|
| `s_` | scalar ALU (one value per wave) | `s_load_b64` kernel args, `s_cbranch_execz` skip if no lane active |
| `v_` | vector ALU (one value per lane) | `v_add_f32`, `v_fmac_f32`, RDNA3 dual-issue `v_dual_fmac_f32` |
| `global_` | memory via the vector path | `global_load_b128` (16 bytes per lane), `global_atomic_add_f32` |
| `ds_` | LDS | `ds_load_b128`, `ds_store_b32`, `ds_swizzle` |
| `s_waitcnt vmcnt/lgkmcnt` | wait for outstanding memory/LDS ops | where latency is exposed |
| `v_wmma_*` / `v_mfma_*` | matrix cores (RDNA3 / CDNA) | in rocBLAS/Triton GEMMs |
"""),
("code", r"""
if HAVE_HIP:
    print(sh(f"cd {work} && {HIPCC} -O3 -std=c++17 --offload-arch=gfx1101 -munsafe-fp-atomics -x hip --save-temps "
             f"-c {REPO}/labs/02_reduction/reduction.cu -o r.o 2>/dev/null; ls *gfx1101*.s"))
    asm = next(work.glob("reduction*gfx1101*.s")).read_text()
    body = re.search(r"^_Z19reduce_atomic_naive.*?s_endpgm", asm, re.S | re.M).group(0)
    print("\n".join(l for l in body.splitlines() if l.strip() and not l.strip().startswith((";", "."))))
"""),
("md", r"""
**The atomic optimizer.** Source: `atomicAdd(out, x[i])` by every thread. The compiler emitted a loop
(`s_ctz_i32_b32` finds the next active lane, `v_readlane_b32` copies its value to a scalar register,
`v_add_f32` accumulates), then only the lane with `v_mbcnt == 0` issues **one** `global_atomic_add_f32`.
32 atomics per wave became 1. This is why the "naive" reduction ran fast on AMD - a compiler
optimization you can only see in the ISA.
"""),
("code", r"""
if HAVE_HIP:
    print(sh(f"cd {work} && {HIPCC} -O3 -std=c++17 --offload-arch=gfx1101 -x hip --save-temps -c {REPO}/labs/03_matmul/matmul.cu -o m.o 2>/dev/null; true"))
    asm = next(work.glob("matmul*gfx1101*.s")).read_text()
    k6 = re.search(r"^_Z13k6_vectorized.*?s_endpgm", asm, re.S | re.M).group(0)
    ops = pd.Series([l.split()[0] for l in k6.splitlines() if l.strip() and not l.strip().startswith((";", ".", "_"))])
    print("k6 instruction mix (top 15):"); display(ops.value_counts().head(15).to_frame("count"))
    meta = re.search(r"\.amdhsa_kernel _Z13k6_vectorized.*?\.end_amdhsa_kernel", asm, re.S).group(0)
    print("\n".join(l.strip() for l in meta.splitlines() if re.search(r"next_free_vgpr|next_free_sgpr|group_segment_fixed_size|private_segment_fixed_size", l)))
"""),
("md", r"""
`.amdhsa_next_free_vgpr` is the kernel's VGPR budget and `group_segment_fixed_size` its static LDS - the
two numbers that decide **occupancy** (how many waves fit per SIMD). Many `v_dual_fmac_f32` lines mean
the compiler used RDNA3's dual-issue (two FMAs per instruction), which is where the "27.6 TFLOPS" FP32
peak comes from; `ds_load_b128` are the vectorized LDS reads of k6. rocprofv3 reports the same VGPR
count per kernel at run time (notebook 03).
"""),
]
