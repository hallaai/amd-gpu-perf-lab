NAME = "00_start_here"

CELLS = [
("md", r"""
# 00 · Start here: the words, the setup story, and every problem we hit

This is the entry point of a hands-on lab on **GPU software performance engineering for AI/ML**,
with the focus on **AMD: HIP/ROCm, rocBLAS/hipBLASLt, wave32 vs wave64, and rocprof/Omniperf**.
Everything here was **run on real GPUs on Azure**; every number in these notebooks is loaded from
`../results/<backend>_<gpu>/` (logs and JSON written by `scripts/run_all.sh`).

| Notebook | What you learn |
|---|---|
| **00_start_here** (this) | vocabulary, how the GPUs were obtained, the full list of problems → fixes → what changed |
| **01_hip_rocm_wavefronts** | AMD GPU architecture, ROCm stack, HIP vs CUDA, wave32 vs wave64 bugs (live), C++ labs, ISA |
| **02_blas_rocblas_hipblaslt** | GEMM, rocBLAS/Tensile kernel names, hipBLASLt algorithm search, TunableOp, Triton vs BLAS, fusion |
| **03_profiling_rocprof_omniperf** | torch.profiler (a starter script, reviewed), rocprofv3 traces + hardware counters, Omniperf, Nsight |
| **04_training_optimization** | real models (embedding classifier, DCNv2 ranker) + MiniGPT: bottleneck → fix → result |
| **05_qa_from_measurements** | common GPU performance questions, answered with these measurements |
| **06_bottleneck_map** | Omniperf explained; all cases as pictures: where each bottleneck was, roofline before → after |
"""),
("md", r"""
## 1. Vocabulary

**Kernel.** A function that runs on the GPU. You launch it once and the hardware runs it in thousands of
threads at the same time; each thread uses its index (`threadIdx`, `blockIdx`) to pick its piece of data.
Every PyTorch operation on a GPU tensor ends up as one or more kernels.

**GEMM** = *GEneral Matrix-Matrix multiplication*, `C = alpha * A @ B + beta * C`. It is the name the BLAS
standard gives to matrix multiply. A linear layer, attention's `Q @ K^T`, and convolutions (after
lowering) are all GEMMs, so GEMM speed is most of deep-learning speed. Sizes are written `M x N x K`:
`A` is `M x K`, `B` is `K x N`, `C` is `M x N`; it costs `2*M*N*K` floating-point operations (one multiply
and one add per term).

**`D = 4096`** (in `examples/torch_profiler.py` / `e01_profile_mlp.py`). The *width* of the toy MLP: each input row
is a vector of 4096 numbers, and each `nn.Linear(D, D)` holds a `4096 x 4096` weight matrix
(16.8 M parameters, 64 MB in fp32). With a batch of 64 rows, one layer is a GEMM with
`M=64, N=4096, K=4096`. In LLMs the same number is called the *hidden size* (`d_model`); 4096 is the
hidden size of Llama-2-7B, which is why it is a popular benchmark width.

**Linear + bias + GELU.** The first half of a transformer MLP block: `y = GELU(x @ W^T + b)`.
`x @ W^T` is a GEMM, `+ b` adds one bias value per output column, GELU is a smooth ReLU-like activation.
Eager PyTorch runs this as separate kernels (the GEMM writes `y` to memory, then a GELU kernel reads it
back). A *fused epilogue* applies bias and GELU to the GEMM result while it is still in registers.
Notebook 02 measures exactly this.

**Triton kernel.** A GPU kernel written in **Triton**, a Python-embedded language (from OpenAI, now built
into PyTorch). In CUDA/HIP you program *one thread*; in Triton you program *one block of data*
(`tl.load` a tile, compute on it, `tl.store` it) and the compiler decides how threads, vector loads,
shared memory/LDS and matrix instructions are used. It compiles to PTX on NVIDIA and AMDGCN on AMD,
so the same Triton source runs on both. `torch.compile` generates Triton kernels automatically.

The rest of the vocabulary (wavefront, CU, LDS, VGPR, occupancy, roofline, split-K, TunableOp, ...)
is introduced where it is used, and collected in the glossary at the end of this notebook.
"""),
("md", r"""
### What a kernel is, CUDA vs HIP, and how to pick a faster kernel

**A kernel in one example.** To add two arrays of a million numbers, a CPU loops over them. On a GPU you
write a function that adds *one* pair and launch it a million times in parallel: each thread takes its own
index and adds its own pair. Every neural-network op (GEMM, attention, activations) is built from kernels
like this, so "make the model faster" often means "find or write a faster kernel".

**CUDA vs HIP.** CUDA is NVIDIA's platform (NVIDIA GPUs only, the largest library ecosystem: cuBLAS, cuDNN,
Nsight). HIP is AMD's answer inside ROCm and is nearly a copy of CUDA: `cudaMalloc` → `hipMalloc`, the same
`<<<grid, block>>>` launch, and `hipify` translates most code automatically. The hardware differs: warps are
32 threads on NVIDIA, wavefronts are 64 on AMD Instinct and 32 on Radeon, and caches differ, so a kernel tuned
for one GPU must be re-tuned for another. PyTorch runs on both; on AMD the device is still called `"cuda"`.

**How to pick a faster kernel.** Profile first, take the heaviest op, then climb the ladder below from the
cheapest rung. Compare variants fairly (warm-up, synchronisation, many repeats:
`torch.utils.benchmark.Timer(stmt="model(x)", globals=...).timeit(100)`), and check that the result did not
change (`torch.allclose`). A speed-up that changes the answer does not count.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): the speed-up ladder, cheapest rung first
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.faster_kernel_ladder(); plt.show()
"""),
("code", r"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))          # notebooks/ (for nbplot)
sys.path.insert(0, str(Path.cwd().parent))   # repo root (for pyperf)
import pandas as pd
import nbplot as nb
pd.set_option("display.max_colwidth", 120)
print("result folders found:", nb.tags())
for tag in nb.tags():
    dev = nb.load_device("e01_profile_mlp", tag) or nb.load_device("e06_training_embedding", tag)
    print(tag, "->", dev)
"""),
("md", r"""
## 2. Getting the GPUs: was spinning up the instances successful?

**Short answer: the AMD GPU yes (after fixing the driver), the NVIDIA T4 no (quota refused by Azure).**

| # | Step | Problem | How it was diagnosed | Fix | What changed |
|---|---|---|---|---|---|
| 1 | GPU quota | New pay-as-you-go subscription: quota **0** for every modern GPU family | `az vm list-usage` | File quota requests (`az quota update`) | Azure account settings only |
| 2 | NVIDIA T4 quota | Refused in **8 regions** (Sweden Central, East US, West/North Europe, West US 2, South Central US, UK South, France Central) with `QuotaNotAvailableForResource` | `az quota request show` | Self-service is not offered for this family on this subscription: needs a manual support request (Portal → Quotas → *Request increase* with a justification), which takes hours to days | nothing yet; NVIDIA columns appear in the charts once a `cuda_*` result folder exists |
| 3 | Spot quota | `az quota update ... lowPriorityCores` hung and never registered a request | request list stayed empty | not needed for AMD; retry via Portal | — |
| 4 | AMD V710 quota | **Approved** in minutes (24 vCPU, East US) | `az vm list-usage` | — | — |
| 5 | V710 VM | Created (`Standard_NV24ads_V710_v5`, Ubuntu 24.04, kernel 7.0) | `az vm create` | Trusted Launch off (`--security-type Standard`) so kernel modules load; SSH only from your IP | `scripts/azure/gpu-vm.ps1` |
| 6 | AMD driver | `amdgpu` **blacklisted** by the Azure image (`/etc/modprobe.d/blacklist-radeon-instinct.conf`) | `grep -rn amdgpu /etc/modprobe.d` | comment the line, `update-initramfs -u` | OS config |
| 7 | AMD driver | Loaded but `Fatal error during GPU init`: firmware `gc_11_0_3_*.bin`, `sdma_6_0_3.bin` missing (Azure images ship without `linux-firmware`); `linux-modules-extra` for kernel 7.0 not published | `dmesg | grep amdgpu` | `apt install linux-firmware`, reboot → `25712M of VRAM memory ready`, `/dev/kfd` present | OS packages |
| 8 | ROCm | ROCm now ships as `amdrocm*` packages (ROCm 10.2) from `stable.repo.amd.com` | `apt-cache search amdrocm` | `apt install amdrocm-core-sdk10.2-gfx1101 amdrocm-developer-tools10.2` | OS packages (hipcc, rocBLAS, hipBLASLt, rocprofv3, rocprof-compute) |
| 9 | PyTorch | `python3-venv` missing (an earlier apt line had aborted) | venv creation error | install it; `pip install torch --index-url .../whl/rocm7.2` → torch 2.14.1+rocm7.2, Triton 3.8, `gfx1101` in the arch list | Python env |
| 10 | Tooling | Windows `tar.exe` crashed on a non-ASCII file name; `nohup` kept SSH open; `grep -m1` + `set -o pipefail` killed `build.sh` silently | exit codes | Git's GNU tar (uncompressed), `setsid ... </dev/null`, capture-then-parse | `gpu-vm.ps1`, `labs/build.sh` |

So: **all results in these notebooks come from the AMD Radeon PRO V710**. The code is written for both
vendors (one source for nvcc and hipcc; PyTorch/Triton unchanged), and the NVIDIA run is one command
away once quota exists: `./scripts/azure/gpu-vm.ps1 create t4`, `sync t4`, then
`bash scripts/setup_nvidia.sh` (twice) and `bash scripts/run_all.sh`.
"""),
("md", r"""
## 3. Every performance problem we found, how it was fixed, and *what exactly changed*

"What changed" is the useful part: was it the **kernel code**, the **library choice**, a
**framework flag**, the **Python/data code**, or the **measurement**? The table is computed from the
result files, so the numbers are the measured ones.
"""),
("code", r"""
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]

def row(results, key, value, match):
    rows = results if isinstance(results, list) else []
    for r in rows:
        if match in str(r.get(key, "")):
            return r.get(value)
    return None

e02 = nb.load("e02_faster_kernel_ladder", TAG) or []
e03 = nb.load("e03_fusion", TAG) or []
e04 = nb.load("e04_blas", TAG) or {}
e05 = nb.load("e05_kernels", TAG) or {}
emb = (nb.load("e06_training_embedding", TAG) or {}).get("embedding", [])
dcn = (nb.load("e06_training_dcnv2", TAG) or {}).get("dcnv2", []) + \
      (nb.load("e06_training_dcnv2_v10", TAG) or {}).get("dcnv2", [])
gpt = (nb.load("e06_training_minigpt", TAG) or {}).get("minigpt", [])
gpt_ao = (nb.load("e06_training_minigpt_aotriton", TAG) or {}).get("minigpt", [])
lab = nb.labs(TAG)
if len(lab) and "build" in lab:
    lab = lab[lab.build == "default"]          # the wave64 builds are compared in notebook 01

def ms(rows, match, col="step_ms"):
    v = row(rows, "variant", col, match)
    return f"{v:.2f} ms" if isinstance(v, (int, float)) else "n/a"

def lab_val(variant, col):
    sel = lab[lab.variant == variant] if len(lab) else lab
    return float(sel[col].iloc[0]) if len(sel) else float("nan")

cases = [
 ("Memory access", "Neighbouring threads read addresses 32 KB apart (uncoalesced)",
  f"copy {lab_val('copy_naive','gbps'):.0f} GB/s vs uncoalesced {lab_val('copy_uncoalesced','gbps'):.0f} GB/s",
  "Map consecutive threads to consecutive addresses", "kernel code (index math)", "lab01"),
 ("GEMM kernel", "Naive matmul reloads A and B from DRAM for every output",
  f"k1 {lab_val('k1_naive','gflops'):.0f} -> k6 {lab_val('k6_vectorized','gflops'):.0f} GFLOP/s (hipBLAS {lab_val('blas_sgemm','gflops'):.0f})",
  "Tile into LDS, register blocking 8x8, float4 loads", "kernel code", "lab03"),
 ("Wavefront width", "Code hard-coding 32 or 64 lanes", "wrong sums / half counts (lab06)",
  "Use warpSize and a 64-bit lane mask on HIP", "kernel code", "lab06"),
 ("RMSNorm", "6 eager kernels, 4 extra trips through DRAM",
  f"eager {row(e02,'variant','ms_events','eager torch') or float('nan'):.3f} ms",
  "One fused Triton kernel (also a C++ HIP extension)", "new kernel (Triton / C++)",
  f"Triton {row(e02,'variant','ms_events','rmsnorm Triton') or float('nan'):.3f} ms"),
 ("Pointwise chain", "relu(x*s+b) = 3 kernels",
  f"{row(e03,'variant','ms','eager') or float('nan'):.2f} ms",
  "Fused Triton kernel / torch.compile", "new kernel or framework flag",
  f"{row(e03,'variant','ms','torch.compile') or float('nan'):.2f} ms"),
 ("Skinny / long-K GEMM", "BLAS heuristic picks a poor algorithm for odd shapes",
  "hipBLASLt candidates timed (lab05)", "Search algorithms (cuBLASLt/hipBLASLt API) or TunableOp",
  "library algorithm choice", "see notebook 02"),
 ("Linear+bias+GELU", "GEMM writes C, GELU re-reads it",
  f"{row(e04.get('D_fused_epilogue', []),'variant','ms','eager') or float('nan'):.2f} ms",
  "Fused epilogue (Triton) / torch.compile max-autotune", "kernel choice by autotuner",
  f"{row(e04.get('E_max_autotune', []),'variant','ms','max-autotune') or float('nan'):.2f} ms"),
 ("Embedding classifier", "DataLoader + per-step .item(): GPU waits for the CPU",
  f"v0 {ms(emb,'v0')}", "Data on GPU, EmbeddingBag/Triton bag, fused Adam, torch.compile",
  "Python data code + library + kernel", f"v5 {ms(emb,'v5')}"),
 ("DCNv2 ranker", "fp32 weight-gradient GEMMs (35x8192x35) run on 1 workgroup (no split-K)",
  f"v4 {ms(dcn,'v4')}", "AMP fp16 / hipBLASLt / TunableOp / max-autotune", "library choice, precision flag, generated kernels",
  f"v3 {ms(dcn,'v3')}, v9 {ms(dcn,'v9')}, v10 {ms(dcn,'v10')}"),
 ("MiniGPT", "fp32 GEMMs without matrix cores; SDPA silently falls back to unfused math attention on RDNA3",
  f"v0 {ms(gpt,'v0')}", "AMP fp16, fused AdamW, AOTriton flash attention (env flag)", "precision flag + library kernel",
  f"v3+AOTriton {ms(gpt_ao,'v3')}"),
 ("Benchmarking", "64 MB cache flush < last-level cache; write-flush leaves dirty lines",
  "GEMV 'beat' DRAM peak", "512 MB read-only flush", "measurement code", "honest DRAM numbers"),
]
df = pd.DataFrame(cases, columns=["area", "problem", "evidence (before)", "fix", "what changed", "after"])
df
"""),
("md", r"""
### Bugs found only because the code ran on real AMD hardware

| Bug | Symptom | Root cause | Fix |
|---|---|---|---|
| Out-of-range token ids in the synthetic data | `HSA_STATUS_ERROR_EXCEPTION ... hardware exception`, then every later test failed | ids up to 10 000 with a 5 000-row table: the embedding read past the table. On AMD this is a GPU memory fault that **poisons the whole process** | keep ids `< vocab`; regression test added |
| `.view()` on a sliced target tensor | `view size is not compatible` in MiniGPT | `chunk[:, 1:]` is not contiguous | `.reshape()` |
| FMA vs separate multiply-add | 1-ulp differences, test failed only for n=1,000,003 | Triton fuses `x*s+b` into one FMA (one rounding) | tolerance with an explanation |
| `torch.compile(mode="max-autotune")` | segfault on ROCm after tuning a 35x8192x35 GEMM | framework bug | run that variant in its own process; save results per workload |
| MiniGPT fp32 training | segfault in `libhsa-runtime64.so` from the autograd thread after ~25 steps | the CPU queued tens of thousands of kernels ahead of a slow GPU (bisected: synced or ≤20 steps OK, 30+ unsynced steps crash) — a ROCm runtime issue | bounded run-ahead: `synchronize()` every 8 steps (`SYNC_EVERY` in `e06_training.py`), no measurable cost |
| MiniGPT initialization | loss ~250 at step 0 instead of ln(65) ≈ 4.2 | PyTorch's default N(0,1) embedding, tied to the output layer, gives logits with std ~20 | GPT-2 init (std 0.02); a test checks loss ≈ ln(vocab) |
| hipCUB `DeviceReduce` in the wave64 build | wrong sum (error 7.9e3), only with `-mwavefrontsize64` on RDNA | header-only rocPRIM is tuned/validated for the arch's default wave size | treat wave64-on-RDNA as unsupported for vendor templates; our own kernels are correct in both |
| SSH to the VM | connection reset, then timeouts | the home IP changed and the NSG rule allowed only the old `/32` | `az network nsg rule update ... --source-address-prefixes <new ip>/32` |
| `rocprofv3` on a script using `torch.profiler` | crash at process exit | both hook rocprofiler-sdk | profile a plain target script |
| TunableOp `write_file()` | AttributeError on PyTorch 2.14 | API changed | use `get_results()` |
| `rocprof-compute` (Omniperf) | "gfx1101 is currently NOT supported" | Omniperf targets Instinct (MI) GPUs | manual counter analysis with `rocprofv3 --pmc` (notebook 03) |
"""),
("md", r"""
## 4. Cost

The V710 runs at about **$2.00/hour** on demand (East US), the T4 would be $0.53/hour. VMs have a nightly
auto-shutdown at 22:00 UTC; `./scripts/azure/gpu-vm.ps1 stop v710` stops compute billing, and
`./scripts/azure/gpu-vm.ps1 delete all` deletes everything.

## 5. Glossary (in the order you will meet the terms)

| Term | Meaning |
|---|---|
| SM / CU / WGP | NVIDIA *Streaming Multiprocessor* = AMD *Compute Unit*: the core that runs thread blocks. RDNA pairs 2 CUs into a *Work-Group Processor*; HIP reports WGPs as "multiprocessors" on RDNA (27 on the V710, which has 54 CUs) |
| warp / wavefront | the group of threads that executes one instruction together: 32 on NVIDIA and RDNA (wave32), 64 on AMD CDNA (MI300X) |
| shared memory / LDS | fast on-chip scratchpad shared by a block (NVIDIA name / AMD *Local Data Share*); 64 KB per workgroup on the V710 |
| VGPR / SGPR | AMD vector registers (one value per lane) / scalar registers (one value per wavefront) |
| occupancy | how many wavefronts can be resident per SIMD/SM, limited by registers, LDS and block size; more resident waves hide memory latency |
| coalescing | merging a warp's memory accesses into few wide transactions when neighbouring threads touch neighbouring addresses |
| arithmetic intensity | FLOPs per byte moved from DRAM; low = memory-bound, high = compute-bound (roofline model) |
| fusion / epilogue | doing several ops in one kernel; the epilogue is the part of a GEMM kernel that writes C (where bias/activation can be fused) |
| split-K | splitting a long K dimension across workgroups and summing the partial results, so small-output GEMMs still use the whole GPU |
| BLAS, rocBLAS, hipBLASLt, Tensile | the matrix-math library standard; AMD's classic library (kernels generated by **Tensile**); AMD's flexible "Lt" library (like cuBLASLt) |
| TunableOp | PyTorch feature that benchmarks all BLAS solutions for each GEMM shape and keeps the fastest |
| torch.compile / Inductor / max-autotune | PyTorch's compiler; its backend that writes Triton kernels; the mode that benchmarks candidate kernels (incl. BLAS) per shape |
| AMP | automatic mixed precision: run matmuls in fp16/bf16 on matrix cores, keep sensitive ops in fp32 |
| GPU busy % | kernel time / step time: below 100% means the GPU waits for the CPU |
| MFU | model FLOPs utilization: achieved training FLOP/s divided by the GPU's peak |
| flag | a switch that changes behaviour without code changes: an environment variable read once at start (`PYTORCH_TUNABLEOP_ENABLED=1`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`), a function argument (`fused=True`, `mode="max-autotune"`) or a compiler flag (`--offload-arch=gfx1101`, `-mwavefrontsize64`, `--save-temps`) |
| algorithm selection | a GEMM has one correct answer but dozens of precompiled kernels (tile, split-K, waves, stages, matrix instruction); the library's heuristic can be wrong on odd shapes (256×256×65536: 2.9× slower than the best), so the best is found by timing: hipBLASLt by hand, TunableOp, or max-autotune |
| K | the shared dimension of `A (M×K) @ B (K×N)`: each output is a sum of K products. 256×256×65536 = small output, huge K |
| thread → wave → workgroup → grid | a wave (32 lanes on the V710, 64 on MI300X) runs one instruction together; a workgroup (≤1024 threads, usually 256 = 8 waves on the V710) runs on one CU and shares LDS and barriers; the grid of workgroups is spread over the 54 CUs |
| tile size | the piece of C one workgroup computes (128×128, 64×64, ...): bigger reuses each load more, but fewer tiles than CUs leaves the GPU idle |
| `num_warps` / `num_stages` | waves per Triton program (too few → register spills, too many → coordination; 4-8 best here) / K-slabs loaded ahead (2 = double buffering; each costs LDS, 64 KB per workgroup) |
| matrix instruction | one hardware op multiplying two small blocks (e.g. 16×16): WMMA on RDNA3, MFMA on CDNA, Tensor Cores on NVIDIA; the `MI16x16x16` field of a Tensile kernel name. RDNA3 has none for FP32 → 7.5 vs 42 TFLOP/s |
| k1-k6 | version numbers of the lab 03 GEMM kernel (naive → coalesced → LDS tiles → register blocking 1-D, 8×8 → float4 + transposed tile); a naming of this repo, not an AMD term |
| synchronisation | the CPU waits for all queued GPU work (`torch.cuda.synchronize()`, or implicitly in `.item()` / `.cpu()`); needed for results and timing, costly every step |
| Adam / fused Adam | optimizer keeping two moments per parameter; memory-bound (4 model-sized arrays per step); `fused=True` does the update in one kernel |
"""),
]
