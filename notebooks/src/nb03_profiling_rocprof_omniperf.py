NAME = "03_profiling_rocprof_omniperf"

CELLS = [
("md", r"""
# 03 · Profiling on AMD: torch.profiler → rocprofv3 → hardware counters → Omniperf

The profiling workflow is a funnel. Each step answers a narrower question with a heavier tool:

| Question | AMD tool | NVIDIA equivalent |
|---|---|---|
| Which **ops** take the time, and is the GPU waiting for the CPU? | `torch.profiler` (both vendors), Perfetto trace | same |
| Which **kernels** ran, how long, with what gaps, and which API calls? | `rocprofv3 --kernel-trace --hip-trace --stats` | Nsight Systems (`nsys profile --stats=true`) |
| *Why* is one kernel slow: memory, compute, cache, LDS, occupancy? | `rocprofv3 --pmc <counters>`, **rocprof-compute (Omniperf)** | Nsight Compute (`ncu --section SpeedOfLight ...`) |
| Whole application (CPU threads, MPI, I/O, GPU) | **rocprof-sys (Omnitrace)** | Nsight Systems |
| Instruction level | ISA dump (`--save-temps`), rocprofv3 thread trace (ATT), `rocgdb` | SASS (`cuobjdump -sass`), ncu source view |

Old names you may hear: `rocprof` / `rocprofv2` (replaced by `rocprofv3`, built on rocprofiler-sdk),
**Omniperf → rocprof-compute**, **Omnitrace → rocprof-systems** (renamed in ROCm 6.2+).
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): the funnel above as a picture
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.profiling_funnel(); plt.show()
"""),
("code", r"""
import sys, re, glob, json, shutil, subprocess
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import nbplot as nb
pd.set_option("display.max_colwidth", 70); pd.set_option("display.width", 200)
REPO = Path.cwd().parent
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]
RES = nb.RESULTS / TAG
ROCPROF = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
HAVE_ROCPROF = Path(ROCPROF).exists()

def short(name: str, n: int = 48) -> str:
    # demangle-lite: drop namespaces, arguments and template noise so kernel names fit in a table
    name = str(name).replace("(anonymous namespace)::", "").replace("at::native::", "")
    name = re.sub(r"\(.*", "", name); name = re.sub(r"^void ", "", name)
    name = re.sub(r"^_Z\d+", "", name)
    return name if len(name) <= n else name[: n - 1] + "…"
print("results:", TAG, "| rocprofv3 available here:", HAVE_ROCPROF)
"""),
("md", r"""
## 1. The starter script `examples/torch_profiler.py`, as written, on the V710

The script is correct in its three steps (warm-up; timing with GPU events + peak memory; a profiler table
and a Perfetto trace). Its output on the V710:
"""),
("code", r"""
log = (RES / "logs" / "torch_profiler_original.log")
if log.exists():
    lines = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if not l.startswith("USDT")]
    print("\n".join(l[:150] for l in lines[:16]))
"""),
("md", r"""
**Review notes** (each one is implemented in `experiments/e01_profile_mlp.py`):

| # | Issue in the original | Effect | Change |
|---|---|---|---|
| R1 | forward timed with autograd on | every call records a graph and keeps activations: "peak memory" is not the inference footprint | `torch.inference_mode()` |
| R2 | "1.405 ms" with no ceiling | you cannot tell good from bad | convert to TFLOP/s and **% of peak** |
| R3 | profiles **one** call | the table shows `forward` at 102% of CUDA time: start-up cost of the profiler is mixed in | `schedule(wait=1, warmup=2, active=3)` + `prof.step()` |
| R4 | `sort_by="cuda_time_total"` | renamed `device_time_total` in recent PyTorch | choose at run time (`pyperf.bench.sort_key`) |
| R5 | fp32 only, forward only | RDNA3/CDNA matrix cores want fp16/bf16; training is 3x the forward FLOPs | add autocast fp16 and a full training step |
| R6 | batch 64 only | a single point hides the roofline | batch sweep 1 … 4096 |
| R7 | — | the same file runs on ROCm: `torch.cuda` and `ProfilerActivity.CUDA` mean "the GPU" | nothing to change |

### What `D = 4096` means here
Each input row is a vector of 4096 numbers; each `nn.Linear(4096, 4096)` is a 4096x4096 weight matrix
(16.8 M parameters, 64 MB in fp32). Batch 64 → each layer is a GEMM with M=64, N=4096, K=4096.
"""),
("code", r"""
e01 = nb.load("e01_profile_mlp", TAG) or {}
cases, sweep = pd.DataFrame(e01.get("cases", [])), pd.DataFrame(e01.get("batch_sweep", []))
if len(cases):
    nb.ladder(cases, "case", "pct_peak", "MLP (D=4096, batch 64): % of the V710's peak for that precision", "% of peak", fmt="{:.1f}%")
    plt.show(); display(cases.round(3))
if len(sweep):
    nb.style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(sweep.batch, sweep.tflops, marker="o", color=nb.BLUE, lw=2); a1.set_xscale("log", base=2)
    a1.set_title("fp16 forward: TFLOP/s vs batch", loc="left"); a1.set_xlabel("batch (log2)"); a1.set_ylabel("TFLOP/s")
    a2.plot(sweep.batch, sweep.gbps, marker="o", color=nb.BLUE, lw=2); a2.set_xscale("log", base=2)
    a2.axhline(448, color=nb.TEXT_2, lw=1, ls="--"); a2.text(1, 455, "448 GB/s spec", fontsize=8, color=nb.TEXT_2)
    a2.set_title("same runs: DRAM GB/s vs batch", loc="left"); a2.set_xlabel("batch (log2)"); a2.set_ylabel("GB/s")
    plt.tight_layout(); plt.show(); display(sweep.round(3))
"""),
("md", r"""
**This is the roofline in two charts.** Batch 1-64: the time is flat (~0.73 ms) because the GPU is reading
the 64 MB of weights (memory-bound, the batch is free). Batch ≥ 512: GB/s falls and TFLOP/s saturates near
22.6 (compute-bound). So the answer to "the MLP is at 10% of peak at batch 64" is **not a faster kernel**.
It is a bigger batch, or fewer weight bytes (fp8/int4 weights), which is what LLM inference servers do.

### The improved profile (training step, scheduled)
"""),
("code", r"""
t = RES / "e01_profiler_table.txt"
print(t.read_text(encoding="utf-8", errors="replace")[:3500] if t.exists() else "no table")
"""),
("md", r"""
Reading the table:

* `Cijk_...` rows are rocBLAS/Tensile GEMM kernels (decoded in notebook 02). The three variants
  (`Alik_Bljk`, `Ailk_Bljk`, `Ailk_Bjlk`) are the forward GEMM and the two backward GEMMs (dX, dW).
* `multi_tensor_apply_kernel` (~28% of GPU time) is **the SGD update**. It reads and writes 128 MB of fp32
  weights + gradients. That is memory-bound, and fused optimizers (`fused=True`) exist to cut this cost.
* CPU rows (`aten::addmm`, ...) show *CPU* time to launch. "Self CUDA" is time on the GPU.

**Perfetto.** Drag `results/hip_v710/trace_mlp_train.json` (or the original `trace_torch_profiler_original.json`)
onto https://ui.perfetto.dev. You see CPU threads with each `aten::` op, the GPU stream with kernels, and
flow arrows from launch to kernel. Gaps on the GPU row = the GPU waited for the CPU.

## 2. rocprofv3: kernel trace and statistics (the Nsight Systems role)

Run on the VM by `scripts/run_all.sh`:
```bash
rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --stats \
          --output-format csv pftrace -d results/hip_v710/rocprofv3_mlp -- python -m experiments.p01_profile_target
```
`p01_profile_target.py` is the same MLP without `torch.profiler` inside (see the lesson in section 6).
"""),
("code", r"""
def rp(dirname: str, kind: str) -> pd.DataFrame:
    fs = glob.glob(str(RES / dirname / "**" / f"*_{kind}.csv"), recursive=True)
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()

ks = rp("rocprofv3_mlp", "kernel_stats")
if len(ks):
    ks["kernel"] = ks.Name.map(short)
    top = ks.sort_values("Percentage", ascending=False).head(8)
    nb.ladder(top, "kernel", "Percentage", "rocprofv3 --stats: share of GPU kernel time (MLP fwd + train)", "% of kernel time", fmt="{:.1f}%")
    plt.show(); display(top[["kernel", "Calls", "AverageNs", "Percentage"]].round(1))
api = rp("rocprofv3_mlp", "hip_api_stats")
if len(api):
    display(api[["Name", "Calls", "TotalDurationNs", "AverageNs", "MaxNs", "Percentage"]].head(6))
"""),
("md", r"""
The HIP API statistics answer "what does the CPU side cost?":

* `__hipRegisterFunction` ran ~137 000 times at start-up: PyTorch registers every kernel it ships. That is
  start-up cost, not per-step cost.
* `hipLaunchKernel`'s **max** is ~0.2 s: the first launch of a kernel loads its code object lazily.
  This is why benchmarks warm up.
* `hipMemcpyWithStream` = `.to("cuda")` / `.item()`-style copies. Each one also synchronizes the stream.

### Gaps between kernels, from the trace

The kernel trace has GPU start/end timestamps for every dispatch. **Idle time between consecutive kernels**
is the clearest sign of CPU-bound execution:
"""),
("code", r"""
kt = rp("rocprofv3_mlp", "kernel_trace")
if len(kt):
    kt = kt.sort_values("Start_Timestamp").reset_index(drop=True)
    kt["dur_us"] = (kt.End_Timestamp - kt.Start_Timestamp) / 1e3
    kt["gap_us"] = (kt.Start_Timestamp - kt.End_Timestamp.shift()).clip(lower=0) / 1e3
    tail = kt.tail(120)        # steady state: the last training steps
    busy = tail.dur_us.sum() / (tail.dur_us.sum() + tail.gap_us.sum()) * 100
    print(f"dispatches: {len(kt)} | steady state: GPU busy {busy:.1f}% , median gap {tail.gap_us.median():.1f} us, "
          f"median kernel {tail.dur_us.median():.1f} us")
    nb.style(); fig, ax = plt.subplots(figsize=(10, 1.9))
    t0 = tail.Start_Timestamp.iloc[0]
    ax.broken_barh([((s - t0) / 1e6, d / 1e3) for s, d in zip(tail.Start_Timestamp, tail.dur_us)], (0, 1), color=nb.BLUE)
    ax.set_yticks([]); ax.set_xlabel("ms"); ax.set_title("GPU timeline of the last 120 kernels (white = idle)", loc="left")
    plt.tight_layout(); plt.show()
    display(kt[["Kernel_Name", "dur_us", "gap_us", "VGPR_Count", "SGPR_Count", "LDS_Block_Size", "Workgroup_Size_X", "Grid_Size_X"]]
            .assign(Kernel_Name=lambda d: d.Kernel_Name.map(short)).tail(8).round(1))
"""),
("md", r"""
The trace also records each kernel's **VGPR / SGPR / LDS** usage and its grid. Those numbers set
occupancy (next section). Open the `.pftrace` file in `rocprofv3_mlp/` in Perfetto for the interactive timeline.

## 3. Hardware counters: *why* a kernel is slow (the Nsight Compute / Omniperf role)

```bash
rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS -d out -- ./matmul 1024
rocprofv3 --pmc GL2C_HIT GL2C_MISS -d out -- ./bandwidth
```
One `--pmc` group per pass: the counter hardware can sample only a few counters at once. That is why
Omniperf replays the application many times. `rocprofv3 -L` lists the counters of your GPU.

| Counter | Meaning | Derived metric |
|---|---|---|
| `SQ_WAVES` | wavefronts launched | instructions per wave = `SQ_INSTS_*` / `SQ_WAVES` |
| `SQ_INSTS_VALU` / `SALU` / `LDS` | vector / scalar / LDS instructions issued (per wave) | instruction mix |
| `SQ_WAIT_INST_ANY`, `SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES` | cycles waves spent waiting / SQ busy / wave lifetime | latency-bound? |
| `GL2C_HIT` / `GL2C_MISS` | L2 cache hits / misses (requests) | L2 hit rate, requests per useful byte |
| `SQC_LDS_BANK_CONFLICT` / `SQC_LDS_IDX_ACTIVE` | cycles lost to LDS bank conflicts / LDS active cycles | bank-conflict rate |
| `GRBM_GUI_ACTIVE` | GPU busy cycles | reads 0 on this VM: the MxGPU (SR-IOV) slice does not expose it |
"""),
("code", r"""
def counters(prefix: str) -> pd.DataFrame:
    fs = glob.glob(str(RES / f"{prefix}_*" / "**" / "*counter_collection.csv"), recursive=True)
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs])
    df["kernel"] = df.Kernel_Name.map(lambda s: short(s, 40))
    per_dispatch = df.groupby(["kernel", "Dispatch_Id", "Counter_Name"]).Counter_Value.sum().reset_index()
    piv = per_dispatch.groupby(["kernel", "Counter_Name"]).Counter_Value.median().unstack()   # median over repeats
    meta = df.groupby("kernel")[["VGPR_Count", "SGPR_Count", "LDS_Block_Size", "Workgroup_Size"]].first()
    return piv.join(meta)

bw = counters("rocprofv3_pmc_bandwidth")
if len(bw):
    bw = bw.loc[[k for k in ["copy_naive", "copy_grid_stride", "copy_float4", "copy_uncoalesced", "vadd_float4"] if k in bw.index]]
    bw["l2_requests_M"] = (bw.GL2C_HIT + bw.GL2C_MISS) / 1e6
    bw["l2_hit_pct"] = 100 * bw.GL2C_HIT / (bw.GL2C_HIT + bw.GL2C_MISS)
    bw["valu_per_wave"] = bw.SQ_INSTS_VALU / bw.SQ_WAVES
    nb.ladder(bw.reset_index(), "kernel", "l2_requests_M", "Lab 01: L2 requests per kernel (same 512 MB moved)", "million L2 requests", best="min", fmt="{:,.0f} M")
    plt.show(); display(bw[["l2_requests_M", "l2_hit_pct", "SQ_WAVES", "valu_per_wave", "VGPR_Count"]].round(1))
"""),
("md", r"""
**Uncoalesced access in counter form.** `copy_uncoalesced` moves the same bytes but makes **~11x more L2
requests**: each lane's 4-byte read lands in a different cache line, so every request carries a few useful
bytes. That is the root cause behind its 96 GB/s (vs 373 for `copy_naive`). Two more things the counters show:

* `copy_naive` launches **~1200x more wavefronts** (one thread per element) than the grid-stride versions.
  It is still the fastest copy here, because many resident waves are what hides DRAM latency.
* `copy_float4` issues ~4x fewer VALU instructions per byte (`global_load_b128`).

### The GEMM ladder in counters
"""),
("code", r"""
mm = counters("rocprofv3_pmc_matmul")
if len(mm):
    order = [k for k in mm.index if k.startswith(("k1", "k2", "void k3", "void k4", "void k5", "void k6"))] + \
            [k for k in mm.index if k.startswith("Cijk")]
    mm = mm.loc[order]
    mm["valu_insts_M"] = mm.SQ_INSTS_VALU / 1e6
    mm["lds_insts_M"] = mm.SQ_INSTS_LDS / 1e6
    mm["l2_hit_pct"] = 100 * mm.GL2C_HIT / (mm.GL2C_HIT + mm.GL2C_MISS)
    mm["lds_conflict_pct"] = 100 * mm.SQC_LDS_BANK_CONFLICT / mm.SQC_LDS_IDX_ACTIVE.replace(0, np.nan)
    mm["wait_per_busy"] = mm.SQ_WAIT_INST_ANY / mm.SQ_BUSY_CYCLES
    mm.index = [i.replace("void ", "") for i in mm.index]
    nb.ladder(mm.reset_index(names="kernel"), "kernel", "valu_insts_M", "matmul 1024: vector instructions issued per kernel", "million VALU instructions", best="min", fmt="{:,.0f} M")
    plt.show()
    display(mm[["valu_insts_M", "lds_insts_M", "l2_hit_pct", "lds_conflict_pct", "wait_per_busy", "VGPR_Count", "LDS_Block_Size", "Workgroup_Size"]].round(2))
"""),
("md", r"""
How the optimizations show up in the counters:

* **k1 → k3 (LDS tiling):** VALU instructions drop ~6x because global loads are replaced by LDS reads.
  `SQ_INSTS_LDS` appears.
* **k3 → k5 (register blocking):** each LDS value feeds 8 (k4) or 64 (k5) FMAs, so LDS instructions drop
  ~10x. VALU stays flat (the FMAs themselves remain), and **VGPRs rise from 24 to 144**. That is the
  trade-off: fewer, fatter threads, lower occupancy.
* **k5 → k6 (float4 + transposed A tile):** fewer instructions, **bank-conflict cycles roughly halve**, and
  VGPRs fall back to 96. The wait-cycle ratio drops sharply: loads are issued in bigger chunks.
* k1 has a *higher* L2 hit rate than k2. On AMD the "uncoalesced" naive GEMM is rescued by cache-line reuse
  across the K loop, which is why k2 was not faster in notebook 01. Counters explain surprises like that.

**Occupancy from VGPRs, worked by hand.**
* V710 (Navi32, wave32): the 192 KB register file per SIMD holds 1536 VGPRs per lane. So
  `waves per SIMD = min(16, floor(1536 / VGPRs rounded up to 16))`: 24 VGPRs → 16 waves, 96 → 16, 144 → 10.
  A wave64 kernel uses twice the register file per VGPR.
* MI300X (CDNA3, wave64): 512 registers per lane, shared by VGPRs and AGPRs (the MFMA accumulators), and at most
  8 waves per SIMD. So 128 registers → 4 waves.

Omniperf prints these limits directly.

## 4. LIVE: why `smem_tree` got 1.7x faster in the wave64 build

Notebook 01 showed `smem_tree` at ~224 GB/s with wave32 and ~384 GB/s with wave64, same source.
Counters answer the "why". The cell below profiles both builds (needs the V710).
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): the occupancy formula as a curve, with k3/k5/k6 on it
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.occupancy_vs_vgpr(); plt.show()
"""),
("code", r"""
def pmc_run(binary: str, counters_: str, out: str) -> pd.DataFrame:
    subprocess.run(f"{ROCPROF} --pmc {counters_} --output-format csv -d {out} -- {binary}", shell=True,
                   capture_output=True, text=True, timeout=600)
    fs = glob.glob(f"{out}/**/*counter_collection.csv", recursive=True)
    if not fs:
        return pd.DataFrame()
    df = pd.read_csv(fs[0])
    df = df[df.Kernel_Name.str.contains("reduce_", regex=False)]          # our kernels, not hipCUB's
    df["kernel"] = df.Kernel_Name.map(lambda s: short(s, 30))
    per = df.groupby(["kernel", "Dispatch_Id", "Counter_Name"]).Counter_Value.sum().reset_index()
    return per.groupby(["kernel", "Counter_Name"]).Counter_Value.median().unstack()

BIN = REPO / "labs" / "bin" / "hip"
live = []
if HAVE_ROCPROF and (BIN / "reduction_w64").exists():
    for build, exe in (("wave32 (default)", BIN / "reduction"), ("wave64", BIN / "reduction_w64")):
        t = pmc_run(str(exe), "SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS", f"/tmp/nb_pmc_{exe.name}")
        if len(t):
            live.append(t.assign(build=build).reset_index())
if live:
    L = pd.concat(live)
    L["insts_per_wave"] = (L.SQ_INSTS_VALU + L.SQ_INSTS_SALU + L.SQ_INSTS_LDS) / L.SQ_WAVES
    display(L[["kernel", "build", "SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_SALU", "SQ_INSTS_LDS", "insts_per_wave"]].round(1))
else:
    print("not on the V710 (or binaries missing): run this notebook on the VM to profile live")
"""),
("md", r"""
`smem_tree` gives each thread one element and then runs 8 barrier-separated LDS steps per block. Its cost is
**instructions and barriers per element**, not DRAM. A 256-thread block is 8 wavefronts in wave32 and 4 in
wave64. With wave64, every wave-level instruction (address math, LDS op, branch, `s_barrier`) covers twice
the elements. Measured: `SQ_WAVES` halves (2.02 M → 1.01 M per call) and instructions per wave stay about
the same (44 → 48), so the total instruction count falls 46% (88 M → 48 M). The kernel ran 1.7x faster.
`warp_shuffle` also halves its instruction count, but it first sums many elements per thread in registers,
so it is DRAM-bound and its speed does not change. **The lesson for MI300X (wave64 only): kernels written and tuned on wave32 GPUs change
behaviour, in both correctness (notebook 01) and speed.**

## 5. Omniperf (rocprof-compute) and rocprof-sys (Omnitrace)

**rocprof-compute** automates sections 3-4: it replays the application once per counter group, then
turns hundreds of counters into a report: speed-of-light (% of peak for VALU, MFMA, LDS, L2, HBM),
a memory chart (L1 → L2 → Infinity Fabric → HBM traffic), wavefront occupancy and stall reasons,
and an empirical roofline.

```bash
rocprof-compute profile -n mlp -- python -m experiments.p01_profile_target   # collect (many passes)
rocprof-compute analyze -p workloads/mlp/MI300X --list-stats                 # kernels found
rocprof-compute analyze -p workloads/mlp/MI300X -k 0 -b 2 7 16               # SoL, compute, LDS panels for kernel 0
rocprof-compute analyze -p workloads/mlp/MI300X --gui                        # web dashboard
```
What happened when we ran it on the V710:
"""),
("code", r"""
log = RES / "logs" / "rocprof_compute_attempt.log"
if log.exists():
    print(re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8", errors="replace"))[:900])
"""),
("md", r"""
rocprof-compute supports Instinct GPUs (gfx908/90a/94x/950) and a few RDNA3.5 APUs, **not gfx1101**. On the
V710 the counters were collected by hand with `rocprofv3 --pmc` (sections 3-4), which is what
rocprof-compute does underneath. On an MI300X the commands above work as written. Read its report the way
we read our tables: first **speed-of-light** (which unit is closest to its peak), then the memory chart,
then occupancy/stalls for the top kernel.

**rocprof-sys** (formerly Omnitrace) is the whole-application tracer: CPU call stacks (sampling),
Python frames, HIP/HSA API, kernels, RCCL/MPI, and power/clock samples on one Perfetto timeline:
`rocprof-sys-run -- python train.py` (or binary instrumentation with `rocprof-sys-instrument`). Use it
when the question is "what is the whole program doing", for example data loading vs GPU in a multi-GPU job.

## 6. Lessons from running the profilers for real

| What happened | Lesson |
|---|---|
| `rocprofv3` on `torch_profiler.py` crashed at process exit | do not nest profilers: torch.profiler (Kineto) and rocprofv3 both hook rocprofiler-sdk (CUPTI on NVIDIA). Profile a plain target script |
| `--path` rejected by rocprof-compute | the flag is `-d`/`--output-directory` in rocprofv3, `-n`/`-p` in rocprof-compute: check `--help` for your ROCm version |
| profiled one call | always skip the first iterations (lazy loading, autotuning, allocator warm-up) |
| GPU events said 3.2 ms, later 3.9 ms for the same GEMM | the VM's clocks vary: compare variants **in the same process, interleaved**, and report medians |
| `GRBM_GUI_ACTIVE` = 0 | virtualized GPUs hide some counters; a counter that reads 0 is "unsupported" until proven otherwise |
| a 64 MB cache flush made a GEMV "beat" DRAM | flush buffers must exceed the last-level cache (54 MB Infinity Cache here, 256 MB on MI300X) and be *read*, not written |

## 7. Nsight equivalents (the NVIDIA side)

```bash
nsys profile -t cuda,nvtx,osrt --stats=true -o mlp python -m experiments.p01_profile_target   # = rocprofv3 trace + stats
ncu --kernel-name regex:k6 --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section Occupancy --section WarpStateStats ./matmul 2048                                 # = rocprof-compute
ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum ./bandwidth
#   sectors / requests = 4 for perfectly coalesced fp32 loads, up to 32 when uncoalesced
```
These commands are in `scripts/run_all.sh` (the `cuda` branch of the `tools` stage) and run as soon as a T4 is available.
"""),
]
