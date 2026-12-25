# GPU performance lab: CUDA/HIP, BLAS, Triton, profiling, run on a real AMD GPU

A hands-on lab in **GPU software performance engineering for AI/ML**. The focus is AMD:
HIP/ROCm, rocBLAS/hipBLASLt, wave32 vs wave64, rocprofv3/Omniperf. Everything was measured on an
**AMD Radeon PRO V710** (RDNA3, gfx1101, ROCm, PyTorch 2.14.1+rocm7.2, Triton 3.8) on Azure.
The code is portable to NVIDIA (nvcc/CUDA), but the T4 quota request was refused, so no NVIDIA results exist yet.

## Start here: the notebooks

| Notebook | Content |
|---|---|
| [00_start_here](notebooks/00_start_here.ipynb) | vocabulary (kernel, GEMM, `D = 4096`, Linear+bias+GELU, Triton kernel); how the GPU VM was obtained; every problem → fix → what changed |
| [01_hip_rocm_wavefronts](notebooks/01_hip_rocm_wavefronts.ipynb) | ROCm stack, AMD vs NVIDIA terms, CDNA vs RDNA; live HIP compile, hipify, wave32/wave64 bugs, bandwidth/reduction/GEMM labs, AMDGCN ISA |
| [02_blas_rocblas_hipblaslt](notebooks/02_blas_rocblas_hipblaslt.ipynb) | roofline, Tensile kernel-name decoding, rocBLAS vs hipBLASLt, algorithm search, TunableOp, Triton vs BLAS, fused Linear+bias+GELU, the `num_stages` / `num_warps` sweet spot |
| [03_profiling_rocprof_omniperf](notebooks/03_profiling_rocprof_omniperf.ipynb) | torch.profiler review of `examples/torch_profiler.py`, rocprofv3 traces/stats, hardware counters, Omniperf/rocprof-sys, Nsight equivalents |
| [04_training_optimization](notebooks/04_training_optimization.ipynb) | embedding classifier (6.9x), DCNv2 ranker (3.3x), MiniGPT (3.4x): evidence → fix → what changed |
| [05_qa_from_measurements](notebooks/05_qa_from_measurements.ipynb) | the project in one paragraph; common GPU performance questions answered with the measurements |
| [06_bottleneck_map](notebooks/06_bottleneck_map.ipynb) | what Omniperf is; every case drawn: GPU data-path diagram with each bottleneck pinned, case × bottleneck matrix, roofline with before→after arrows, CU-utilisation schemas, training busy/MFU |

The notebooks are generated from `notebooks/src/nb*.py` (`python notebooks/build.py`) and were executed on
the V710 (`jupyter nbconvert --execute`). Cells marked LIVE compile and profile on the GPU. The others read `results/`.

**Architecture diagrams.** Cells starting with `# DIAGRAM` draw schemas with matplotlib, no GPU needed (`notebooks/nbdiag_hw.py`: ROCm stack, thread → wave → workgroup → CU, CU anatomy RDNA3 vs CDNA3, memory pyramid, MI300X chiplets, coalescing, wave32/64 bugs, GEMM tiling; `notebooks/nbdiag_sw.py`: speed-up ladder, HIP vs Triton, fusion, split-K, `num_stages`, CPU/GPU queue, profiling funnel, occupancy, prefill vs decode). `build.py` draws them locally and keeps every other cell's saved GPU outputs when the source is unchanged (`--no-keep` drops them).

## Headline results (Radeon PRO V710)

| Experiment | Before | After | What changed |
|---|---|---|---|
| FP32 GEMM 4096³ (lab 03) | 455 GFLOP/s naive | 9 450 GFLOP/s (hipBLAS SGEMM: 7 744) | kernel: LDS tiling, 8x8 register blocking, float4 |
| LDS tree reduction, same source | 224 GB/s (wave32) | 384 GB/s (wave64) | compile flag `-mwavefrontsize64`: half the waves, 46% fewer instructions |
| hipBLASLt, 256x256x65536 (lab 05) | 0.97 ms (heuristic #0) | 0.34 ms (best of 32) | algorithm search |
| Linear+bias+GELU 8192x4096x1024 | 2.87 ms eager | 1.87 ms | `torch.compile(mode="max-autotune")` fused Triton template |
| Embedding classifier step | 22.5 ms | 3.25 ms | data on GPU, EmbeddingBag/Triton bag, fused Adam, torch.compile |
| DCNv2 ranker step | 3.87 ms (naive GPU port) | 1.17 ms | AMP / TunableOp / max-autotune for badly-shaped GEMMs |
| MiniGPT step | 238 ms | 70 ms (30% MFU) | AMP, fused AdamW, AOTriton flash attention |
| Triton GEMM 4096³ fp16, 128x128x64 tile | 11.6 TFLOP/s (1 stage) | 35.6 (2 stages); 4+ stages do not fit 64 KB LDS | `num_stages`; best overall 2 stages, 44.5 TFLOP/s |
| Triton GEMM 4096³, 128x128x32 | 3.1 TFLOP/s (1 warp, 710 spills) | 44.6 (8 warps) | `num_warps` |

## Layout

```
labs/            C++ kernels, one source for nvcc and hipcc (common/gpu_compat.h, common/bench.h)
  01_bandwidth 02_reduction 03_matmul 04_cutlass (NVIDIA) 05_blaslt 06_wavefront   build.sh
pyperf/          Python helpers: bench.py (timing, peaks, results), models.py, kernels/ (Triton + C++ extension)
experiments/     e01 profiler review, e02 kernel ladder, e03 fusion, e04 BLAS, e05 kernels, e06 training, e07 num_stages/num_warps sweep, p01 profiler target
tests/           pytest: kernels vs references and model regressions (GPU, pass on the V710);
                 repo checks (English only, no secrets, notebooks match sources; run anywhere)
scripts/         azure/gpu-vm.ps1 (create/start/stop/sync/delete), setup_amd.sh, setup_nvidia.sh, run_all.sh, summarize.py
results/hip_v710 logs, JSON, rocprofv3 traces + counters, Perfetto traces
notebooks/       the course (src/ = sources, build.py = assembler, nbplot.py = chart helpers, nbdiag*.py = diagrams)
examples/        starter script (torch_profiler.py) and the original embedding-classifier notebook
docs/            PROJECT_SUMMARY.md: full project brief
```

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q tests        # GPU tests skip automatically without a CUDA/ROCm GPU
```

## Reproduce

```powershell
./scripts/azure/gpu-vm.ps1 create v710      # Standard_NV24ads_V710_v5, East US, SSH from your IP only
./scripts/azure/gpu-vm.ps1 sync v710
./scripts/azure/gpu-vm.ps1 ssh v710
```
On the VM: `bash scripts/setup_amd.sh phase1`, `sudo reboot`, `bash scripts/setup_amd.sh phase2`, `bash scripts/setup_amd.sh sdk`
(the fixes from notebook 00, section 2), then
`bash scripts/run_all.sh` (all stages, ~10 minutes) or `bash scripts/run_all.sh labs training`.
For NVIDIA: `create t4`, `bash scripts/setup_nvidia.sh` (twice, with a reboot in between), then `run_all.sh`.
The charts pick up a `results/cuda_*` folder automatically.

Delete everything afterwards: `./scripts/azure/gpu-vm.ps1 delete all` (removes the resource group).

## Limitations

* **AMD only.** NVIDIA numbers (T4, CUTLASS lab, Nsight runs) are not measured: the T4 quota was refused in
  8 regions and needs a manual Azure support request.
* **One GPU model, virtualized.** The V710 is an RDNA3 (graphics-line) GPU exposed through SR-IOV (MxGPU).
  Clocks vary about 20% between runs, some counters read 0, and rocprof-compute (Omniperf) does not support
  gfx1101. Datacenter AMD GPUs (MI300X, CDNA3, wave64) differ in tuning, though not in programming model.
* **Single-run medians.** Each number is the median of 20-50 repetitions in one run, not a distribution over
  runs. Treat differences under ~20% on large compute-bound kernels as noise.
* The MiniGPT harness syncs every 8 steps to avoid a ROCm runtime crash when the CPU queues too far ahead
  (see notebook 04, section 4).

A full brief of the project (definitions, all results, problems and fixes, caveats): [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md).

## License

[MIT](LICENSE).
