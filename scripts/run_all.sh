#!/usr/bin/env bash
# Run every lab and experiment on this VM's GPU; logs + JSON go to results/<backend>_<gpu>/.
#   bash scripts/run_all.sh            # everything
#   bash scripts/run_all.sh labs tools # only some stages: labs tests starter blas kernels training tools
# A failing stage is logged and the script moves on.
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/venv/bin/activate
export PATH=/usr/local/cuda-12.8/bin:/opt/rocm/bin:$PATH
export PYTHONPATH=$PWD
OUT=$(python -c "from pyperf.bench import results_dir; print(results_dir())")
LOGS="$OUT/logs"
mkdir -p "$LOGS"
STAGES=${*:-"labs tests starter blas kernels training tools"}
BACKEND=$(python -c "from pyperf.bench import backend; print(backend())")
echo "results -> $OUT (backend=$BACKEND)"

stage() { [[ " $STAGES " == *" $1 "* ]]; }
run() {  # run <name> <timeout-seconds> <command...>
  local name=$1 limit=$2; shift 2
  echo "== $name"
  local t0=$SECONDS
  timeout "$limit" "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "   rc=$rc  $((SECONDS - t0))s  -> $LOGS/$name.log"
  return 0
}

if stage labs; then
  run build 900 bash labs/build.sh
  BIN=labs/bin/$BACKEND
  for lab in bandwidth reduction "matmul 4096" blaslt_search wavefront wavefront_w64 reduction_w64; do
    set -- $lab
    [ -x "$BIN/$1" ] && run "lab_$1" 1200 "$BIN/$@"
  done
  [ -x "$BIN/cutlass_gemm" ] && run lab_cutlass 600 "$BIN/cutlass_gemm" 4096
  grep -h '^RESULT ' "$LOGS"/lab_*.log | sed 's/^RESULT //' > "$OUT/labs.jsonl"
fi

stage tests && run pytest 1800 python -m pytest -q tests

if stage starter; then
  run torch_profiler_original 600 python examples/torch_profiler.py   # the starter script, unchanged
  mv -f trace.json "$OUT/trace_torch_profiler_original.json" 2>/dev/null
  run e01_profile_mlp 900 python -m experiments.e01_profile_mlp
  run e02_faster_kernel_ladder 1800 python -m experiments.e02_faster_kernel_ladder
  run e03_fusion 1200 python -m experiments.e03_fusion
fi

stage blas && run e04_blas 3600 python -m experiments.e04_blas
if stage kernels; then
  run e05_kernels 1800 python -m experiments.e05_kernels
  run e07_pipeline_stages 1800 python -m experiments.e07_pipeline_stages
fi
if stage training; then
  # one process per workload; the max-autotune variant separately (it segfaulted once on ROCm)
  run e06_embedding 1800 python -m experiments.e06_training embedding
  run e06_dcnv2 1800 python -m experiments.e06_training dcnv2 --skip v10
  run e06_dcnv2_v10 1800 python -m experiments.e06_training dcnv2 --only v10
  run e06_minigpt 2400 python -m experiments.e06_training minigpt
  if [ "$BACKEND" = hip ]; then
    # RDNA3: fused SDPA (AOTriton) is opt-in and read at start-up -> a separate process with the flag set
    run e06_minigpt_aotriton 2400 env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
      python -m experiments.e06_training minigpt --only v1,v2,v3,v4 --tag aotriton
  fi
fi

if stage tools; then
  BIN=labs/bin/$BACKEND
  if [ "$BACKEND" = cuda ]; then
    # Nsight Systems: the timeline of the whole program (CPU threads, CUDA API calls, kernels, memcpy).
    run nsys_mlp 900 nsys profile -t cuda,nvtx,osrt --stats=true --force-overwrite true \
      -o "$OUT/nsys_mlp" python -m experiments.p01_profile_target
    # Nsight Compute: deep-dive into single kernels (speed-of-light %, memory chart, occupancy, stalls).
    run ncu_matmul 1800 ncu --kernel-name regex:'k2_coalesced|k3_smem|k5_2d|k6_vec|k7_wmma_fp16' --launch-count 5 \
      --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
      --section WarpStateStats "$BIN/matmul" 2048
    run ncu_bandwidth 900 ncu --kernel-name regex:'copy_naive|copy_uncoalesced' --launch-count 2 \
      --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,dram__bytes_read.sum,gpu__time_duration.sum \
      "$BIN/bandwidth"
  else
    # rocprofv3: AMD's tracer/profiler. Kernel trace + per-kernel statistics (like nsys --stats).
    # Not on torch_profiler.py: torch.profiler and rocprofv3 both hook rocprofiler-sdk -> crash at exit.
    run rocprofv3_mlp 900 rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --stats \
      --output-format csv pftrace -d "$OUT/rocprofv3_mlp" -- python -m experiments.p01_profile_target
    run rocprofv3_matmul 900 rocprofv3 --kernel-trace --stats --output-format csv -d "$OUT/rocprofv3_matmul" -- "$BIN/matmul" 2048
    # Hardware counters, one pass per group (a pass can only hold what the counter hardware can
    # sample at once). These are the raw inputs rocprof-compute (Omniperf) would turn into its
    # report; Omniperf itself does not support gfx1101 (it targets Instinct MI GPUs).
    i=0
    for group in "SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS" "SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE GRBM_GUI_ACTIVE" \
                 "GL2C_HIT GL2C_MISS" "SQ_WAIT_INST_ANY SQ_WAVE_CYCLES SQ_BUSY_CYCLES"; do
      i=$((i + 1))
      run "rocprofv3_pmc_matmul_$i" 900 rocprofv3 --pmc $group --output-format csv -d "$OUT/rocprofv3_pmc_matmul_$i" -- "$BIN/matmul" 1024
      run "rocprofv3_pmc_bandwidth_$i" 900 rocprofv3 --pmc $group --output-format csv -d "$OUT/rocprofv3_pmc_bandwidth_$i" -- "$BIN/bandwidth"
    done
    run rocprof_compute_attempt 600 rocprof-compute profile -d "$OUT/rocprof_compute" --no-roof -- "$BIN/matmul" 1024
    run amd_smi 60 bash -c "amd-smi static | sed -E 's/(ASIC_SERIAL:).*/\\1 <masked>/'"   # no serials in logs
  fi
fi
python scripts/summarize.py "$OUT" > "$OUT/SUMMARY.md" 2> "$LOGS/summarize.log" || true
echo "done: $OUT"
