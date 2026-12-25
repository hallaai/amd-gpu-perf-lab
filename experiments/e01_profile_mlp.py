"""E01 - examples/torch_profiler.py, reviewed and extended. Run: python -m experiments.e01_profile_mlp

The original script (examples/torch_profiler.py) is correct in its three steps: warm-up, GPU-event timing with peak
memory, and a profiler table + Perfetto trace. Review notes, each one implemented below:

  R1  Forward-only timing ran with autograd on: every call recorded a graph and kept activations
      alive, so "peak memory" was not the inference footprint. -> torch.inference_mode().
  R2  "0.85 ms" means nothing without the hardware ceiling. -> convert to TFLOP/s and % of peak.
  R3  Profiling a single call mixes in one-off profiler start-up cost. -> schedule(wait, warmup,
      active) over several steps, prof.step() each iteration.
  R4  sort_by="cuda_time_total" is the pre-2.4 name (now device_time_total); pick it at runtime.
  R5  fp32 on a GPU whose matrix units want fp16/bf16 leaves most of the chip idle. -> also time
      torch.autocast(fp16), and a full training step (forward + backward + optimizer).
  R6  Batch 64 is a single point. -> sweep the batch: small batches are memory-bound (weights are
      re-read for few rows), large ones compute-bound. That is the roofline in one table.
  R7  Same file runs on AMD: ROCm PyTorch keeps the torch.cuda API and ProfilerActivity.CUDA.
"""
from __future__ import annotations

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from pyperf.bench import bench, device_info, peaks, results_dir, save, sort_key, table

D = 4096


def make_model() -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.ReLU(), torch.nn.Linear(D, D)).cuda()


def fwd_flops(batch: int) -> float:
    return 2 * batch * D * D * 2  # two Linear layers, 2 flops per multiply-add


def timed(fn, flops: float, peak_tflops: float) -> dict:
    torch.cuda.reset_peak_memory_stats()
    r = bench(fn, warmup=10, rep=50)
    tflops = flops / (r["ms"] * 1e-3) / 1e12
    return {"ms": r["ms"], "tflops": tflops, "pct_peak": 100 * tflops / peak_tflops,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 1e6}


def main() -> None:
    info, pk = device_info(), peaks()
    print(info)
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(64, D, device="cuda")
    rows = []

    with torch.inference_mode():                                            # R1
        rows.append({"case": "forward fp32", **timed(lambda: model(x), fwd_flops(64), pk["fp32_tflops"])})
        with torch.autocast("cuda", dtype=torch.float16):                   # R5
            rows.append({"case": "forward fp16 autocast", **timed(lambda: model(x), fwd_flops(64), pk["fp16_tflops"])})

    def train_step(amp: bool) -> None:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = model(x).float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    rows.append({"case": "train step fp32", **timed(lambda: train_step(False), 3 * fwd_flops(64), pk["fp32_tflops"])})
    rows.append({"case": "train step fp16 autocast", **timed(lambda: train_step(True), 3 * fwd_flops(64), pk["fp16_tflops"])})
    print(table(rows, ["case", "ms", "tflops", "pct_peak", "peak_mem_mb"]))

    sweep = []                                                              # R6
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b in (1, 8, 64, 512, 4096):
            xb = torch.randn(b, D, device="cuda")
            r = timed(lambda: model(xb), fwd_flops(b), pk["fp16_tflops"])
            bytes_moved = 2 * (2 * D * D) + 2 * 3 * b * D                   # fp16 weights + activations
            r.update(batch=b, flop_per_byte=fwd_flops(b) / bytes_moved, gbps=bytes_moved / (r["ms"] * 1e-3) / 1e9)
            sweep.append(r)
    print("\nBatch sweep, fp16 forward (memory-bound -> compute-bound):")
    print(table(sweep, ["batch", "ms", "flop_per_byte", "gbps", "tflops", "pct_peak"]))

    trace = results_dir() / "trace_mlp_train.json"                          # R3 + R4
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True, record_shapes=True,
                 schedule=schedule(wait=1, warmup=2, active=3)) as prof:
        for _ in range(6):
            with record_function("train_step"):
                train_step(False)
            prof.step()
    prof_table = prof.key_averages().table(sort_by=sort_key(), row_limit=12)
    print(prof_table)
    prof.export_chrome_trace(str(trace))
    (results_dir() / "e01_profiler_table.txt").write_text(prof_table)
    print(f"trace for https://ui.perfetto.dev : {trace}")
    save("e01_profile_mlp", {"cases": rows, "batch_sweep": sweep})


if __name__ == "__main__":
    main()
