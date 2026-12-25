"""A plain workload for the vendor profilers (rocprofv3 / rocprof-compute / Nsight) to trace.

Do not point an external profiler at a script that also runs torch.profiler: both hook the same
vendor tracing library (rocprofiler-sdk on AMD, CUPTI on NVIDIA). On ROCm this crashed rocprofv3
at process exit. This script runs the starter script's MLP (forward and a training step), with no profiler
inside. Run: rocprofv3 --kernel-trace --stats -d out -- python -m experiments.p01_profile_target
"""
from __future__ import annotations

import torch

D = 4096  # width of the layers: each input row is a vector of 4096 numbers, each Linear is 4096 x 4096


def main() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.ReLU(), torch.nn.Linear(D, D)).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(64, D, device="cuda")
    for _ in range(20):
        with torch.inference_mode():
            model(x)
    for _ in range(10):
        loss = model(x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print("done")


if __name__ == "__main__":
    main()
