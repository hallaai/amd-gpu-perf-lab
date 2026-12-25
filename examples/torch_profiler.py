import torch
from torch.profiler import profile, ProfilerActivity, record_function

device = "cuda"
model = torch.nn.Sequential(
    torch.nn.Linear(4096, 4096), torch.nn.ReLU(), torch.nn.Linear(4096, 4096)
).to(device)
x = torch.randn(64, 4096, device=device)

# 1. Warm-up
for _ in range(10):
    model(x)
torch.cuda.synchronize()

# 2. Accurate timing with CUDA events
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
torch.cuda.reset_peak_memory_stats()
start.record()
for _ in range(100):
    model(x)
end.record()
torch.cuda.synchronize()
print(f"Mean time: {start.elapsed_time(end) / 100:.3f} ms")
print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")

# 3. Detailed per-operator profile
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    profile_memory=True,
    record_shapes=True,
) as prof:
    with record_function("forward"):
        model(x)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
prof.export_chrome_trace("trace.json")