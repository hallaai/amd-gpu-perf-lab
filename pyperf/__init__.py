"""pyperf: GPU performance experiments that run unchanged on NVIDIA (CUDA) and AMD (ROCm/HIP).

PyTorch's ROCm build keeps the `torch.cuda` API name, so `device="cuda"` means "the GPU" on both
vendors; `torch.version.hip` tells you which one you are on.
"""
