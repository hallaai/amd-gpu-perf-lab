"""A hand-written C++ GPU kernel (RMSNorm) compiled at runtime as a PyTorch extension.

This is how custom CUDA ops get into PyTorch models (vLLM, FlashAttention, xFormers all ship such
extensions). On a ROCm build of PyTorch, torch.utils.cpp_extension runs `hipify` over the same
source and compiles it with hipcc, so one .cu source serves both vendors. The only vendor-specific
line is the warp shuffle: CUDA needs the *_sync form with a lane mask, HIP's classic form has none,
and the wavefront may be 64 lanes, hence `warpSize` instead of a hard-coded 32.
"""
from __future__ import annotations

import functools

import torch

_CPP = "torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps);"

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
  #define SHFL_XOR(v, m) __shfl_xor(v, m)
#else
  #define SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, v, m)
#endif

// One block per row. Each thread accumulates a strided slice of the row in fp32, the block reduces
// (warp shuffles, then shared memory across warps), and every thread rescales its slice.
template <typename scalar_t>
__global__ void rmsnorm_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ w,
                               scalar_t* __restrict__ y, int cols, float eps) {
  const scalar_t* xr = x + (size_t)blockIdx.x * cols;
  scalar_t* yr = y + (size_t)blockIdx.x * cols;
  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = static_cast<float>(xr[c]);
    ss += v * v;
  }
  for (int o = warpSize / 2; o > 0; o >>= 1) ss += SHFL_XOR(ss, o);
  __shared__ float partial[32];
  __shared__ float rstd;
  const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
  if (lane == 0) partial[wid] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
    for (int i = 0; i < (int)((blockDim.x + warpSize - 1) / warpSize); ++i) total += partial[i];
    rstd = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  const float r = rstd;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    yr[c] = static_cast<scalar_t>(static_cast<float>(xr[c]) * r * static_cast<float>(w[c]));
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "tensors must be on the GPU");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(x.size(-1) == w.numel(), "weight size must match the last dimension");
  auto x2 = x.view({-1, x.size(-1)});
  auto y = torch::empty_like(x2);
  const int rows = x2.size(0), cols = x2.size(1);
  const int threads = 256;
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rmsnorm", [&] {
    rmsnorm_kernel<scalar_t><<<rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x2.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), cols, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y.view_as(x);
}
"""


@functools.lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load_inline

    return load_inline(name="pyperf_rmsnorm_ext", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["rmsnorm"],
                       extra_cuda_cflags=["-O3"], verbose=False)


def rmsnorm_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _module().rmsnorm(x.contiguous(), weight.contiguous(), eps)
