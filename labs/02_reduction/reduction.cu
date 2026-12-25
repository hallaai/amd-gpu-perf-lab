// Lab 02 - parallel reduction (sum of N floats): the building block of softmax, LayerNorm/RMSNorm,
// loss functions and attention.
//
// A reduction is memory-bound (1 add per 4 bytes loaded), so the goal is to read the input at full
// DRAM bandwidth while combining partial sums cheaply. The ladder:
//
//   atomic_naive      every thread atomically adds into one global counter. All updates to one address
//                     serialize in the L2 -> slow regardless of how fast memory is.
//   smem_tree         each block sums its 256 elements in shared memory (log2(256) = 8 steps with
//                     __syncthreads between them), then one atomic per block.
//   warp_shuffle      each thread first sums many elements in a register (grid-stride loop), then
//                     a warp combines its 32 (or 64 on AMD) values with register-to-register shuffles,
//                     no shared memory and no barrier inside the warp. One atomic per block.
//   warp_shuffle_f4   same, with 16-byte vector loads.
//   cub / hipcub      the vendor library (CUB on NVIDIA, hipCUB/rocPRIM on AMD) as the yardstick.
//
// Build:  nvcc  -O3 -std=c++17 -arch=sm_75 -lineinfo reduction.cu -o reduction
//         hipcc -O3 -std=c++17 --offload-arch=gfx1101 -munsafe-fp-atomics -x hip reduction.cu -o reduction
#include <cmath>
#include <random>
#include <vector>

#include "../common/bench.h"

#if defined(__HIPCC__)
  #if __has_include(<hipcub/hipcub.hpp>)
    #include <hipcub/hipcub.hpp>
    namespace vcub = hipcub;
    #define HAVE_VCUB 1
  #endif
#else
  #include <cub/cub.cuh>
  namespace vcub = cub;
  #define HAVE_VCUB 1
#endif

__global__ void reduce_atomic_naive(const float* __restrict__ x, float* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

template <int BLOCK>
__global__ void reduce_smem_tree(const float* __restrict__ x, float* out, size_t n) {
  __shared__ float s[BLOCK];
  size_t i = blockIdx.x * (size_t)BLOCK + threadIdx.x;
  s[threadIdx.x] = (i < n) ? x[i] : 0.f;
  __syncthreads();
  // Sequential addressing: active threads stay contiguous (no divergence inside a warp until the
  // last few steps) and consecutive threads hit consecutive shared-memory banks (no bank conflicts).
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

// Combine one value per thread into one value per block, then one atomic.
__device__ __forceinline__ void block_reduce_and_add(float acc, float* out) {
  __shared__ float partial[32];  // enough for 1024 threads / warp of 32
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;
  acc = warp_reduce_sum(acc);
  if (lane == 0) partial[wid] = acc;
  __syncthreads();
  const int nwarps = blockDim.x / warpSize;
  if (wid == 0) {
    acc = (lane < nwarps) ? partial[lane] : 0.f;
    acc = warp_reduce_sum(acc);
    if (lane == 0) atomicAdd(out, acc);
  }
}

__global__ void reduce_warp_shuffle(const float* __restrict__ x, float* out, size_t n) {
  float acc = 0.f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) acc += x[i];
  block_reduce_and_add(acc, out);
}

__global__ void reduce_warp_shuffle_f4(const float4* __restrict__ x, float* out, size_t n4) {
  float acc = 0.f;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += stride) {
    float4 v = x[i];
    acc += (v.x + v.y) + (v.z + v.w);
  }
  block_reduce_and_add(acc, out);
}

int main() {
  DeviceInfo dev = query_device();
  print_device(dev);

  const size_t n = 1ull << 26;         // 64 Mi floats = 256 MiB
  const size_t n_small = 1ull << 22;   // the naive atomic version gets a smaller input (it is that slow)
  std::vector<float> h(n);
  std::mt19937 rng(0);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  double ref = 0, ref_abs = 0, ref_small = 0, ref_small_abs = 0;
  for (size_t i = 0; i < n; ++i) {
    h[i] = dist(rng);
    ref += h[i];
    ref_abs += std::fabs(h[i]);
    if (i < n_small) { ref_small += h[i]; ref_small_abs += std::fabs(h[i]); }
  }

  float *x, *out;
  GPU_CHECK(gpuMalloc(&x, n * sizeof(float)));
  GPU_CHECK(gpuMalloc(&out, sizeof(float)));
  GPU_CHECK(gpuMemcpy(x, h.data(), n * sizeof(float), gpuMemcpyHostToDevice));

  auto result = [&]() {
    float r;
    GPU_CHECK(gpuMemcpy(&r, out, sizeof(float), gpuMemcpyDeviceToHost));
    return r;
  };
  // Float sums depend on order; accept an error tiny relative to sum(|x|).
  auto report = [&](const char* name, float ms, size_t count, double expect, double expect_abs) {
    double err = std::fabs(result() - expect);
    bool ok = err <= 2e-6 * expect_abs + 1e-3;
    emit_result("reduction", name, dev, ms, count / (ms * 1e-3) / 1e9, count * 4.0 / (ms * 1e-3) / 1e9, err, ok,
                "\"n\":" + std::to_string(count));
  };

  const int block = 256;
  const int grid_persistent = dev.sm_count * 8;
  std::printf("\n[lab02] n=%zu floats, block=%d, persistent grid=%d (GFLOP/s column = Gadds/s)\n", n, block,
              grid_persistent);

  float ms = time_median_ms([&] {
    GPU_CHECK(gpuMemset(out, 0, sizeof(float)));
    reduce_atomic_naive<<<(int)((n_small + block - 1) / block), block>>>(x, out, n_small);
  }, 1, 5);
  GPU_CHECK_LAUNCH();
  report("atomic_naive(n/16)", ms, n_small, ref_small, ref_small_abs);

  ms = time_median_ms([&] {
    GPU_CHECK(gpuMemset(out, 0, sizeof(float)));
    reduce_smem_tree<256><<<(int)((n + 255) / 256), 256>>>(x, out, n);
  });
  GPU_CHECK_LAUNCH();
  report("smem_tree", ms, n, ref, ref_abs);

  ms = time_median_ms([&] {
    GPU_CHECK(gpuMemset(out, 0, sizeof(float)));
    reduce_warp_shuffle<<<grid_persistent, block>>>(x, out, n);
  });
  GPU_CHECK_LAUNCH();
  report("warp_shuffle", ms, n, ref, ref_abs);

  ms = time_median_ms([&] {
    GPU_CHECK(gpuMemset(out, 0, sizeof(float)));
    reduce_warp_shuffle_f4<<<grid_persistent, block>>>(reinterpret_cast<const float4*>(x), out, n / 4);
  });
  GPU_CHECK_LAUNCH();
  report("warp_shuffle_f4", ms, n, ref, ref_abs);

#ifdef HAVE_VCUB
  void* temp = nullptr;
  size_t temp_bytes = 0;
  GPU_CHECK(vcub::DeviceReduce::Sum(temp, temp_bytes, x, out, (int)n));
  GPU_CHECK(gpuMalloc(&temp, temp_bytes));
  ms = time_median_ms([&] { GPU_CHECK(vcub::DeviceReduce::Sum(temp, temp_bytes, x, out, (int)n)); });
  report(GPU_BACKEND[0] == 'H' ? "hipcub_DeviceReduce" : "cub_DeviceReduce", ms, n, ref, ref_abs);
  GPU_CHECK(gpuFree(temp));
#endif

  GPU_CHECK(gpuFree(x));
  GPU_CHECK(gpuFree(out));
  return 0;
}
