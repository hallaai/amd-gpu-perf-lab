// Lab 06 - warp (32) vs wavefront (64): the bugs and costs of assuming one width.
//
// NVIDIA warps are 32 threads. AMD CDNA GPUs (MI100/MI200/MI300) run 64-thread wavefronts. AMD RDNA
// GPUs (Radeon, V710) run wave32 by default but can be compiled for wave64 (-mwavefrontsize64), so on
// one V710 we can run the SAME source both ways and see what breaks.
//
//   test 1  warpSize at run time                     32 or 64
//   test 2  ballot -> popcount with a 32-bit mask    CUDA-ported code truncates the 64-bit HIP ballot:
//                                                    lanes 32..63 vanish -> undercount on wave64 only
//   test 3  reduction hard-coded for 64 lanes        AMD-first code starts shuffling at offset 32; on a
//                                                    32-wide warp shfl_down(v, 32) returns v itself,
//                                                    so every value is counted twice -> wrong on wave32
//   test 4  warpSize-generic versions                correct on both
//   test 5  32-thread blocks                         on wave64 every wavefront is half empty (exec mask
//                                                    has 32 of 64 lanes on): bandwidth drops
//
// Build:  hipcc -O3 -std=c++17 --offload-arch=gfx1101 -x hip wavefront.cu -o wavefront_w32
//         hipcc -O3 -std=c++17 --offload-arch=gfx1101 -mwavefrontsize64 -x hip wavefront.cu -o wavefront_w64
//         nvcc  -O3 -std=c++17 -arch=sm_75 wavefront.cu -o wavefront
#include <cmath>
#include <vector>

#include "../common/bench.h"

#if defined(__HIPCC__)
using lane_mask_t = unsigned long long;                     // HIP ballots are 64-bit: up to 64 lanes
__device__ __forceinline__ lane_mask_t wave_ballot(int p) { return __ballot(p); }
__device__ __forceinline__ int mask_popc(lane_mask_t m) { return __popcll(m); }
#else
using lane_mask_t = unsigned;                               // CUDA ballots are 32-bit: a warp is 32 lanes
__device__ __forceinline__ lane_mask_t wave_ballot(int p) { return __ballot_sync(0xffffffffu, p); }
__device__ __forceinline__ int mask_popc(lane_mask_t m) { return __popc(m); }
#endif

__global__ void read_warp_size(int* out) { *out = warpSize; }

// Count x > 0 per wavefront with a ballot. Correct: keep the full lane mask type.
__global__ void count_positive_ok(const float* x, int n, int* count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const lane_mask_t m = wave_ballot(i < n && x[i] > 0.f);
  if (threadIdx.x % warpSize == 0) atomicAdd(count, mask_popc(m));
}

// Bug ported from CUDA: the mask is stored in a 32-bit unsigned, as on NVIDIA.
__global__ void count_positive_truncated(const float* x, int n, int* count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned m = (unsigned)wave_ballot(i < n && x[i] > 0.f);  // drops lanes 32..63 on wave64
  if (threadIdx.x % warpSize == 0) atomicAdd(count, __popc(m));
}

// Bug the other way: AMD-first code that assumes 64 lanes.
__global__ void sum_hardcoded64(const float* x, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? x[i] : 0.f;
  for (int off = 32; off > 0; off >>= 1) v += warp_shfl_down(v, off);  // off=32 is out of range on wave32
  if (threadIdx.x % 64 == 0) atomicAdd(out, v);
}

__global__ void sum_generic(const float* x, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? x[i] : 0.f;
  for (int off = warpSize / 2; off > 0; off >>= 1) v += warp_shfl_down(v, off);
  if (threadIdx.x % warpSize == 0) atomicAdd(out, v);
}

__global__ void copy_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}

int main() {
  DeviceInfo dev = query_device();
  print_device(dev);
  int* d_int;
  GPU_CHECK(gpuMalloc(&d_int, sizeof(int)));
  read_warp_size<<<1, 1>>>(d_int);
  int ws = 0;
  GPU_CHECK(gpuMemcpy(&ws, d_int, sizeof(int), gpuMemcpyDeviceToHost));
  std::printf("\n[lab06] warpSize seen by the kernel = %d\n", ws);

  const int n = 1 << 20;
  std::vector<float> h(n);
  int positives = 0;
  double total = 0;
  for (int i = 0; i < n; ++i) {
    h[i] = ((i * 37) % 101 - 50) / 50.0f;
    positives += h[i] > 0.f;
    total += h[i];
  }
  float *x, *y, *d_f;
  GPU_CHECK(gpuMalloc(&x, n * 4));
  GPU_CHECK(gpuMalloc(&y, n * 4));
  GPU_CHECK(gpuMalloc(&d_f, 4));
  GPU_CHECK(gpuMemcpy(x, h.data(), n * 4, gpuMemcpyHostToDevice));

  auto count = [&](auto kernel) {
    GPU_CHECK(gpuMemset(d_int, 0, 4));
    kernel<<<n / 256, 256>>>(x, n, d_int);
    GPU_CHECK_LAUNCH();
    int c = 0;
    GPU_CHECK(gpuMemcpy(&c, d_int, 4, gpuMemcpyDeviceToHost));
    return c;
  };
  auto sum = [&](auto kernel) {
    GPU_CHECK(gpuMemset(d_f, 0, 4));
    kernel<<<n / 256, 256>>>(x, n, d_f);
    GPU_CHECK_LAUNCH();
    float s = 0;
    GPU_CHECK(gpuMemcpy(&s, d_f, 4, gpuMemcpyDeviceToHost));
    return s;
  };
  const int c_ok = count(count_positive_ok), c_bad = count(count_positive_truncated);
  const float s64 = sum(sum_hardcoded64), sgen = sum(sum_generic);
  std::printf("  ballot count, full mask       : %d (expected %d) %s\n", c_ok, positives, c_ok == positives ? "OK" : "WRONG");
  std::printf("  ballot count, 32-bit mask     : %d (expected %d) %s\n", c_bad, positives, c_bad == positives ? "OK" : "WRONG");
  std::printf("  sum, hard-coded 64 lanes      : %.1f (expected %.1f) %s\n", s64, total, std::fabs(s64 - total) < 1 ? "OK" : "WRONG");
  std::printf("  sum, warpSize-generic         : %.1f (expected %.1f) %s\n", sgen, total, std::fabs(sgen - total) < 1 ? "OK" : "WRONG");
  std::printf("RESULT {\"lab\":\"wavefront\",\"variant\":\"correctness\",\"backend\":\"%s\",\"device\":\"%s\",\"build\":\"%s\",\"warp_size\":%d,"
              "\"ballot_full_ok\":%s,\"ballot_32bit_ok\":%s,\"sum_hardcoded64_ok\":%s,\"sum_generic_ok\":%s}\n",
              GPU_BACKEND, dev.name, kBuild, ws, c_ok == positives ? "true" : "false", c_bad == positives ? "true" : "false",
              std::fabs(s64 - total) < 1 ? "true" : "false", std::fabs(sgen - total) < 1 ? "true" : "false");

  // Test 5: block size vs wavefront size, memory-bound copy of 256 MiB.
  const size_t big = 64ull << 20;
  float *a, *b;
  GPU_CHECK(gpuMalloc(&a, big * 4));
  GPU_CHECK(gpuMalloc(&b, big * 4));
  GPU_CHECK(gpuMemset(a, 0, big * 4));
  for (int block : {32, 64, 256}) {
    const float ms = time_median_ms([&] { copy_kernel<<<(unsigned)((big + block - 1) / block), block>>>(a, b, big); });
    GPU_CHECK_LAUNCH();
    char name[64];
    std::snprintf(name, sizeof(name), "copy_block%d_wave%d", block, ws);
    emit_result("wavefront", name, dev, ms, 0, 2.0 * big * 4 / (ms * 1e-3) / 1e9, 0, true,
                "\"block\":" + std::to_string(block) + ",\"warp_size\":" + std::to_string(ws));
  }
  return 0;
}
