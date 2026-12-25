// Lab 01 - memory bandwidth: the first number to know about any GPU.
//
// Most ML kernels (elementwise ops, norms, softmax, embedding lookups, LLM decode) do little math
// per byte, so their speed is set by how fast DRAM can feed them. This lab measures how close each
// access pattern gets to the theoretical peak.
//
// What to look for:
//   copy_naive        one thread per element. Already decent: neighbouring threads touch
//                     neighbouring addresses, so the hardware merges a warp's 32 loads into a few
//                     wide transactions ("coalescing").
//   copy_grid_stride  a fixed grid (a few blocks per SM) loops over the array. Fewer blocks to
//                     schedule, same coalescing. The idiom used in production kernels.
//   copy_float4       each thread moves 16 bytes per instruction (LDG.128 / global_load_dwordx4).
//                     Fewer instructions in flight for the same bytes -> closer to peak.
//   copy_uncoalesced  same bytes, but neighbouring threads read addresses 32 KB apart. Each 32-byte
//                     sector fetched serves one 4-byte float -> wasted bandwidth. The L2 hides part
//                     of it; Nsight Compute shows it as many more sectors per request.
//   vadd_float4       c = a + b, 3 arrays: the classic STREAM "add" kernel.
//
// Build:  nvcc  -O3 -std=c++17 -arch=sm_75 -lineinfo bandwidth.cu -o bandwidth
//         hipcc -O3 -std=c++17 --offload-arch=gfx1101 -x hip bandwidth.cu -o bandwidth
#include <cmath>
#include <vector>

#include "../common/bench.h"

__global__ void copy_naive(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}

__global__ void copy_grid_stride(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) out[i] = in[i];
}

__global__ void copy_float4(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += stride) out[i] = in[i];
}

// View the array as rows x cols and read it column by column: thread i reads in[(i%rows)*cols + i/rows].
__global__ void copy_uncoalesced(const float* __restrict__ in, float* __restrict__ out, size_t rows, size_t cols) {
  size_t n = rows * cols;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = in[(i % rows) * cols + i / rows];
}

__global__ void vadd_float4(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c,
                            size_t n4) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += stride) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}

static double max_abs_diff(const std::vector<float>& x, const std::vector<float>& y) {
  double m = 0;
  for (size_t i = 0; i < x.size(); ++i) m = std::fmax(m, std::fabs((double)x[i] - y[i]));
  return m;
}

int main() {
  DeviceInfo dev = query_device();
  print_device(dev);

  const size_t rows = 8192, cols = 8192, n = rows * cols;  // 64 Mi floats = 256 MiB per array (>> L2)
  const size_t bytes = n * sizeof(float);
  std::vector<float> h_a(n), h_b(n), h_out(n), ref(n);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = (float)(i % 1000) * 0.001f;
    h_b[i] = (float)(i % 777) * 0.002f;
  }

  float *a, *b, *c;
  GPU_CHECK(gpuMalloc(&a, bytes));
  GPU_CHECK(gpuMalloc(&b, bytes));
  GPU_CHECK(gpuMalloc(&c, bytes));
  GPU_CHECK(gpuMemcpy(a, h_a.data(), bytes, gpuMemcpyHostToDevice));
  GPU_CHECK(gpuMemcpy(b, h_b.data(), bytes, gpuMemcpyHostToDevice));

  const int block = 256;
  const int grid_full = (int)((n + block - 1) / block);
  const int grid_persistent = dev.sm_count * 8;  // a few resident blocks per SM/CU is enough to saturate DRAM

  auto check_copy = [&](const std::vector<float>& expect) {
    GPU_CHECK(gpuMemcpy(h_out.data(), c, bytes, gpuMemcpyDeviceToHost));
    return max_abs_diff(h_out, expect);
  };
  auto report = [&](const char* name, float ms, double moved, double err) {
    emit_result("bandwidth", name, dev, ms, 0.0, moved / (ms * 1e-3) / 1e9, err, err == 0.0,
                "\"bytes\":" + std::to_string((long long)moved));
  };

  std::printf("\n[lab01] n=%zu floats (%.0f MiB per array), block=%d\n", n, bytes / 1048576.0, block);

  float ms = time_median_ms([&] { copy_naive<<<grid_full, block>>>(a, c, n); });
  GPU_CHECK_LAUNCH();
  report("copy_naive", ms, 2.0 * bytes, check_copy(h_a));

  ms = time_median_ms([&] { copy_grid_stride<<<grid_persistent, block>>>(a, c, n); });
  GPU_CHECK_LAUNCH();
  report("copy_grid_stride", ms, 2.0 * bytes, check_copy(h_a));

  ms = time_median_ms([&] {
    copy_float4<<<grid_persistent, block>>>(reinterpret_cast<const float4*>(a), reinterpret_cast<float4*>(c), n / 4);
  });
  GPU_CHECK_LAUNCH();
  report("copy_float4", ms, 2.0 * bytes, check_copy(h_a));

  for (size_t i = 0; i < n; ++i) ref[i] = h_a[(i % rows) * cols + i / rows];
  ms = time_median_ms([&] { copy_uncoalesced<<<grid_persistent, block>>>(a, c, rows, cols); });
  GPU_CHECK_LAUNCH();
  report("copy_uncoalesced", ms, 2.0 * bytes, check_copy(ref));

  for (size_t i = 0; i < n; ++i) ref[i] = h_a[i] + h_b[i];
  ms = time_median_ms([&] {
    vadd_float4<<<grid_persistent, block>>>(reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b),
                                            reinterpret_cast<float4*>(c), n / 4);
  });
  GPU_CHECK_LAUNCH();
  report("vadd_float4", ms, 3.0 * bytes, check_copy(ref));

  GPU_CHECK(gpuFree(a));
  GPU_CHECK(gpuFree(b));
  GPU_CHECK(gpuFree(c));
  return 0;
}
