// bench.h - timing that is honest about GPU asynchrony.
//
// A kernel launch returns to the CPU immediately; the GPU runs it later. So a CPU timer around a
// launch measures only the launch. GPU events are timestamps written *by the GPU* into its own
// command stream, so (stop - start) is the time the GPU actually spent between them.
//
// Rules used here (the same ones Triton's do_bench and nvbench follow):
//   1. warm up first (first launch pays for module loading, clocks ramping, caches cold);
//   2. time many repetitions and report the median (robust to the odd slow run);
//   3. flush L2 between runs when you want DRAM numbers, not cache numbers.
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "gpu_compat.h"

// Reads a big buffer so it displaces everything else from the caches. Reading (not memset) matters:
// a write-flush leaves the cache full of dirty lines whose write-back then competes with the kernel
// being timed.
__global__ void flush_read_kernel(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *sink = acc;  // practically never true; keeps the loads from being optimized away
}

class L2Flusher {
 public:
  // Must exceed the LAST-level cache, not just L2: V710 (Navi32) has a 54 MB Infinity Cache and
  // MI300X 256 MB. With a 64 MB flush, a 32 MB matrix stayed cached and "beat" DRAM peak.
  explicit L2Flusher(size_t bytes = 512ull << 20) : bytes_(bytes) {
    GPU_CHECK(gpuMalloc(&buf_, bytes_));
    GPU_CHECK(gpuMemset(buf_, 1, bytes_));
    GPU_CHECK(gpuMalloc(&sink_, sizeof(unsigned)));
  }
  ~L2Flusher() {  // destructors must not exit; ignore the codes explicitly
    (void)gpuFree(buf_);
    (void)gpuFree(sink_);
  }
  void flush() {
    flush_read_kernel<<<1024, 256>>>(static_cast<const uint4*>(buf_), bytes_ / sizeof(uint4), sink_);
    GPU_CHECK_LAUNCH();
  }
 private:
  void* buf_ = nullptr;
  unsigned* sink_ = nullptr;
  size_t bytes_;
};

// Returns the median time in milliseconds of `fn()` (which must enqueue GPU work).
template <typename F>
float time_median_ms(F&& fn, int warmup = 3, int iters = 20, bool flush_l2 = true) {
  L2Flusher flusher;
  for (int i = 0; i < warmup; ++i) fn();
  GPU_CHECK(gpuDeviceSynchronize());
  gpuEvent_t start, stop;
  GPU_CHECK(gpuEventCreate(&start));
  GPU_CHECK(gpuEventCreate(&stop));
  std::vector<float> ms(iters);
  for (int i = 0; i < iters; ++i) {
    if (flush_l2) flusher.flush();
    GPU_CHECK(gpuEventRecord(start));
    fn();
    GPU_CHECK(gpuEventRecord(stop));
    GPU_CHECK(gpuEventSynchronize(stop));
    GPU_CHECK(gpuEventElapsedTime(&ms[i], start, stop));
  }
  GPU_CHECK(gpuEventDestroy(start));
  GPU_CHECK(gpuEventDestroy(stop));
  std::sort(ms.begin(), ms.end());
  return ms[iters / 2];
}

// One machine-readable line per measurement; scripts/run_all.sh greps "RESULT " into results/*.jsonl.
// Which binary produced a result: build.sh compiles some labs twice on RDNA, once with
// -mwavefrontsize64 -DLAB_WAVE64 (the host cannot see the wave size a kernel was compiled for).
#ifdef LAB_WAVE64
constexpr const char* kBuild = "wave64";
#else
constexpr const char* kBuild = "default";
#endif

inline void emit_result(const char* lab, const char* variant, const DeviceInfo& d, double ms,
                        double gflops, double gbps, double max_err, bool ok, const std::string& extra = "") {
  std::printf("  %-28s %9.3f ms  %9.1f GFLOP/s  %7.1f GB/s  err=%.2e  %s\n", variant, ms, gflops, gbps,
              max_err, ok ? "OK" : "WRONG");
  std::printf("RESULT {\"lab\":\"%s\",\"variant\":\"%s\",\"backend\":\"%s\",\"device\":\"%s\",\"build\":\"%s\","
              "\"ms\":%.5f,\"gflops\":%.2f,\"gbps\":%.2f,\"peak_gbps\":%.1f,\"max_err\":%.3e,\"ok\":%s%s%s}\n",
              lab, variant, GPU_BACKEND, d.name, kBuild, ms, gflops, gbps, d.peak_gbps, max_err, ok ? "true" : "false",
              extra.empty() ? "" : ",", extra.c_str());
}
