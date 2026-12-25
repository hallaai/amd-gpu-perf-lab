// gpu_compat.h - one kernel source, two vendors.
//
// Compile with nvcc  -> NVIDIA CUDA runtime   (warp = 32 threads)
// Compile with hipcc -> AMD HIP/ROCm runtime   (wavefront = 64 threads on CDNA/MI300X, 32 on RDNA/V710)
//
// HIP is AMD's CUDA-like C++ dialect: the kernel language (__global__, threadIdx, __shared__,
// __syncthreads) is the same; only the host API prefix changes (cudaMalloc -> hipMalloc). Real
// projects do exactly this (llama.cpp's vendors/hip.h, PyTorch's hipify step). The alternative is
// running `hipify-perl file.cu > file.hip` once and keeping two copies.
#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define GPU_BACKEND "HIP"
  #define gpuError_t               hipError_t
  #define gpuSuccess               hipSuccess
  #define gpuGetErrorString        hipGetErrorString
  #define gpuGetLastError          hipGetLastError
  #define gpuMalloc                hipMalloc
  #define gpuFree                  hipFree
  #define gpuMemcpy                hipMemcpy
  #define gpuMemset                hipMemset
  #define gpuMemcpyHostToDevice    hipMemcpyHostToDevice
  #define gpuMemcpyDeviceToHost    hipMemcpyDeviceToHost
  #define gpuDeviceSynchronize     hipDeviceSynchronize
  #define gpuEvent_t               hipEvent_t
  #define gpuEventCreate           hipEventCreate
  #define gpuEventRecord           hipEventRecord
  #define gpuEventSynchronize      hipEventSynchronize
  #define gpuEventElapsedTime      hipEventElapsedTime
  #define gpuEventDestroy          hipEventDestroy
  #define gpuDeviceProp            hipDeviceProp_t
  #define gpuGetDeviceProperties   hipGetDeviceProperties
  #define gpuDeviceGetAttribute    hipDeviceGetAttribute
  #define gpuAttrMemClock          hipDeviceAttributeMemoryClockRate
  #define gpuAttrBusWidth          hipDeviceAttributeMemoryBusWidth
  #define gpuAttrClock             hipDeviceAttributeClockRate
#else
  #include <cuda_runtime.h>
  #define GPU_BACKEND "CUDA"
  #define gpuError_t               cudaError_t
  #define gpuSuccess               cudaSuccess
  #define gpuGetErrorString        cudaGetErrorString
  #define gpuGetLastError          cudaGetLastError
  #define gpuMalloc                cudaMalloc
  #define gpuFree                  cudaFree
  #define gpuMemcpy                cudaMemcpy
  #define gpuMemset                cudaMemset
  #define gpuMemcpyHostToDevice    cudaMemcpyHostToDevice
  #define gpuMemcpyDeviceToHost    cudaMemcpyDeviceToHost
  #define gpuDeviceSynchronize     cudaDeviceSynchronize
  #define gpuEvent_t               cudaEvent_t
  #define gpuEventCreate           cudaEventCreate
  #define gpuEventRecord           cudaEventRecord
  #define gpuEventSynchronize      cudaEventSynchronize
  #define gpuEventElapsedTime      cudaEventElapsedTime
  #define gpuEventDestroy          cudaEventDestroy
  #define gpuDeviceProp            cudaDeviceProp
  #define gpuGetDeviceProperties   cudaGetDeviceProperties
  #define gpuDeviceGetAttribute    cudaDeviceGetAttribute
  #define gpuAttrMemClock          cudaDevAttrMemoryClockRate
  #define gpuAttrBusWidth          cudaDevAttrGlobalMemoryBusWidth
  #define gpuAttrClock             cudaDevAttrClockRate
#endif

// Every runtime call returns an error code. Kernel launches do not, so check gpuGetLastError()
// right after a launch (catches bad launch configs) and synchronize to catch faults inside it.
#define GPU_CHECK(call)                                                                   \
  do {                                                                                    \
    gpuError_t err_ = (call);                                                             \
    if (err_ != gpuSuccess) {                                                             \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,           \
                   gpuGetErrorString(err_));                                              \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

#define GPU_CHECK_LAUNCH() GPU_CHECK(gpuGetLastError())

// ---- warp / wavefront primitives -------------------------------------------------------------
// CUDA needs an explicit mask of participating lanes (the *_sync forms, Volta+ independent thread
// scheduling). HIP's classic forms take no mask and span the whole wavefront. `warpSize` is a
// built-in on both; never hard-code 32 if the code must run on AMD Instinct (wave64).
template <typename T>
__device__ __forceinline__ T warp_shfl_xor(T v, int lane_mask) {
#if defined(__HIPCC__)
  return __shfl_xor(v, lane_mask);
#else
  return __shfl_xor_sync(0xffffffffu, v, lane_mask);
#endif
}

template <typename T>
__device__ __forceinline__ T warp_shfl_down(T v, int delta) {
#if defined(__HIPCC__)
  return __shfl_down(v, delta);
#else
  return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

// Butterfly reduction: after log2(warpSize) steps every lane holds the warp-wide sum.
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) v += warp_shfl_xor(v, offset);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) v = fmaxf(v, warp_shfl_xor(v, offset));
  return v;
}

// ---- device info -----------------------------------------------------------------------------
struct DeviceInfo {
  char name[256];
  int sm_count;           // NVIDIA: streaming multiprocessors (SM). AMD: compute units (CU).
  int warp_size;          // 32 on NVIDIA and RDNA, 64 on AMD CDNA (MI200/MI300)
  double peak_gbps;       // theoretical DRAM bandwidth from memory clock x bus width
  int clock_mhz;
  size_t smem_per_block;  // shared memory (NVIDIA) = LDS, local data share (AMD)
  int regs_per_block;
};

inline DeviceInfo query_device(int dev = 0) {
  gpuDeviceProp p;
  GPU_CHECK(gpuGetDeviceProperties(&p, dev));
  DeviceInfo d{};
  std::snprintf(d.name, sizeof(d.name), "%s", p.name);
  d.sm_count = p.multiProcessorCount;
  d.warp_size = p.warpSize;
  d.smem_per_block = p.sharedMemPerBlock;
  d.regs_per_block = p.regsPerBlock;
  int mem_khz = 0, bus_bits = 0, clk_khz = 0;
  GPU_CHECK(gpuDeviceGetAttribute(&mem_khz, gpuAttrMemClock, dev));
  GPU_CHECK(gpuDeviceGetAttribute(&bus_bits, gpuAttrBusWidth, dev));
  GPU_CHECK(gpuDeviceGetAttribute(&clk_khz, gpuAttrClock, dev));
  // x2 for double data rate. Correct for GDDR6 (T4) and HBM; some drivers report odd clocks,
  // so treat this as a sanity anchor and compare against the vendor spec sheet.
  d.peak_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;
  d.clock_mhz = clk_khz / 1000;
  return d;
}

inline void print_device(const DeviceInfo& d) {
  // On AMD the reported memory clock follows a different convention (V710 GDDR6 gives 56 GB/s here vs
  // a 448 GB/s spec), and on RDNA multiProcessorCount counts dual-CU WGPs (27 on V710, which has 54 CUs).
  std::printf("backend=%s device=\"%s\" SMs/CUs=%d warp=%d clock=%dMHz peak_dram(clock-derived%s)=%.0fGB/s "
              "smem/block=%zuKB regs/block=%d\n",
              GPU_BACKEND, d.name, d.sm_count, d.warp_size, d.clock_mhz,
              GPU_BACKEND[0] == 'H' ? ", unreliable on AMD" : "", d.peak_gbps, d.smem_per_block / 1024,
              d.regs_per_block);
}
