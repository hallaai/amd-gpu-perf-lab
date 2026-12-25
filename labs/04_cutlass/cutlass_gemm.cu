// Lab 04 - the same FP16 GEMM through CUTLASS, NVIDIA's open-source C++ template library.
//
// Why it exists: cuBLAS is a closed binary; CUTLASS exposes the same building blocks (block tile,
// warp tile, MMA instruction shape, pipeline stages, epilogue) as C++ templates, so you can build a
// GEMM with a custom fused epilogue (bias + activation, quantization, ...) and still get near-cuBLAS
// speed. FlashAttention-2/3 and many vLLM kernels are built on CUTLASS / CuTe.
// AMD's counterpart is Composable Kernel (CK): the same idea (tile templates over MFMA/WMMA).
//
// This uses the CUTLASS 2.x "device::Gemm" API, which still targets Turing (Sm75). Hopper/Blackwell
// code uses the CUTLASS 3.x CollectiveBuilder + CuTe layouts instead.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_75 -I$CUTLASS_DIR/include cutlass_gemm.cu -lcublas -o cutlass_gemm
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cmath>
#include <random>
#include <vector>

#include "../common/bench.h"
#include "cutlass/gemm/device/gemm.h"

using ElementIn = cutlass::half_t;
using ElementAcc = float;
using RowMajor = cutlass::layout::RowMajor;

// Tile shapes are the knobs: threadblock tile (work per block), warp tile (work per warp) and the
// tensor-core instruction shape (16x8x8 HMMA on Turing). Two pipeline stages = double buffering.
using Gemm = cutlass::gemm::device::Gemm<
    ElementIn, RowMajor,                    // A
    ElementIn, RowMajor,                    // B
    ElementAcc, RowMajor,                   // C / D
    ElementAcc,                             // accumulator
    cutlass::arch::OpClassTensorOp,         // use tensor cores
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 128, 32>, // threadblock tile
    cutlass::gemm::GemmShape<64, 64, 32>,   // warp tile
    cutlass::gemm::GemmShape<16, 8, 8>,     // MMA instruction
    cutlass::epilogue::thread::LinearCombination<ElementAcc, 4, ElementAcc, ElementAcc>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2>;                                     // pipeline stages

__global__ void fill_half(cutlass::half_t* p, size_t n, unsigned seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned h = (unsigned)i * 2654435761u + seed;
    h ^= h >> 13;
    p[i] = cutlass::half_t(((h % 2001) / 1000.0f) - 1.0f);
  }
}

int main(int argc, char** argv) {
  DeviceInfo dev = query_device();
  print_device(dev);
  const int S = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int M = S, N = S, K = S;
  const size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
  cutlass::half_t *A, *B;
  float *C, *Cref;
  GPU_CHECK(gpuMalloc(&A, nA * 2));
  GPU_CHECK(gpuMalloc(&B, nB * 2));
  GPU_CHECK(gpuMalloc(&C, nC * 4));
  GPU_CHECK(gpuMalloc(&Cref, nC * 4));
  fill_half<<<(int)((nA + 255) / 256), 256>>>(A, nA, 1u);
  fill_half<<<(int)((nB + 255) / 256), 256>>>(B, nB, 2u);
  GPU_CHECK_LAUNCH();

  Gemm gemm;
  Gemm::Arguments args({M, N, K}, {A, K}, {B, N}, {C, N}, {C, N}, {1.0f, 0.0f});
  if (gemm.can_implement(args) != cutlass::Status::kSuccess || gemm.initialize(args) != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "CUTLASS cannot run this problem\n");
    return 1;
  }

  cublasHandle_t h;
  cublasCreate(&h);
  const float alpha = 1.f, beta = 0.f;
  auto cublas = [&] {
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta, Cref,
                 CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  };
  const double flops = 2.0 * M * N * K;
  std::printf("\n[lab04] CUTLASS FP16 tensor-core GEMM, M=N=K=%d\n", S);
  float ms_ref = time_median_ms(cublas, 2, 20, false);
  float ms = time_median_ms([&] { gemm(); }, 2, 20, false);
  GPU_CHECK(gpuDeviceSynchronize());

  std::vector<float> hc(nC), hr(nC);
  GPU_CHECK(gpuMemcpy(hc.data(), C, nC * 4, gpuMemcpyDeviceToHost));
  GPU_CHECK(gpuMemcpy(hr.data(), Cref, nC * 4, gpuMemcpyDeviceToHost));
  double max_ref = 0, max_diff = 0;
  for (size_t i = 0; i < nC; ++i) {
    max_ref = std::fmax(max_ref, std::fabs(hr[i]));
    max_diff = std::fmax(max_diff, std::fabs((double)hc[i] - hr[i]));
  }
  const double err = max_diff / std::fmax(max_ref, 1e-30);
  emit_result("matmul", "cublas_hgemm_fp16_tc", dev, ms_ref, flops / (ms_ref * 1e-3) / 1e9, 0, 0, true,
              "\"size\":" + std::to_string(S));
  emit_result("matmul", "cutlass_fp16_tc_128x128x32", dev, ms, flops / (ms * 1e-3) / 1e9, 0, err, err < 1e-4,
              "\"size\":" + std::to_string(S));
  cublasDestroy(h);
  return 0;
}
