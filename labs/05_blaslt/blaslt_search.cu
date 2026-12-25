// Lab 05 - inside a BLAS library: cuBLASLt / hipBLASLt algorithm search.
//
// cuBLAS hides a catalogue of GEMM kernels (tile sizes, split-K, stages, swizzles) behind one call
// and picks one with a heuristic. Its "Lt" (lightweight) API exposes the choice: ask the heuristic
// for its top-N candidate algorithms for YOUR shape, time each, keep the fastest. That is what
// PyTorch TunableOp, hipBLASLt offline tuning and vLLM's GEMM tuning scripts automate.
// hipBLASLt is AMD's twin with the same API shape (hipblasLt* instead of cublasLt*).
//
// Output per shape: number of candidates, heuristic's first choice, best measured, worst measured.
//
// Build:  nvcc  -O3 -std=c++17 -arch=sm_75 blaslt_search.cu -lcublasLt -o blaslt_search
//         hipcc -O3 -std=c++17 --offload-arch=gfx1101 -x hip blaslt_search.cu -lhipblaslt -o blaslt_search
#include <string>
#include <vector>

#include "../common/bench.h"

#if defined(__HIPCC__)
  #include <hip/hip_fp16.h>
  #include <hipblaslt/hipblaslt.h>
  #define LT(x) hipblasLt##x
  using ltHandle = hipblasLtHandle_t;
  using ltOpDesc = hipblasLtMatmulDesc_t;
  using ltLayout = hipblasLtMatrixLayout_t;
  using ltPref = hipblasLtMatmulPreference_t;
  using ltHeur = hipblasLtMatmulHeuristicResult_t;
  using ltOp = hipblasOperation_t;
  #define LT_OP_N HIPBLAS_OP_N
  #define LT_COMPUTE_32F HIPBLAS_COMPUTE_32F
  #define LT_R_32F HIP_R_32F
  #define LT_R_16F HIP_R_16F
  #define LT_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
  #define LT_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
  #define LT_WS HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
  #define LT_OK HIPBLAS_STATUS_SUCCESS
#else
  #include <cublasLt.h>
  #include <cuda_fp16.h>
  #define LT(x) cublasLt##x
  using ltHandle = cublasLtHandle_t;
  using ltOpDesc = cublasLtMatmulDesc_t;
  using ltLayout = cublasLtMatrixLayout_t;
  using ltPref = cublasLtMatmulPreference_t;
  using ltHeur = cublasLtMatmulHeuristicResult_t;
  using ltOp = cublasOperation_t;
  #define LT_OP_N CUBLAS_OP_N
  #define LT_COMPUTE_32F CUBLAS_COMPUTE_32F
  #define LT_R_32F CUDA_R_32F
  #define LT_R_16F CUDA_R_16F
  #define LT_TRANSA CUBLASLT_MATMUL_DESC_TRANSA
  #define LT_TRANSB CUBLASLT_MATMUL_DESC_TRANSB
  #define LT_WS CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
  #define LT_OK CUBLAS_STATUS_SUCCESS
#endif

#define LT_CHECK(call)                                                                 \
  do {                                                                                 \
    auto st_ = (call);                                                                 \
    if (st_ != LT_OK) {                                                                \
      std::fprintf(stderr, "%s:%d %s failed with status %d\n", __FILE__, __LINE__, #call, (int)st_); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

__global__ void fill(__half* p, size_t n, unsigned seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned h = (unsigned)i * 2654435761u + seed;
    h ^= h >> 13;
    p[i] = __float2half(((h % 2001) / 1000.0f) - 1.0f);
  }
}

static void search(ltHandle lt, const DeviceInfo& dev, int M, int N, int K, void* ws, size_t ws_bytes) {
  __half *A, *B, *C;
  GPU_CHECK(gpuMalloc(&A, (size_t)M * K * 2));
  GPU_CHECK(gpuMalloc(&B, (size_t)K * N * 2));
  GPU_CHECK(gpuMalloc(&C, (size_t)M * N * 2));
  fill<<<(int)(((size_t)M * K + 255) / 256), 256>>>(A, (size_t)M * K, 1u);
  fill<<<(int)(((size_t)K * N + 255) / 256), 256>>>(B, (size_t)K * N, 2u);
  GPU_CHECK_LAUNCH();

  // Row-major C(MxN) = A(MxK) B(KxN)  ==  column-major C^T(NxM) = B^T(NxK) A^T(KxM).
  ltOpDesc op;
  LT_CHECK(LT(MatmulDescCreate)(&op, LT_COMPUTE_32F, LT_R_32F));
  ltOp nt = LT_OP_N;
  LT_CHECK(LT(MatmulDescSetAttribute)(op, LT_TRANSA, &nt, sizeof(nt)));
  LT_CHECK(LT(MatmulDescSetAttribute)(op, LT_TRANSB, &nt, sizeof(nt)));
  ltLayout la, lb, lc;
  LT_CHECK(LT(MatrixLayoutCreate)(&la, LT_R_16F, N, K, N));  // first operand: B^T
  LT_CHECK(LT(MatrixLayoutCreate)(&lb, LT_R_16F, K, M, K));  // second operand: A^T
  LT_CHECK(LT(MatrixLayoutCreate)(&lc, LT_R_16F, N, M, N));
  ltPref pref;
  LT_CHECK(LT(MatmulPreferenceCreate)(&pref));
  LT_CHECK(LT(MatmulPreferenceSetAttribute)(pref, LT_WS, &ws_bytes, sizeof(ws_bytes)));

  constexpr int kMax = 32;
  ltHeur heur[kMax];
  int found = 0;
  auto st = LT(MatmulAlgoGetHeuristic)(lt, op, la, lb, lc, lc, pref, kMax, heur, &found);
  const double flops = 2.0 * M * N * K;
  char shape[64];
  std::snprintf(shape, sizeof(shape), "%dx%dx%d", M, N, K);
  if (st != LT_OK || found == 0) {
    std::printf("  %-18s no algorithm returned (status %d)\n", shape, (int)st);
  } else {
    const float alpha = 1.f, beta = 0.f;
    std::vector<float> ms(found, -1.f);
    for (int i = 0; i < found; ++i) {
      auto run = [&] {
        LT_CHECK(LT(Matmul)(lt, op, &alpha, B, la, A, lb, &beta, C, lc, C, lc, &heur[i].algo, ws, ws_bytes, 0));
      };
      ms[i] = time_median_ms(run, 2, 10, true);  // flush caches: small GEMMs would otherwise run from LLC
    }
    int best = 0, worst = 0;
    for (int i = 1; i < found; ++i) {
      if (ms[i] < ms[best]) best = i;
      if (ms[i] > ms[worst]) worst = i;
    }
    std::printf("  %-18s candidates=%2d  heuristic#0 %.3f ms (%.1f TFLOP/s)  best #%d %.3f ms (%.1f)  worst %.3f ms\n",
                shape, found, ms[0], flops / (ms[0] * 1e-3) / 1e12, best, ms[best], flops / (ms[best] * 1e-3) / 1e12,
                ms[worst]);
    std::string extra = "\"shape\":\"" + std::string(shape) + "\",\"candidates\":" + std::to_string(found) +
                        ",\"heuristic0_ms\":" + std::to_string(ms[0]) + ",\"best_index\":" + std::to_string(best) +
                        ",\"worst_ms\":" + std::to_string(ms[worst]);
    emit_result("blaslt_search", shape, dev, ms[best], flops / (ms[best] * 1e-3) / 1e9, 0, 0, true, extra);
  }
  LT(MatmulPreferenceDestroy)(pref);
  LT(MatrixLayoutDestroy)(la);
  LT(MatrixLayoutDestroy)(lb);
  LT(MatrixLayoutDestroy)(lc);
  LT(MatmulDescDestroy)(op);
  GPU_CHECK(gpuFree(A));
  GPU_CHECK(gpuFree(B));
  GPU_CHECK(gpuFree(C));
}

int main() {
  DeviceInfo dev = query_device();
  print_device(dev);
  ltHandle lt;
  LT_CHECK(LT(Create)(&lt));
  const size_t ws_bytes = 32u << 20;
  void* ws;
  GPU_CHECK(gpuMalloc(&ws, ws_bytes));
  std::printf("\n[lab05] %sBLASLt algorithm search, FP16 in/out, FP32 accumulate\n", GPU_BACKEND[0] == 'H' ? "hip" : "cu");
  const int shapes[][3] = {{4096, 4096, 4096}, {1, 4096, 4096}, {16, 4096, 4096}, {4095, 4095, 4095}, {256, 256, 65536}};
  for (const auto& s : shapes) search(lt, dev, s[0], s[1], s[2], ws, ws_bytes);
  GPU_CHECK(gpuFree(ws));
  LT(Destroy)(lt);
  return 0;
}
