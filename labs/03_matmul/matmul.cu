// Lab 03 - the GEMM optimization ladder. C = A * B, row-major, A: MxK, B: KxN, C: MxN.
//
// GEMM is THE kernel of deep learning (linear layers, attention, convolutions lowered to GEMM).
// It is compute-bound when done right: 2*M*N*K flops over (M*K + K*N + M*N) elements, so arithmetic
// intensity grows with size. Every rung below raises data reuse at one more level of the memory
// hierarchy (DRAM -> L2 -> shared memory/LDS -> registers -> tensor cores). The ladder follows
// Simon Boehm's well-known "How to Optimize a CUDA Matmul Kernel" (siboehm.com) and CUTLASS's
// hierarchy (block tile -> warp tile -> thread/MMA tile).
//
//   k1_naive          one thread per C element; threadIdx.x walks ROWS -> a warp reads 32 different
//                     rows of A (uncoalesced) and writes C with a stride of N floats.
//   k2_coalesced      threadIdx.x walks COLUMNS -> B loads and C stores are coalesced.
//   k3_smem_tiled     32x32 tiles of A and B staged in shared memory; each element loaded from DRAM
//                     is reused 32 times from on-chip memory.
//   k4_1d_blocktile   each thread computes 8 outputs of a column: the B value sits in a register and
//                     is reused 8 times -> fewer shared-memory loads per FMA.
//   k5_2d_blocktile   each thread computes an 8x8 outer product: 16 smem loads feed 64 FMAs.
//   k6_vectorized     k5 plus 16-byte (float4) global loads/stores and A stored transposed in smem
//                     so the inner loop can also use vector loads.
//   blas_sgemm        cuBLAS / hipBLAS: the vendor ceiling for FP32.
//   k7_wmma_fp16      FP16 inputs, FP32 accumulate, on Tensor Cores via the WMMA API (CUDA only;
//                     the AMD equivalent is rocWMMA or __builtin_amdgcn_mfma_* intrinsics).
//   blas_hgemm        cuBLAS FP16 tensor-core GEMM: the FP16 ceiling.
//
// Build:  nvcc  -O3 -std=c++17 -arch=sm_75 -lineinfo matmul.cu -lcublas -o matmul
//         hipcc -O3 -std=c++17 --offload-arch=gfx1101 -x hip matmul.cu -lhipblas -o matmul
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "../common/bench.h"

#if defined(__HIPCC__)
  #include <hipblas/hipblas.h>
#else
  #include <cublas_v2.h>
  #include <cuda_fp16.h>
  #include <mma.h>
  #define HAVE_WMMA 1
#endif

// ------------------------------------------------------------------------------------------------
__global__ void k1_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;  // consecutive threads -> consecutive ROWS (bad)
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

__global__ void k2_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;  // consecutive threads -> consecutive COLUMNS
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

template <int T>
__global__ void k3_smem_tiled(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[T][T];
  __shared__ float Bs[T][T];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[ty][tx] = A[row * K + k0 + tx];   // coalesced: a warp reads 32 consecutive floats of a row
    Bs[ty][tx] = B[(k0 + ty) * N + col];
    __syncthreads();                      // tile fully loaded before anyone reads it
#pragma unroll
    for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];  // As: broadcast, Bs: conflict-free
    __syncthreads();                      // everyone done reading before the next tile overwrites it
  }
  C[row * N + col] = acc;
}

template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__((BM * BN) / TM) k4_1d_blocktile(int M, int N, int K, const float* A,
                                                                   const float* B, float* C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int innerColA = threadIdx.x % BK, innerRowA = threadIdx.x / BK;
  const int innerColB = threadIdx.x % BN, innerRowB = threadIdx.x / BN;
  float acc[TM] = {0.f};
  for (int bk = 0; bk < K; bk += BK) {
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int d = 0; d < BK; ++d) {
      const float b = Bs[d * BN + threadCol];  // loaded once, reused TM times
#pragma unroll
      for (int r = 0; r < TM; ++r) acc[r] += As[(threadRow * TM + r) * BK + d] * b;
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < TM; ++r) C[(threadRow * TM + r) * N + threadCol] = acc[r];
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN)) k5_2d_blocktile(int M, int N, int K, const float* A,
                                                                          const float* B, float* C) {
  constexpr int kThreads = (BM * BN) / (TM * TN);
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
  constexpr int strideA = kThreads / BK;
  const int innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
  constexpr int strideB = kThreads / BN;
  float acc[TM * TN] = {0.f};
  float regM[TM], regN[TN];
  for (int bk = 0; bk < K; bk += BK) {
#pragma unroll
    for (int off = 0; off < BM; off += strideA) As[(innerRowA + off) * BK + innerColA] = A[(innerRowA + off) * K + innerColA];
#pragma unroll
    for (int off = 0; off < BK; off += strideB) Bs[(innerRowB + off) * BN + innerColB] = B[(innerRowB + off) * N + innerColB];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int d = 0; d < BK; ++d) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + d];
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[d * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];  // 64 FMAs per 16 smem loads
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) C[(threadRow * TM + i) * N + threadCol * TN + j] = acc[i * TN + j];
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN)) k6_vectorized(int M, int N, int K, const float* A,
                                                                        const float* B, float* C) {
  __shared__ float As[BK * BM];  // transposed: As[k][m]
  __shared__ float Bs[BK * BN];
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int innerRowA = threadIdx.x / (BK / 4), innerColA = threadIdx.x % (BK / 4);
  const int innerRowB = threadIdx.x / (BN / 4), innerColB = threadIdx.x % (BN / 4);
  float acc[TM * TN] = {0.f};
  float regM[TM], regN[TN];
  for (int bk = 0; bk < K; bk += BK) {
    const float4 a4 = reinterpret_cast<const float4*>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = a4.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = a4.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = a4.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = a4.w;
    reinterpret_cast<float4*>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<const float4*>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int d = 0; d < BK; ++d) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[d * BM + threadRow * TM + i];  // contiguous -> LDS.128
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[d * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4 v = make_float4(acc[i * TN + j], acc[i * TN + j + 1], acc[i * TN + j + 2], acc[i * TN + j + 3]);
      reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j])[0] = v;
    }
}

#ifdef HAVE_WMMA
// Tensor Cores: one warp issues a 16x16x16 matrix-multiply-accumulate as a single cooperative
// operation (HMMA instructions on Turing). Block = 4 warps (2x2); each warp owns a WM x WN tile made
// of FM x FN fragments; block tile = 2*WM x 2*WN; K advances BK at a time through shared memory.
template <int FM, int FN, int BK>
__global__ void __launch_bounds__(128) k7_wmma_fp16(int M, int N, int K, const half* A, const half* B, float* C) {
  using namespace nvcuda;
  constexpr int WM = FM * 16, WN = FN * 16, BM = 2 * WM, BN = 2 * WN;
  constexpr int PAD = 8;  // shifts each smem row by 16 bytes -> fewer bank conflicts on fragment loads
  __shared__ __align__(32) half As[BM][BK + PAD];
  __shared__ __align__(32) half Bs[BK][BN + PAD];
  const int warpId = threadIdx.x / 32;
  const int warpRow = warpId / 2, warpCol = warpId % 2;
  const int rowBase = blockIdx.y * BM, colBase = blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  for (int k0 = 0; k0 < K; k0 += BK) {
    // 16-byte vector copies global -> shared (8 halves each)
    for (int idx = threadIdx.x; idx < BM * BK / 8; idx += blockDim.x) {
      const int r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(&As[r][c]) = *reinterpret_cast<const uint4*>(&A[(size_t)(rowBase + r) * K + k0 + c]);
    }
    for (int idx = threadIdx.x; idx < BK * BN / 8; idx += blockDim.x) {
      const int r = idx / (BN / 8), c = (idx % (BN / 8)) * 8;
      *reinterpret_cast<uint4*>(&Bs[r][c]) = *reinterpret_cast<const uint4*>(&B[(size_t)(k0 + r) * N + colBase + c]);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[FM];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(a[i], &As[warpRow * WM + i * 16][kk], BK + PAD);
#pragma unroll
      for (int j = 0; j < FN; ++j) wmma::load_matrix_sync(b[j], &Bs[kk][warpCol * WN + j * 16], BN + PAD);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
      wmma::store_matrix_sync(&C[(size_t)(rowBase + warpRow * WM + i * 16) * N + colBase + warpCol * WN + j * 16],
                              acc[i][j], N, wmma::mem_row_major);
}

__global__ void f32_to_f16(const float* in, half* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}
#endif

// ------------------------------------------------------------------------------------------------
// BLAS libraries are column-major. A row-major MxN matrix is the same bytes as a column-major NxM
// matrix (its transpose), so row-major C = A*B is computed as column-major C^T = B^T * A^T.
#if defined(__HIPCC__)
using blasHandle = hipblasHandle_t;
static void blas_create(blasHandle* h) { hipblasCreate(h); }
static void blas_destroy(blasHandle h) { hipblasDestroy(h); }
static void blas_sgemm(blasHandle h, int M, int N, int K, const float* A, const float* B, float* C) {
  const float alpha = 1.f, beta = 0.f;
  hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
}
#else
using blasHandle = cublasHandle_t;
static void blas_create(blasHandle* h) { cublasCreate(h); }
static void blas_destroy(blasHandle h) { cublasDestroy(h); }
static void blas_sgemm(blasHandle h, int M, int N, int K, const float* A, const float* B, float* C) {
  const float alpha = 1.f, beta = 0.f;
  cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
}
static void blas_hgemm(blasHandle h, int M, int N, int K, const half* A, const half* B, float* C) {
  const float alpha = 1.f, beta = 0.f;
  cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta, C,
               CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}
#endif

static double max_rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
  double max_ref = 0, max_diff = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    max_ref = std::fmax(max_ref, std::fabs(ref[i]));
    max_diff = std::fmax(max_diff, std::fabs((double)got[i] - ref[i]));
  }
  return max_diff / std::fmax(max_ref, 1e-30);
}

int main(int argc, char** argv) {
  DeviceInfo dev = query_device();
  print_device(dev);
  const int S = argc > 1 ? std::atoi(argv[1]) : 4096;  // square size; must be a multiple of 128
  const int M = S, N = S, K = S;
  if (S % 128 != 0) {
    std::fprintf(stderr, "size must be a multiple of 128\n");
    return 1;
  }
  const size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
  std::vector<float> hA(nA), hB(nB), hC(nC), ref(nC);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (auto& v : hA) v = dist(rng);
  for (auto& v : hB) v = dist(rng);

  float *A, *B, *C;
  GPU_CHECK(gpuMalloc(&A, nA * 4));
  GPU_CHECK(gpuMalloc(&B, nB * 4));
  GPU_CHECK(gpuMalloc(&C, nC * 4));
  GPU_CHECK(gpuMemcpy(A, hA.data(), nA * 4, gpuMemcpyHostToDevice));
  GPU_CHECK(gpuMemcpy(B, hB.data(), nB * 4, gpuMemcpyHostToDevice));

  blasHandle h;
  blas_create(&h);
  const double flops = 2.0 * M * N * K;
  const double min_bytes = 4.0 * (nA + nB + nC);
  std::printf("\n[lab03] M=N=K=%d  (%.1f GFLOP per GEMM)\n", S, flops / 1e9);

  // Reference: vendor BLAS, spot-checked against a double-precision CPU dot product.
  blas_sgemm(h, M, N, K, A, B, C);
  GPU_CHECK(gpuDeviceSynchronize());
  GPU_CHECK(gpuMemcpy(ref.data(), C, nC * 4, gpuMemcpyDeviceToHost));
  double cpu_err = 0;
  for (int t = 0; t < 64; ++t) {
    const int i = (t * 977) % M, j = (t * 1531) % N;
    double s = 0;
    for (int k = 0; k < K; ++k) s += (double)hA[(size_t)i * K + k] * hB[(size_t)k * N + j];
    cpu_err = std::fmax(cpu_err, std::fabs(s - ref[(size_t)i * N + j]));
  }
  std::printf("  blas vs CPU (64 sampled entries): max abs err %.2e\n", cpu_err);

  auto run = [&](const char* name, auto launch, int iters, double tol) {
    GPU_CHECK(gpuMemset(C, 0, nC * 4));
    float ms = time_median_ms(launch, 1, iters, false);
    GPU_CHECK_LAUNCH();
    GPU_CHECK(gpuMemcpy(hC.data(), C, nC * 4, gpuMemcpyDeviceToHost));
    double err = max_rel_err(hC, ref);
    emit_result("matmul", name, dev, ms, flops / (ms * 1e-3) / 1e9, min_bytes / (ms * 1e-3) / 1e9, err, err < tol,
                "\"size\":" + std::to_string(S));
  };
  const double tol32 = 1e-4;  // relative to max|C|; reordering FP32 sums changes the last bits only
  const int slow_iters = S >= 4096 ? 3 : 10;

  run("k1_naive", [&] { k1_naive<<<dim3(M / 32, N / 32), dim3(32, 32)>>>(M, N, K, A, B, C); }, slow_iters, tol32);
  run("k2_coalesced", [&] { k2_coalesced<<<dim3(N / 32, M / 32), dim3(32, 32)>>>(M, N, K, A, B, C); }, slow_iters, tol32);
  run("k3_smem_tiled", [&] { k3_smem_tiled<32><<<dim3(N / 32, M / 32), dim3(32, 32)>>>(M, N, K, A, B, C); }, 10, tol32);
  run("k4_1d_blocktile", [&] { k4_1d_blocktile<64, 64, 8, 8><<<dim3(N / 64, M / 64), 512>>>(M, N, K, A, B, C); }, 10, tol32);
  run("k5_2d_blocktile", [&] { k5_2d_blocktile<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, A, B, C); }, 10, tol32);
  run("k6_vectorized", [&] { k6_vectorized<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, A, B, C); }, 10, tol32);
  run("blas_sgemm", [&] { blas_sgemm(h, M, N, K, A, B, C); }, 10, tol32);

#ifdef HAVE_WMMA
  // FP16 inputs lose precision (11-bit mantissa), so the FP16 runs are compared with the FP16 BLAS
  // result, and that one is compared with the FP32 reference at a loose tolerance.
  half *Ah, *Bh;
  GPU_CHECK(gpuMalloc(&Ah, nA * 2));
  GPU_CHECK(gpuMalloc(&Bh, nB * 2));
  f32_to_f16<<<(int)((nA + 255) / 256), 256>>>(A, Ah, nA);
  f32_to_f16<<<(int)((nB + 255) / 256), 256>>>(B, Bh, nB);
  GPU_CHECK_LAUNCH();
  run("blas_hgemm_fp16_tc", [&] { blas_hgemm(h, M, N, K, Ah, Bh, C); }, 20, 5e-3);
  GPU_CHECK(gpuMemcpy(ref.data(), C, nC * 4, gpuMemcpyDeviceToHost));
  run("k7_wmma_fp16_64x64", [&] { k7_wmma_fp16<2, 2, 32><<<dim3(N / 64, M / 64), 128>>>(M, N, K, Ah, Bh, C); }, 20, 1e-4);
  run("k7_wmma_fp16_128x128", [&] { k7_wmma_fp16<4, 4, 32><<<dim3(N / 128, M / 128), 128>>>(M, N, K, Ah, Bh, C); }, 20, 1e-4);
  GPU_CHECK(gpuFree(Ah));
  GPU_CHECK(gpuFree(Bh));
#else
  std::printf("  (FP16 matrix-core variants skipped on HIP: see docs for rocWMMA / MFMA)\n");
#endif

  blas_destroy(h);
  GPU_CHECK(gpuFree(A));
  GPU_CHECK(gpuFree(B));
  GPU_CHECK(gpuFree(C));
  return 0;
}
