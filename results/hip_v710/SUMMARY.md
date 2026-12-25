# Results: hip_v710

## C++ labs

### bandwidth

| variant | build | ms | gflops | gbps | peak_gbps | max_err | ok | bytes |
|---|---|---|---|---|---|---|---|---|
| copy_naive | default | 1.440 | 0.000 | 373 | 56.000 | 0.000 | True | 536870912 |
| copy_grid_stride | default | 2.083 | 0.000 | 258 | 56.000 | 0.000 | True | 536870912 |
| copy_float4 | default | 1.532 | 0.000 | 351 | 56.000 | 0.000 | True | 536870912 |
| copy_uncoalesced | default | 5.604 | 0.000 | 95.800 | 56.000 | 0.000 | True | 536870912 |
| vadd_float4 | default | 2.343 | 0.000 | 344 | 56.000 | 0.000 | True | 805306368 |

### blaslt_search

| variant | build | ms | gflops | gbps | peak_gbps | max_err | ok | shape | candidates | heuristic0_ms | best_index | worst_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4096x4096x4096 | default | 3.871 | 35,503 | 0.000 | 56.000 | 0.000 | True | 4096x4096x4096 | 32 | 3.871 | 0 | 13.435 |
| 1x4096x4096 | default | 0.107 | 314 | 0.000 | 56.000 | 0.000 | True | 1x4096x4096 | 32 | 0.124 | 29 | 0.255 |
| 16x4096x4096 | default | 0.107 | 5,029 | 0.000 | 56.000 | 0.000 | True | 16x4096x4096 | 32 | 0.111 | 3 | 0.251 |
| 4095x4095x4095 | default | 4.080 | 33,661 | 0.000 | 56.000 | 0.000 | True | 4095x4095x4095 | 32 | 4.080 | 0 | 16.119 |
| 256x256x65536 | default | 0.338 | 25,420 | 0.000 | 56.000 | 0.000 | True | 256x256x65536 | 32 | 0.968 | 25 | 1.427 |

### matmul

| variant | build | ms | gflops | gbps | peak_gbps | max_err | ok | size |
|---|---|---|---|---|---|---|---|---|
| k1_naive | default | 302 | 455 | 0.670 | 56.000 | 0.000 | True | 4096 |
| k2_coalesced | default | 348 | 395 | 0.580 | 56.000 | 0.000 | True | 4096 |
| k3_smem_tiled | default | 76.329 | 1,801 | 2.640 | 56.000 | 0.000 | True | 4096 |
| k4_1d_blocktile | default | 40.099 | 3,428 | 5.020 | 56.000 | 0.000 | True | 4096 |
| k5_2d_blocktile | default | 19.526 | 7,039 | 10.310 | 56.000 | 0.000 | True | 4096 |
| k6_vectorized | default | 14.544 | 9,450 | 13.840 | 56.000 | 0.000 | True | 4096 |
| blas_sgemm | default | 17.748 | 7,744 | 11.340 | 56.000 | 0.000 | True | 4096 |

### reduction

| variant | build | ms | gflops | gbps | peak_gbps | max_err | ok | n |
|---|---|---|---|---|---|---|---|---|
| atomic_naive(n/16) | default | 0.191 | 21.900 | 87.620 | 56.000 | 0.012 | True | 4194304 |
| smem_tree | default | 1.198 | 56.020 | 224 | 56.000 | 0.028 | True | 67108864 |
| warp_shuffle | default | 0.779 | 86.150 | 345 | 56.000 | 0.000 | True | 67108864 |
| warp_shuffle_f4 | default | 0.724 | 92.670 | 371 | 56.000 | 0.003 | True | 67108864 |
| hipcub_DeviceReduce | default | 0.701 | 95.680 | 383 | 56.000 | 0.000 | True | 67108864 |
| atomic_naive(n/16) | wave64 | 0.175 | 23.940 | 95.760 | 56.000 | 0.002 | True | 4194304 |
| smem_tree | wave64 | 0.699 | 95.960 | 384 | 56.000 | 0.017 | True | 67108864 |
| warp_shuffle | wave64 | 0.732 | 91.730 | 367 | 56.000 | 0.000 | True | 67108864 |
| warp_shuffle_f4 | wave64 | 0.724 | 92.680 | 371 | 56.000 | 0.003 | True | 67108864 |
| hipcub_DeviceReduce | wave64 | 0.723 | 92.780 | 371 | 56.000 | 7,937 | False | 67108864 |

### wavefront

| variant | build | warp_size | ballot_full_ok | ballot_32bit_ok | sum_hardcoded64_ok | sum_generic_ok | ms | gflops | gbps | peak_gbps | max_err | ok | block |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| correctness | default | 32 | True | True | False | True |  |  |  |  |  |  |  |
| copy_block32_wave32 | default | 32 |  |  |  |  | 1.451 | 0.000 | 370 | 56.000 | 0.000 | True | 32 |
| copy_block64_wave32 | default | 32 |  |  |  |  | 1.446 | 0.000 | 371 | 56.000 | 0.000 | True | 64 |
| copy_block256_wave32 | default | 32 |  |  |  |  | 1.434 | 0.000 | 374 | 56.000 | 0.000 | True | 256 |
| correctness | wave64 | 64 | True | False | True | True |  |  |  |  |  |  |  |
| copy_block32_wave64 | wave64 | 64 |  |  |  |  | 1.450 | 0.000 | 370 | 56.000 | 0.000 | True | 32 |
| copy_block64_wave64 | wave64 | 64 |  |  |  |  | 1.483 | 0.000 | 362 | 56.000 | 0.000 | True | 64 |
| copy_block256_wave64 | wave64 | 64 |  |  |  |  | 1.477 | 0.000 | 364 | 56.000 | 0.000 | True | 256 |

## e01_profile_mlp

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### cases

| case | ms | tflops | pct_peak | peak_mem_mb |
|---|---|---|---|---|
| forward fp32 | 1.410 | 3.047 | 11.019 | 171 |
| forward fp16 autocast | 0.758 | 5.670 | 10.308 | 203 |
| train step fp32 | 3.753 | 3.433 | 12.417 | 340 |
| train step fp16 autocast | 2.917 | 4.418 | 8.033 | 407 |

### batch_sweep

| ms | tflops | pct_peak | peak_mem_mb | batch | flop_per_byte | gbps |
|---|---|---|---|---|---|---|
| 0.729 | 0.092 | 0.167 | 370 | 1 | 1.000 | 92.074 |
| 0.737 | 0.728 | 1.324 | 370 | 8 | 7.977 | 91.313 |
| 0.753 | 5.706 | 10.374 | 372 | 64 | 62.534 | 91.244 |
| 1.521 | 22.595 | 41.082 | 387 | 512 | 431 | 52.405 |
| 12.156 | 22.612 | 41.113 | 504 | 4096 | 1,638 | 13.801 |

## e02_faster_kernel_ladder

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

| step | variant | ms_events | ms_timer | allclose | tflops | gbps |
|---|---|---|---|---|---|---|
| 1 fused op | attention textbook | 6.563 | 6.612 | None |  |  |
| 1 fused op | F.scaled_dot_product_attention | 15.461 | 15.515 | True |  |  |
| 1 fused op | SDPA + TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 | 0.651 | None | None |  |  |
| 2 autotune | conv3x3 cudnn.benchmark=False | 0.214 | 0.231 | True |  |  |
| 2 autotune | conv3x3 cudnn.benchmark=True | 0.218 | 0.233 | True |  |  |
| 3 precision | matmul fp32 | 17.694 | 17.466 | True | 7.768 |  |
| 3 precision | matmul fp32 allow_tf32=True | 18.031 | 17.391 | True | 7.622 |  |
| 3 precision | matmul fp16 | 3.908 | 3.814 | True | 35.166 |  |
| 4 torch.compile | block eager | 2.269 | 2.598 | None |  |  |
| 4 torch.compile | block torch.compile | 2.245 | 2.429 | True |  |  |
| 5 Triton | rmsnorm eager torch | 4.006 | 4.008 | None |  | 33.500 |
| 5 Triton | rmsnorm Triton | 0.394 | 0.392 | True |  | 341 |
| 6 C++ ext | rmsnorm CUDA/HIP C++ extension | 0.491 | 0.498 | True |  | 273 |
| 5 Triton | F.rms_norm (built-in) | 0.408 | 0.401 | True |  | 329 |

- SDPA + TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 — kernels: `attn_fwd.kd, void at::native::vectorized_elementwise_kernel<4, at::native`

## e03_fusion

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

| variant | ms | useful_gbps | pct_peak_bw |
|---|---|---|---|
| eager torch (3 kernels) | 5.428 | 148 | 33.114 |
| Triton fused (hand-written) | 2.343 | 344 | 76.734 |
| torch.compile (generated Triton) | 2.291 | 352 | 78.474 |
| add (Triton, tutorial example) | 2.341 |  |  |

- eager torch (3 kernels) — kernels: `3`
- eager torch (3 kernels) — kernel_names: `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>) [clone .kd], void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> >, std::array<char*, 2ul> >(int, at::native::AUnaryFunctor<float, f`
- Triton fused (hand-written) — kernels: `1`
- Triton fused (hand-written) — kernel_names: `fused_scale_bias_relu_kernel.kd`
- torch.compile (generated Triton) — kernels: `1`
- torch.compile (generated Triton) — kernel_names: `triton_poi_fused_add_mul_relu_0.kd`

## e04_blas

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### A_kernels_per_shape

| shape | ms | tflops |
|---|---|---|
| square 4096 fp16 | 3.230 | 42.544 |
| square 4096 fp32 | 18.329 | 7.499 |
| decode GEMV M=1 | 0.095 | 0.354 |
| small batch M=16 | 0.090 | 5.982 |
| odd 4095 fp16 | 4.462 | 30.779 |
| long K (split-K) 256x256x65536 | 0.938 | 9.154 |
| MLP up-proj 8192x4096x1024 | 1.482 | 46.368 |

- square 4096 fp16 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS3_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA8_GLVWB8_GRCGA1_GRCGB1_GRPM1_GRVW8_GSU1_GSUASB_GLS0_ISA1101_IU1_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NE`
- square 4096 fp32 — blas_kernels: `Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA1_GLVWB1_GRCGA1_GRCGB1_GRPM1_GRVW1_GSU1_GSUASB_GLS0_ISA1101_IU1_K1_KLA_LBSPPA0_LBSPPB0_LPA0_LPB0_LDL1_LRVW1_LWPMn1_LDW0_FMA_MIAV0_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NEPBS0_NLCA1_NLCB1_ONLL1`
- decode GEMV M=1 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT64x64x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA4_GLVWB4_GRCGA1_GRCGB1_GRPM1_GRVW4_GSU1_GSUASB_GLS0_ISA1101_IU2_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NEPB`
- small batch M=16 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT64x64x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA4_GLVWB4_GRCGA1_GRCGB1_GRPM1_GRVW4_GSU1_GSUASB_GLS0_ISA1101_IU2_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NEPB`
- odd 4095 fp16 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS3_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA8_GLVWB8_GRCGA1_GRCGB1_GRPM1_GRVW8_GSU1_GSUASB_GLS0_ISA1101_IU1_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NE`
- long K (split-K) 256x256x65536 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT32x32x32_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA8_GLVWB8_GRCGA1_GRCGB1_GRPM1_GRVW8_GSU1_GSUASB_GLS0_ISA1101_IU1_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NEPB`
- MLP up-proj 8192x4096x1024 — blas_kernels: `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS3_ASE_ASGT_ASLT_ASM_ASAE01_ASCE01_ASEM1_AAC0_BL1_BS1_CLR0_DTLA0_DTLB0_DTVA0_DTVB0_DVO0_ETSP_EPS1_ELFLR0_EMLL0_FSSC10_FL0_GLVWA8_GLVWB8_GRCGA1_GRCGB1_GRPM1_GRVW8_GSU1_GSUASB_GLS0_ISA1101_IU1_K1_KLA_LBSPPA0_LBSPPB128_LPA0_LPB8_LDL1_LRVW16_LWPMn1_LDW0_FMA_MIAV1_MDA2_MO40_MMFGLC_MKFGSU256_NTA0_NTB0_NTC0_NTD0_NE`

### B_blas_backends

| default_library | library | active | shape | ms | tflops | kernel | note |
|---|---|---|---|---|---|---|---|
| _BlasBackend.Cublas |  |  |  |  |  |  |  |
|  | cublas | _BlasBackend.Cublas | square 4096 fp16 | 3.930 | 34.976 | Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AM |  |
|  | cublas | _BlasBackend.Cublas | decode GEMV M=1 | 0.127 | 0.265 | Cijk_Ailk_Bljk_HHS_BH_MT64x64x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS |  |
|  | cublas | _BlasBackend.Cublas | small batch M=16 | 0.113 | 4.747 | Cijk_Ailk_Bljk_HHS_BH_MT64x64x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS |  |
|  | cublas | _BlasBackend.Cublas | odd 4095 fp16 | 4.362 | 31.483 | Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AM |  |
|  | cublas | _BlasBackend.Cublas | long K (split-K) 256x256x65536 | 0.926 | 9.281 | Cijk_Ailk_Bljk_HHS_BH_MT32x32x32_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS |  |
|  | cublas | _BlasBackend.Cublas | MLP up-proj 8192x4096x1024 | 1.486 | 46.235 | Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AM |  |
|  | cublaslt | _BlasBackend.Cublaslt | square 4096 fp16 | 3.906 | 35.183 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | cublaslt | _BlasBackend.Cublaslt | decode GEMV M=1 | 0.129 | 0.259 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | cublaslt | _BlasBackend.Cublaslt | small batch M=16 | 0.114 | 4.701 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | cublaslt | _BlasBackend.Cublaslt | odd 4095 fp16 | 5.381 | 25.525 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | cublaslt | _BlasBackend.Cublaslt | long K (split-K) 256x256x65536 | 0.857 | 10.020 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT64x32x64_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | cublaslt | _BlasBackend.Cublaslt | MLP up-proj 8192x4096x1024 | 1.999 | 34.370 | Cijk_Ailk_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x32_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM |  |
|  | ck |  |  |  |  |  | unavailable: Cannot set preferred blas backend to CK since following conditions are not true: architecture supported for |

### C_triton_vs_blas

| shape | blas_ms | triton_ms | triton_vs_blas | blas_tflops | triton_tflops | allclose | triton_config |
|---|---|---|---|---|---|---|---|
| square 4096 fp16 | 3.257 | 4.017 | 0.811 | 42.199 | 34.214 | True | BLOCK_M: 128, BLOCK_N: 128, BLOCK_K: 32, GROUP_M: 8, num_warps: 4, num_ctas: 1, num_stages: 3, maxnreg: None |
| decode GEMV M=1 | 0.082 | 0.095 | 0.865 | 0.408 | 0.353 | True | BLOCK_M: 16, BLOCK_N: 128, BLOCK_K: 64, GROUP_M: 1, num_warps: 4, num_ctas: 1, num_stages: 2, maxnreg: None |
| small batch M=16 | 0.081 | 0.095 | 0.860 | 6.608 | 5.680 | True | BLOCK_M: 16, BLOCK_N: 128, BLOCK_K: 64, GROUP_M: 1, num_warps: 4, num_ctas: 1, num_stages: 2, maxnreg: None |
| odd 4095 fp16 | 4.442 | 5.396 | 0.823 | 30.920 | 25.452 | True | BLOCK_M: 64, BLOCK_N: 128, BLOCK_K: 32, GROUP_M: 8, num_warps: 4, num_ctas: 1, num_stages: 3, maxnreg: None |
| long K (split-K) 256x256x65536 | 0.876 | 1.108 | 0.791 | 9.802 | 7.756 | True | BLOCK_M: 64, BLOCK_N: 64, BLOCK_K: 64, GROUP_M: 8, num_warps: 4, num_ctas: 1, num_stages: 2, maxnreg: None |
| MLP up-proj 8192x4096x1024 | 1.645 | 1.932 | 0.852 | 41.763 | 35.563 | True | BLOCK_M: 128, BLOCK_N: 128, BLOCK_K: 32, GROUP_M: 8, num_warps: 4, num_ctas: 1, num_stages: 3, maxnreg: None |

### D_fused_epilogue

| variant | ms | tflops | allclose |
|---|---|---|---|
| eager: cuBLAS/hipBLAS GEMM + GELU kernel | 2.868 | 23.961 | True |
| Triton GEMM with fused bias+GELU | 2.945 | 23.335 | True |
| torch.compile default | 2.856 | 24.058 | True |

- eager: cuBLAS/hipBLAS GEMM + GELU kernel — kernels: `Cijk_Alik_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_AC, void at::native::vectorized_elementwise_kernel<8, at::native::GeluCUDA, void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::`
- Triton GEMM with fused bias+GELU — kernels: `_matmul_kernel.kd`
- torch.compile default — kernels: `Cijk_Alik_Bljk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB0_APM1_ABV0_AC, triton_poi_fused_gelu_0.kd, void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::`

### E_max_autotune

| variant | ms | tflops |
|---|---|---|
| torch.compile max-autotune | 1.870 | 36.752 |
|  |  |  |

- torch.compile max-autotune — kernels: `triton_tem_fused_addmm_gelu_t_0.kd`

### F_tunableop

| shape | default_ms | tunableop_ms | speedup |
|---|---|---|---|
| square 4096 fp16 | 3.258 | 3.954 | 0.824 |
| decode GEMV M=1 | 0.092 | 0.045 | 2.040 |
| small batch M=16 | 0.082 | 0.045 | 1.812 |
| long K (split-K) 256x256x65536 | 0.824 | 0.387 | 2.127 |
| MLP up-proj 8192x4096x1024 | 1.474 | 1.733 | 0.850 |
|  |  |  |  |

-  — tuned_solutions: `GemmTunableOp_Half_NN, nn_256_256_65536_ld_256_65536_256, Gemm_Hipblaslt_2429, 0.37315933406353, GemmTunableOp_Half_NN, nn_4096_16_4096_ld_4096_4096_4096, Gemm_Hipblaslt_2416, 0.04816566693286102, GemmTunableOp_Half_NN, nn_4096_1_4096_ld_4096_4096_4096, Gemm_Hipblaslt_2416, 0.049092433477441466, GemmTunableOp_Half_NN, nn_4096_8192_1024_ld_4096_1024_4096, Default, 1.6053952543359054, GemmTunableOp_`

## e05_kernels

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### softmax

| op | variant | ms | gbps | pct_peak_bw | allclose |
|---|---|---|---|---|---|
| softmax 8192x1024 | torch.softmax | 0.109 | 307 | 68.425 | True |
| softmax 8192x1024 | naive torch (5 ops) | 0.250 | 134 | 29.906 | True |
| softmax 8192x1024 | Triton fused | 0.087 | 388 | 86.506 | True |
| softmax 8192x1024 | torch.compile(naive) | 0.085 | 395 | 88.073 | True |
| softmax 8192x4096 | torch.softmax | 0.329 | 408 | 91.127 | True |
| softmax 8192x4096 | naive torch (5 ops) | 1.511 | 88.826 | 19.827 | True |
| softmax 8192x4096 | Triton fused | 0.327 | 410 | 91.584 | True |
| softmax 8192x4096 | torch.compile(naive) | 0.408 | 329 | 73.357 | True |
| softmax 8192x16384 | torch.softmax | 1.519 | 353 | 78.895 | True |
| softmax 8192x16384 | naive torch (5 ops) | 6.171 | 87.003 | 19.420 | True |
| softmax 8192x16384 | Triton fused | 1.497 | 359 | 80.029 | True |
| softmax 8192x16384 | torch.compile(naive) | 1.910 | 281 | 62.756 | True |

### embedding_bag

| op | variant | fwd_ms | fwd_bwd_ms | allclose_out_and_grad |
|---|---|---|---|---|
| embedding bag 2048x64 from 200k x 128 | Embedding + masked mean | 0.938 | 3.759 | True |
| embedding bag 2048x64 from 200k x 128 | nn.EmbeddingBag | 0.206 | 2.157 | True |
| embedding bag 2048x64 from 200k x 128 | Triton fused bag | 0.041 | 1.209 | True |
| embedding bag 2048x64 from 200k x 128 | torch.compile(masked mean) | 0.072 | 0.854 | True |

## e06_training_dcnv2

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### dcnv2

| workload | variant | step_ms | items_per_s | loss_end | peak_mem_mb | gpu_busy_pct | kernels_per_step | kernel_ms_per_step |
|---|---|---|---|---|---|---|---|---|
| dcnv2 | v0 original: CPU, 24 threads | 10.103 | 810,837 | 0.854 |  |  |  |  |
| dcnv2 | v1 naive GPU port: CPU data, .to(cuda) per batch, float(loss) | 3.872 | 2,115,484 | 0.854 | 86.654 | 85.353 | 78.000 | 3.305 |
| dcnv2 | v2 data resident on GPU, no per-step sync | 3.715 | 2,205,277 | 0.852 | 231 | 100 | 156 | 4.287 |
| dcnv2 | v3 v2 + AMP fp16 (GradScaler) | 1.964 | 4,171,086 | 0.852 | 225 | 100 | 205 | 2.497 |
| dcnv2 | v4 v2 + fused Adam | 3.367 | 2,433,017 | 0.852 | 231 | 94.519 | 74.000 | 3.182 |
| dcnv2 | v5 v4 + torch.compile | 3.083 | 2,656,904 | 0.852 | 226 | 93.800 | 65.000 | 2.892 |
| dcnv2 | v6 v4 + torch.compile reduce-overhead (CUDA graphs) | 3.237 | 2,531,128 | 0.852 | 213 | 94.025 | 67.000 | 3.043 |
| dcnv2 | v7 v6 with batch 65536 | 25.539 | 2,566,160 | 0.832 | 301 | 98.068 | 68.000 | 25.045 |
| dcnv2 | v8 v4 + preferred_blas_library=cublaslt (hipBLASLt on AMD) | 2.327 | 3,519,897 | 0.852 | 324 | 93.801 | 74.000 | 2.183 |
| dcnv2 | v9 v4 + TunableOp (benchmark every BLAS solution per shape) | 1.858 | 4,408,234 | 0.852 | 391 | 92.699 | 74.000 | 1.723 |

- v1 naive GPU port: CPU data, .to(cuda) per batch, float(loss) — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v2 data resident on GPU, no per-step sync — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Optimizer.step#Adam.step, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v3 v2 + AMP fp16 (GradScaler) — top_kernels: `Optimizer.step#Adam.step, Cijk_Ailk_Bjlk_HHS_BH_MT32x32x32_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1_A, void at::native::vectorized_templated_elementwise_kernel<4, at::native::BinaryFu`
- v4 v2 + fused Adam — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v5 v4 + torch.compile — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v6 v4 + torch.compile reduce-overhead (CUDA graphs) — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v7 v6 with batch 65536 — top_kernels: `Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v8 v4 + preferred_blas_library=cublaslt (hipBLASLt on AMD) — top_kernels: `Cijk_Ailk_Bjlk_S_B_Bias_HA_S_SAV_UserArgs_MT16x16x16_SN_LDSB0_AFC1_AFEM1_AFEM1_A, Cijk_Ailk_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT16x16x8_SN_LDSB0_AFC1_AFEM1_AFEM1_AS, Cijk_Ailk_Bjlk_S_B_Bias_HA_S_SAV_UserArgs_MT8x8x8_SN_LDSB0_AFC1_AFEM1_AFEM1_ASEM`
- v9 v4 + TunableOp (benchmark every BLAS solution per shape) — top_kernels: `Cijk_Ailk_Bjlk_S_B_Bias_HA_S_SAV_UserArgs_MT8x8x16_SN_LDSB0_AFC1_AFEM1_AFEM1_ASE, Cijk_Ailk_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT8x8x16_SN_LDSB0_AFC1_AFEM1_AFEM1_ASE, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`

## e06_training_dcnv2_v10

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### dcnv2

| workload | variant | step_ms | items_per_s | loss_end | peak_mem_mb | gpu_busy_pct | kernels_per_step | kernel_ms_per_step |
|---|---|---|---|---|---|---|---|---|
| dcnv2 | v10 v4 + torch.compile max-autotune (Triton GEMM templates) | 1.166 | 7,026,595 | 0.852 | 194 | 86.975 | 61.000 | 1.014 |

- v10 v4 + torch.compile max-autotune (Triton GEMM templates) — top_kernels: `triton_tem_fused_mm_mul_slice_t_unsqueeze_4.kd, triton_tem_fused_mm_t_10.kd, triton_tem_fused_mm_t_threshold_backward_15.kd`

## e06_training_embedding

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### embedding

| workload | variant | step_ms | items_per_s | loss_end | peak_mem_mb | gpu_busy_pct | kernels_per_step | kernel_ms_per_step | eval_acc |
|---|---|---|---|---|---|---|---|---|---|
| embedding | v0 notebook: DataLoader+collate, Embedding+mask-mean, .item() | 22.451 | 91,220 | 0.111 | 694 | 69.101 | 62.000 | 15.514 | 0.965 |
| embedding | v1 data on GPU, no per-step sync | 9.650 | 212,218 | 0.079 | 694 | 100 | 63.000 | 15.091 | 0.964 |
| embedding | v2 nn.EmbeddingBag (fused gather+mean) | 7.996 | 256,128 | 0.079 | 751 | 100 | 62.000 | 13.328 | 0.964 |
| embedding | v2f nn.EmbeddingBag + fused Adam | 4.589 | 446,317 | 0.079 | 629 | 100 | 44.000 | 6.541 | 0.964 |
| embedding | v3 EmbeddingBag sparse grads + SparseAdam | 7.313 | 280,034 | 0.096 | 562 | 100 | 89.667 | 12.948 | 0.963 |
| embedding | v4 Triton fused bag fwd/bwd + fused Adam | 3.541 | 578,303 | 0.079 | 547 | 100 | 21.000 | 5.665 | 0.964 |
| embedding | v5 torch.compile(mask-mean model) + fused Adam | 3.253 | 629,537 | 0.079 | 547 | 100 | 23.000 | 5.286 | 0.964 |

- v0 notebook: DataLoader+collate, Embedding+mask-mean, .item() — top_kernels: `Optimizer.step#Adam.step, void at::native::(anonymous namespace)::sum_and_scatter<float, long>(long const*, void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a`
- v1 data on GPU, no per-step sync — top_kernels: `Optimizer.step#Adam.step, void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a, void at::native::(anonymous namespace)::sum_and_scatter<float, long>(long const*`
- v2 nn.EmbeddingBag (fused gather+mean) — top_kernels: `Optimizer.step#Adam.step, void at::native::vectorized_elementwise_kernel<4, at::native::addcdiv_cuda_kerne, void at::native::vectorized_elementwise_kernel<4, at::native::addcmul_cuda_kerne`
- v2f nn.EmbeddingBag + fused Adam — top_kernels: `Optimizer.step#Adam.step, void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a, void at::native::(anonymous namespace)::sum_and_scatter<float, long>(long const*`
- v3 EmbeddingBag sparse grads + SparseAdam — top_kernels: `Optimizer.step#SparseAdam.step, void at::native::apply::coalesceValuesKernel<float, float>(long*, long*, float*,, void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, lo`
- v4 Triton fused bag fwd/bwd + fused Adam — top_kernels: `Optimizer.step#Adam.step, void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a, _bwd.kd`
- v5 torch.compile(mask-mean model) + fused Adam — top_kernels: `Optimizer.step#Adam.step, void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(a, triton_poi_fused__to_copy_div_embedding_dense_backward_expand_mul_unsqueeze_3.kd`

## e06_training_minigpt

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### minigpt

| workload | variant | step_ms | items_per_s | loss_end | peak_mem_mb | gpu_busy_pct | kernels_per_step | kernel_ms_per_step | tflops | mfu_pct_fp16_peak | params_m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| minigpt | v0 fp32, textbook attention, AdamW | 238 | 68,876 | 3.321 | 3,370 | 100 | 1,019 | 240 | 4.898 | 8.905 | 10.673 |
| minigpt | v1 + scaled_dot_product_attention | 235 | 69,600 | 3.321 | 3,370 | 100 | 1,061 | 239 | 4.949 | 8.999 | 10.673 |
| minigpt | v2 + AMP fp16 | 125 | 131,132 | 3.321 | 2,599 | 100 | 1,263 | 129 | 9.325 | 16.955 | 10.673 |
| minigpt | v3 + fused AdamW | 123 | 133,033 | 3.321 | 2,600 | 98.986 | 661 | 122 | 9.460 | 17.201 | 10.673 |
| minigpt | v4 + torch.compile | 79.937 | 204,962 | 3.321 | 2,290 | 99.403 | 412 | 79.460 | 14.575 | 26.501 | 10.673 |

- v0 fp32, textbook attention, AdamW — top_kernels: `Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v1 + scaled_dot_product_attention — top_kernels: `Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v2 + AMP fp16 — top_kernels: `Optimizer.step#AdamW.step, void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kerne, Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v3 + fused AdamW — top_kernels: `void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kerne, Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A`
- v4 + torch.compile — top_kernels: `Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1`

## e06_training_minigpt_aotriton

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### minigpt

| workload | variant | step_ms | items_per_s | loss_end | peak_mem_mb | gpu_busy_pct | kernels_per_step | kernel_ms_per_step | tflops | mfu_pct_fp16_peak | params_m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| minigpt | v1 + scaled_dot_product_attention | 240 | 68,158 | 3.321 | 2,769 | 100 | 911 | 244 | 4.847 | 8.813 | 10.673 |
| minigpt | v2 + AMP fp16 | 71.716 | 228,458 | 3.321 | 1,702 | 100 | 1,047 | 75.224 | 16.246 | 29.539 | 10.673 |
| minigpt | v3 + fused AdamW | 70.440 | 232,593 | 3.321 | 1,702 | 98.463 | 445 | 69.358 | 16.540 | 30.073 | 10.673 |
| minigpt | v4 + torch.compile | 81.204 | 201,764 | 3.321 | 2,290 | 99.997 | 412 | 81.201 | 14.348 | 26.087 | 10.673 |

- v1 + scaled_dot_product_attention — top_kernels: `Cijk_Alik_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bjlk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, bwd_kernel_fuse.kd`
- v2 + AMP fp16 — top_kernels: `Optimizer.step#AdamW.step, bwd_kernel_fuse.kd, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1`
- v3 + fused AdamW — top_kernels: `bwd_kernel_fuse.kd, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1`
- v4 + torch.compile — top_kernels: `Cijk_Ailk_Bljk_SB_MT64x128x8_SN_1LDSB0_APM1_ABV0_ACED0_AF0EM1_AF1EM1_AMAS0_ASE_A, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1, Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_MI16x16x16x1_SN_1LDSB1_APM1_ABV0_ACED0_AF0EM1`

## e07_pipeline_stages

Device: `{'backend': 'hip', 'device': 'AMD Radeon Pro V710 MxGPU', 'gpu': 'V710', 'arch': 'gfx1101', 'sm_or_cu_count': 27, 'memory_gb': 27.0, 'torch': '2.14.1+rocm7.2', 'gpu_runtime': '7.2.53211', 'triton': '3.8.0'}`

### rows

| part | shape | M | N | K | BLOCK_M | BLOCK_N | BLOCK_K | num_warps | num_stages | programs | ok | shared_bytes | regs | spills | ms | ms_min | ms_max | tflops | max_abs_err | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 1 | 1024 | True | 8192 | 249 | 0 | 3.135 | 3.125 | 3.510 | 43.843 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 2 | 1024 | True | 16384 | 224 | 0 | 3.088 | 3.000 | 3.122 | 44.501 | 0.250 |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 3 | 1024 | True | 32768 | 240 | 0 | 3.632 | 3.249 | 3.675 | 37.841 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 4 | 1024 | True | 49152 | 240 | 0 | 3.840 | 3.802 | 3.886 | 35.793 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 5 | 1024 | True | 65536 | 240 | 0 | 3.866 | 3.856 | 3.976 | 35.552 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 64 | 4 | 1 | 1024 | True | 16384 | 256 | 136 | 11.807 | 10.626 | 12.016 | 11.640 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 64 | 4 | 2 | 1024 | True | 32768 | 256 | 33 | 3.858 | 3.845 | 4.462 | 35.629 | 0.250 |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 64 | 4 | 3 | 1024 | True | 65536 | 256 | 15 | 4.245 | 4.223 | 4.508 | 32.379 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 64 | 4 | 4 | 1024 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 98304, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 64 | 4 | 5 | 1024 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | square 4096 | 4096 | 4096 | 4096 | 64 | 64 | 64 | 4 | 1 | 4096 | True | 8192 | 156 | 0 | 3.897 | 3.825 | 4.694 | 35.270 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 64 | 64 | 64 | 4 | 2 | 4096 | True | 16384 | 153 | 0 | 4.450 | 3.889 | 4.588 | 30.885 | 0.250 |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 64 | 64 | 64 | 4 | 3 | 4096 | True | 32768 | 149 | 0 | 4.356 | 4.240 | 4.942 | 31.548 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 64 | 64 | 64 | 4 | 4 | 4096 | True | 49152 | 149 | 0 | 4.953 | 4.910 | 5.327 | 27.748 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 64 | 64 | 64 | 4 | 5 | 4096 | True | 65536 | 149 | 0 | 4.840 | 4.830 | 4.945 | 28.397 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 1 | 1024 | True | 8192 | 163 | 0 | 3.267 | 3.265 | 3.719 | 42.075 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 2 | 1024 | True | 16384 | 141 | 0 | 3.100 | 3.091 | 3.108 | 44.333 | 0.250 |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 3 | 1024 | True | 32768 | 144 | 0 | 3.456 | 3.407 | 3.887 | 39.766 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 4 | 1024 | True | 49152 | 144 | 0 | 4.127 | 3.772 | 4.238 | 33.305 |  |  |
| stages | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 5 | 1024 | True | 65536 | 144 | 0 | 4.141 | 3.937 | 4.197 | 33.186 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 4 | 1 | 2048 | True | 8192 | 249 | 0 | 1.614 | 1.600 | 1.814 | 42.587 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 4 | 2 | 2048 | True | 16384 | 224 | 0 | 1.606 | 1.573 | 1.728 | 42.778 | 0.125 |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 4 | 3 | 2048 | True | 32768 | 240 | 0 | 1.837 | 1.718 | 1.860 | 37.399 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 4 | 4 | 2048 | True | 49152 | 240 | 0 | 2.102 | 1.923 | 2.143 | 32.685 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 4 | 5 | 2048 | True | 65536 | 240 | 0 | 1.961 | 1.937 | 2.053 | 35.046 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 64 | 4 | 1 | 2048 | True | 16384 | 256 | 136 | 4.460 | 4.451 | 5.338 | 15.406 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 64 | 4 | 2 | 2048 | True | 32768 | 256 | 33 | 2.077 | 1.922 | 2.173 | 33.083 | 0.125 |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 64 | 4 | 3 | 2048 | True | 65536 | 256 | 15 | 2.347 | 2.239 | 2.439 | 29.286 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 64 | 4 | 4 | 2048 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 98304, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 64 | 4 | 5 | 2048 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 64 | 64 | 64 | 4 | 1 | 8192 | True | 8192 | 156 | 0 | 1.887 | 1.752 | 1.930 | 36.413 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 64 | 64 | 64 | 4 | 2 | 8192 | True | 16384 | 153 | 0 | 2.039 | 1.891 | 2.061 | 33.705 | 0.125 |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 64 | 64 | 64 | 4 | 3 | 8192 | True | 32768 | 149 | 0 | 2.013 | 1.981 | 2.260 | 34.137 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 64 | 64 | 64 | 4 | 4 | 8192 | True | 49152 | 149 | 0 | 2.658 | 2.543 | 2.752 | 25.849 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 64 | 64 | 64 | 4 | 5 | 8192 | True | 65536 | 149 | 0 | 2.507 | 2.495 | 2.526 | 27.407 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 8 | 1 | 2048 | True | 8192 | 163 | 0 | 1.897 | 1.860 | 1.964 | 36.218 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 8 | 2 | 2048 | True | 16384 | 141 | 0 | 1.647 | 1.630 | 1.847 | 41.721 | 0.125 |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 8 | 3 | 2048 | True | 32768 | 144 | 0 | 1.952 | 1.731 | 1.968 | 35.202 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 8 | 4 | 2048 | True | 49152 | 144 | 0 | 1.944 | 1.846 | 2.117 | 35.348 |  |  |
| stages | MLP up-proj 8192x4096x1024 | 8192 | 4096 | 1024 | 128 | 128 | 32 | 8 | 5 | 2048 | True | 65536 | 144 | 0 | 1.883 | 1.877 | 2.103 | 36.493 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 1 | 4 | True | 8192 | 249 | 0 | 2.679 | 2.511 | 2.680 | 3.207 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 2 | 4 | True | 16384 | 224 | 0 | 2.437 | 2.436 | 2.439 | 3.525 | 1.000 |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 3 | 4 | True | 32768 | 240 | 0 | 2.551 | 2.423 | 2.552 | 3.368 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 4 | 4 | True | 49152 | 240 | 0 | 2.422 | 2.422 | 2.550 | 3.547 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 5 | 4 | True | 65536 | 240 | 0 | 2.545 | 2.417 | 2.547 | 3.375 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 64 | 4 | 1 | 4 | True | 16384 | 256 | 136 | 4.901 | 4.896 | 4.927 | 1.753 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 64 | 4 | 2 | 4 | True | 32768 | 256 | 33 | 3.497 | 3.208 | 3.512 | 2.456 | 1.000 |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 64 | 4 | 3 | 4 | True | 65536 | 256 | 15 | 3.371 | 3.359 | 3.662 | 2.548 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 64 | 4 | 4 | 4 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 98304, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 64 | 4 | 5 | 4 | False |  |  |  |  |  |  |  |  | OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536. Reducing block sizes or `num_stages` may help. |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 64 | 64 | 64 | 4 | 1 | 16 | True | 8192 | 156 | 0 | 0.976 | 0.974 | 0.978 | 8.802 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 64 | 64 | 64 | 4 | 2 | 16 | True | 16384 | 153 | 0 | 1.085 | 1.084 | 1.089 | 7.917 | 1.000 |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 64 | 64 | 64 | 4 | 3 | 16 | True | 32768 | 149 | 0 | 1.130 | 1.129 | 1.133 | 7.601 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 64 | 64 | 64 | 4 | 4 | 16 | True | 49152 | 149 | 0 | 1.123 | 1.122 | 1.123 | 7.648 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 64 | 64 | 64 | 4 | 5 | 16 | True | 65536 | 149 | 0 | 1.162 | 1.132 | 1.235 | 7.392 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 1 | 4 | True | 8192 | 163 | 0 | 2.582 | 2.580 | 2.583 | 3.326 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 2 | 4 | True | 16384 | 141 | 0 | 1.410 | 1.407 | 1.411 | 6.092 | 1.000 |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 3 | 4 | True | 32768 | 144 | 0 | 1.971 | 1.966 | 2.044 | 4.359 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 4 | 4 | True | 49152 | 144 | 0 | 2.045 | 2.040 | 2.052 | 4.200 |  |  |
| stages | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 5 | 4 | True | 65536 | 144 | 0 | 2.045 | 1.967 | 2.045 | 4.201 |  |  |
| warps | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 1 | 2 | 1024 | True | 16384 | 256 | 710 | 44.812 | 44.668 | 44.863 | 3.067 | 0.250 |  |
| warps | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 2 | 2 | 1024 | True | 16384 | 256 | 303 | 31.255 | 30.753 | 31.679 | 4.397 | 0.250 |  |
| warps | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 4 | 2 | 1024 | True | 16384 | 224 | 0 | 3.397 | 3.102 | 3.469 | 40.460 | 0.250 |  |
| warps | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 8 | 2 | 1024 | True | 16384 | 141 | 0 | 3.080 | 3.065 | 3.081 | 44.630 | 0.250 |  |
| warps | square 4096 | 4096 | 4096 | 4096 | 128 | 128 | 32 | 16 | 2 | 1024 | True | 16384 | 99 | 0 | 3.974 | 3.913 | 4.263 | 34.582 | 0.250 |  |
| warps | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 1 | 2 | 4 | True | 16384 | 256 | 710 | 40.152 | 38.925 | 40.246 | 0.214 | 1.000 |  |
| warps | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 2 | 2 | 4 | True | 16384 | 256 | 303 | 14.961 | 14.844 | 15.137 | 0.574 | 1.000 |  |
| warps | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 4 | 2 | 4 | True | 16384 | 224 | 0 | 2.391 | 2.309 | 2.396 | 3.592 | 1.000 |  |
| warps | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 8 | 2 | 4 | True | 16384 | 141 | 0 | 1.385 | 1.374 | 1.408 | 6.203 | 1.000 |  |
| warps | long K 256x256x65536 | 256 | 256 | 65536 | 128 | 128 | 32 | 16 | 2 | 4 | True | 16384 | 99 | 0 | 2.317 | 2.300 | 2.361 | 3.708 | 1.000 |  |

### blas

| square 4096 | MLP up-proj 8192x4096x1024 | long K 256x256x65536 |
|---|---|---|
| {'ms': 3.3728851079940796, 'tflops': 40.74818710730933} | {'ms': 1.6680825352668762, 'tflops': 41.1966885829217} | {'ms': 0.9158610105514526, 'tflops': 9.379080988312715} |

### info

| warp_size | shared_per_block_bytes | triton |
|---|---|---|
| 32 | 65536 | 3.8.0 |

