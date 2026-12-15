// voxsum.qb2w_fc: 2-bit block64 (group 64) quantized fully-connected custom op for mfa::Engine.
// Contract v1 (shared with scripts/retype_qc2w_hr.py / rco_gptq_optionB.py):
//   x        FLOAT32  [..., K]          already Hadamard-64 rotated by the graph
//   w_packed UINT8    [N, K/4]          2-bit signed q in {-2,-1,0,+1}, 4 per byte, little-endian
//   scales   FLOAT16  [N, K/64]         one positive fp16 scale per 64-column block
//   bias     FLOAT32  [N]               optional (input 3)
//   y        FLOAT32  [..., N]
// y[m, r] = bias[r] + sum_b scale_f16[r, b] * sum_{i=0}^{63} x[m, 64*b+i] * q[r, 64*b+i]
#ifndef QB2W_FC_H
#define QB2W_FC_H

#include <stdint.h>

#include "litert/c/litert_custom_op_kernel.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fill kernel and user_data for LiteRtAddCustomOpKernelOption("voxsum.qb2w_fc", version 1).
// threads <= 0: OpenMP default.
void qb2w_fc_kernel(int threads, LiteRtCustomOpKernel* kernel, void** user_data);

// Optimized portable GEMM (AVX2+FMA / NEON / scalar fallback). Writes y[M*N] row-major.
void qb2w_fc_gemm(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                  const float* bias, float* y, int M, int N, int K, int threads);

// Pure scalar reference used by unit tests; identical semantics, sequential.
void qb2w_fc_gemm_ref(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                      const float* bias, float* y, int M, int N, int K);

#ifdef __cplusplus
}
#endif
#endif
