// voxsum.qb2w_fc - see qb2w_fc.h.
//
// 2-bit block64 (Hadamard-64 aligned) FC kernel. Weights and scales are read directly from
// the locked LiteRT tensor buffers (mmap'd .tflite constant buffers, zero host copy) and
// dequantized on the fly. No fp16 vector arithmetic is required on ARM: scales are converted
// with a portable IEEE-754 half->float bit routine (or _cvtsh_ss only under __F16C__), so the
// Android ARM64 build stays valid with -march=armv8.2-a+dotprod (no +fp16).
#include "qb2w_fc.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && !defined(MFA_FORCE_SCALAR)
#include <arm_neon.h>
#endif

#include "litert/c/litert_tensor_buffer.h"

namespace {

#ifndef _OPENMP
inline int omp_get_max_threads() { return 1; }
#endif

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// q code (two's complement 2-bit) -> float value: 0->0, 1->+1, 2->-2, 3->-1.
static constexpr float kQ2Lut[4] = {0.0f, 1.0f, -2.0f, -1.0f};

// -----------------------------------------------------------------------------
// AVX2 + FMA path
// -----------------------------------------------------------------------------
#if defined(__AVX2__) && defined(__FMA__) && !defined(MFA_FORCE_SCALAR)
static inline void decode32_avx2(const uint8_t* p, float* out) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i m3 = _mm_set1_epi8(3);
    __m128i p0 = _mm_and_si128(v, m3);
    __m128i p1 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    __m128i p2 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    __m128i p3 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    __m128i a0 = _mm_unpacklo_epi8(p0, p1);
    __m128i b0 = _mm_unpacklo_epi8(p2, p3);
    __m128i qlo = _mm_unpacklo_epi16(a0, b0);  // q[0..15]
    __m128i qhi = _mm_unpackhi_epi16(a0, b0);  // q[16..31]
    const __m128i lut = _mm_setr_epi8(0, 1, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    qlo = _mm_shuffle_epi8(lut, qlo);
    qhi = _mm_shuffle_epi8(lut, qhi);
    __m256i il0 = _mm256_cvtepi8_epi32(qlo);
    __m256i il1 = _mm256_cvtepi8_epi32(_mm_srli_si128(qlo, 8));
    __m256i ih0 = _mm256_cvtepi8_epi32(qhi);
    __m256i ih1 = _mm256_cvtepi8_epi32(_mm_srli_si128(qhi, 8));
    _mm256_storeu_ps(out, _mm256_cvtepi32_ps(il0));
    _mm256_storeu_ps(out + 8, _mm256_cvtepi32_ps(il1));
    _mm256_storeu_ps(out + 16, _mm256_cvtepi32_ps(ih0));
    _mm256_storeu_ps(out + 24, _mm256_cvtepi32_ps(ih1));
}

static inline void decode64_avx2(const uint8_t* p, float* out) {
    decode32_avx2(p, out);
    decode32_avx2(p + 8, out + 32);
}

static inline float hsum256_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Decode path: M == 1. Four output rows share each loaded x block, hiding FMA latency.
static void gemm_avx2_m1(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                         const float* bias, float* y, int N, int K, int nth) {
    const int nb = K >> 6;
    const int kw = K >> 2;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int r = 0; r < N; r += 4) {
        const int nr = std::min(4, N - r);
        __m256 acc[4];
        for (int u = 0; u < 4; ++u) acc[u] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m256 xv[8];
            for (int t = 0; t < 8; ++t) xv[t] = _mm256_loadu_ps(x + 64 * b + 8 * t);
            for (int u = 0; u < nr; ++u) {
                alignas(32) float wf[64];
                decode64_avx2(w_packed + (size_t)(r + u) * kw + (size_t)b * 16, wf);
                __m256 s = _mm256_mul_ps(_mm256_load_ps(wf), xv[0]);
                for (int t = 1; t < 8; ++t)
                    s = _mm256_fmadd_ps(_mm256_load_ps(wf + 8 * t), xv[t], s);
                float sc = fp16_to_f32(scales_f16[(size_t)(r + u) * nb + b]);
                acc[u] = _mm256_fmadd_ps(s, _mm256_set1_ps(sc), acc[u]);
            }
        }
        for (int u = 0; u < nr; ++u) {
            float v = hsum256_avx2(acc[u]);
            if (bias) v += bias[r + u];
            y[r + u] = v;
        }
    }
}

// Accumulate 32 tokens x NV rows in an L1-resident stack tile; each decoded weight
// block is reused across all tokens of the tile.
template <int NV>
static inline void gemm_avx2_multi_tile_b(const float* x, const uint8_t* w_packed,
                                          const uint16_t* scales_f16, const float* bias,
                                          float* y, int r0, int M, int N, int K) {
    const int kw = K >> 2;
    const int nb = K >> 6;
    constexpr int MB = 32;
    for (int m0 = 0; m0 < M; m0 += MB) {
        const int nm = std::min(MB, M - m0);
        alignas(32) float acc[MB][NV][8];
        memset(acc, 0, sizeof(acc));
        for (int b = 0; b < nb; ++b) {
            alignas(32) float wf[NV][64];
            __m256 vsc[NV];
            for (int v = 0; v < NV; ++v) {
                decode64_avx2(w_packed + (size_t)(r0 + v) * kw + (size_t)b * 16, wf[v]);
                vsc[v] = _mm256_set1_ps(fp16_to_f32(scales_f16[(size_t)(r0 + v) * nb + b]));
            }
            for (int u = 0; u < nm; ++u) {
                const float* xb = x + (size_t)(m0 + u) * K + 64 * b;
                __m256 s[NV];
                for (int v = 0; v < NV; ++v) s[v] = _mm256_setzero_ps();
                for (int t = 0; t < 8; ++t) {
                    __m256 xv = _mm256_loadu_ps(xb + 8 * t);
                    for (int v = 0; v < NV; ++v)
                        s[v] = _mm256_fmadd_ps(_mm256_load_ps(wf[v] + 8 * t), xv, s[v]);
                }
                for (int v = 0; v < NV; ++v) {
                    __m256 a = _mm256_load_ps(acc[u][v]);
                    a = _mm256_fmadd_ps(s[v], vsc[v], a);
                    _mm256_store_ps(acc[u][v], a);
                }
            }
        }
        for (int u = 0; u < nm; ++u)
            for (int v = 0; v < NV; ++v) {
                float val = hsum256_avx2(_mm256_load_ps(acc[u][v]));
                if (bias) val += bias[r0 + v];
                y[(size_t)(m0 + u) * N + r0 + v] = val;
            }
    }
}

static void gemm_avx2_multi(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                            const float* bias, float* y, int M, int N, int K, int nth) {
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int r = 0; r < N; r += 4) {
        const int nr = std::min(4, N - r);
        switch (nr) {
            case 1:
                gemm_avx2_multi_tile_b<1>(x, w_packed, scales_f16, bias, y, r, M, N, K);
                break;
            case 2:
                gemm_avx2_multi_tile_b<2>(x, w_packed, scales_f16, bias, y, r, M, N, K);
                break;
            case 3:
                gemm_avx2_multi_tile_b<3>(x, w_packed, scales_f16, bias, y, r, M, N, K);
                break;
            default:
                gemm_avx2_multi_tile_b<4>(x, w_packed, scales_f16, bias, y, r, M, N, K);
                break;
        }
    }
}
#endif  // __AVX2__ && __FMA__

// -----------------------------------------------------------------------------
// ARM64 NEON path (-march=armv8.2-a+dotprod, no +fp16 needed)
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && !defined(MFA_FORCE_SCALAR)
static inline void store16_s8_as_f32_neon(uint8x16_t codes, float* out) {
    static const uint8_t kLut[16] = {0, 1, 0xFE, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint8x16_t lut = vld1q_u8(kLut);
    uint8x16_t val = vqtbl1q_u8(lut, codes);
    int8x16_t s = vreinterpretq_s8_u8(val);
    int16x8_t lo = vmovl_s8(vget_low_s8(s));
    int16x8_t hi = vmovl_s8(vget_high_s8(s));
    vst1q_f32(out + 0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
    vst1q_f32(out + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
    vst1q_f32(out + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
    vst1q_f32(out + 12, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
}

static inline void decode64_neon(const uint8_t* p, float* out) {
    uint8x16_t v = vld1q_u8(p);
    uint8x16_t m3 = vdupq_n_u8(3);
    uint8x16_t p0 = vandq_u8(v, m3);
    uint8x16_t p1 = vandq_u8(vshrq_n_u8(v, 2), m3);
    uint8x16_t p2 = vandq_u8(vshrq_n_u8(v, 4), m3);
    uint8x16_t p3 = vandq_u8(vshrq_n_u8(v, 6), m3);
    uint8x16_t a_lo = vzip1q_u8(p0, p1);
    uint8x16_t a_hi = vzip2q_u8(p0, p1);
    uint8x16_t b_lo = vzip1q_u8(p2, p3);
    uint8x16_t b_hi = vzip2q_u8(p2, p3);
    uint16x8_t a_lo16 = vreinterpretq_u16_u8(a_lo);
    uint16x8_t a_hi16 = vreinterpretq_u16_u8(a_hi);
    uint16x8_t b_lo16 = vreinterpretq_u16_u8(b_lo);
    uint16x8_t b_hi16 = vreinterpretq_u16_u8(b_hi);
    store16_s8_as_f32_neon(vreinterpretq_u8_u16(vzip1q_u16(a_lo16, b_lo16)), out + 0);   // q[0..15]
    store16_s8_as_f32_neon(vreinterpretq_u8_u16(vzip2q_u16(a_lo16, b_lo16)), out + 16);  // q[16..31]
    store16_s8_as_f32_neon(vreinterpretq_u8_u16(vzip1q_u16(a_hi16, b_hi16)), out + 32);  // q[32..47]
    store16_s8_as_f32_neon(vreinterpretq_u8_u16(vzip2q_u16(a_hi16, b_hi16)), out + 48);  // q[48..63]
}

static void gemm_neon(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                      const float* bias, float* y, int M, int N, int K, int nth) {
    const int kw = K >> 2;
    const int nb = K >> 6;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int r = 0; r < N; ++r) {
        const uint8_t* wr = w_packed + (size_t)r * kw;
        const uint16_t* sr = scales_f16 + (size_t)r * nb;
        for (int m = 0; m < M; ++m) y[(size_t)m * N + r] = bias ? bias[r] : 0.0f;
        for (int b = 0; b < nb; ++b) {
            alignas(16) float wf[64];
            decode64_neon(wr + (size_t)b * 16, wf);
            const float sc = fp16_to_f32(sr[b]);
            for (int m = 0; m < M; ++m) {
                const float* xb = x + (size_t)m * K + 64 * b;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int t = 0; t < 4; ++t) {
                    const int off = 16 * t;
                    a0 = vfmaq_f32(a0, vld1q_f32(wf + off), vld1q_f32(xb + off));
                    a1 = vfmaq_f32(a1, vld1q_f32(wf + off + 4), vld1q_f32(xb + off + 4));
                    a2 = vfmaq_f32(a2, vld1q_f32(wf + off + 8), vld1q_f32(xb + off + 8));
                    a3 = vfmaq_f32(a3, vld1q_f32(wf + off + 12), vld1q_f32(xb + off + 12));
                }
                float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                y[(size_t)m * N + r] += sc * dot;
            }
        }
    }
}
#endif  // __aarch64__

// -----------------------------------------------------------------------------
// Kernel registration + LiteRT Run
// -----------------------------------------------------------------------------
struct Op {
    int threads = 0;
};

LiteRtStatus Init(void*, const void*, size_t) { return kLiteRtStatusOk; }

LiteRtStatus OutLayouts(void*, size_t num_inputs, const LiteRtLayout* in, size_t num_outputs,
                        LiteRtLayout* out) {
    if (num_inputs < 3 || num_outputs != 1) return kLiteRtStatusErrorInvalidArgument;
    if (in[0].rank < 2 || in[1].rank != 2) return kLiteRtStatusErrorInvalidArgument;
    LiteRtLayout o = in[0];
    o.dimensions[o.rank - 1] = in[1].dimensions[0];
    o.has_strides = false;   // output is contiguous row-major; stale input strides would be wrong
    out[0] = o;
    return kLiteRtStatusOk;
}

LiteRtStatus Destroy(void*) { return kLiteRtStatusOk; }

int buffer_dims(LiteRtTensorBuffer b, int* dims, int max_dims, LiteRtElementType* et) {
    LiteRtRankedTensorType tt;
    if (LiteRtGetTensorBufferTensorType(b, &tt) != kLiteRtStatusOk) return -1;
    const int rank = (int)tt.layout.rank;
    if (rank <= 0 || rank > max_dims) return -1;
    for (int i = 0; i < rank; ++i) {
        if (tt.layout.dimensions[i] <= 0) return -1;
        dims[i] = tt.layout.dimensions[i];
    }
    if (et) *et = tt.element_type;
    return rank;
}

LiteRtStatus Run(void* user_data, size_t num_inputs, const LiteRtTensorBuffer* inputs,
                 size_t num_outputs, LiteRtTensorBuffer* outputs) {
    if (num_inputs < 3 || num_inputs > 4 || num_outputs != 1) {
        fprintf(stderr, "qb2w_fc: %zu inputs, %zu outputs\n", num_inputs, num_outputs);
        return kLiteRtStatusErrorInvalidArgument;
    }
    const Op* op = static_cast<const Op*>(user_data);

    int xd[8], wd[2], sd[2], od[8];
    LiteRtElementType xt = kLiteRtElementTypeNone, wt = kLiteRtElementTypeNone,
                       st = kLiteRtElementTypeNone;
    const int xr = buffer_dims(inputs[0], xd, 8, &xt);
    const int wr = buffer_dims(inputs[1], wd, 2, &wt);
    const int sr = buffer_dims(inputs[2], sd, 2, &st);
    const int orank = buffer_dims(outputs[0], od, 8, nullptr);
    if (xr < 2 || wr != 2 || sr != 2 || orank != xr) return kLiteRtStatusErrorInvalidArgument;
    if (xt != kLiteRtElementTypeFloat32) return kLiteRtStatusErrorInvalidArgument;
    if (wt != kLiteRtElementTypeUInt8) return kLiteRtStatusErrorInvalidArgument;
    if (st != kLiteRtElementTypeFloat16) return kLiteRtStatusErrorInvalidArgument;

    int64_t M64 = 1;
    for (int i = 0; i < xr - 1; ++i) M64 *= xd[i];
    const int K = xd[xr - 1];
    const int N = wd[0];
    if (K <= 0 || K % 64 != 0 || N <= 0 || M64 <= 0 || M64 > 0x7fffffffLL)
        return kLiteRtStatusErrorInvalidArgument;
    if (wd[1] != K / 4 || sd[0] != N || sd[1] != K / 64) return kLiteRtStatusErrorInvalidArgument;
    if (od[xr - 1] != N) return kLiteRtStatusErrorInvalidArgument;
    const int M = (int)M64;

    size_t nb[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < num_inputs; ++i) {
        if (LiteRtGetTensorBufferSize(inputs[i], &nb[i]) != kLiteRtStatusOk)
            return kLiteRtStatusErrorInvalidArgument;
    }
    size_t ob = 0;
    if (LiteRtGetTensorBufferSize(outputs[0], &ob) != kLiteRtStatusOk)
        return kLiteRtStatusErrorInvalidArgument;
    const bool has_bias = num_inputs >= 4 && nb[3] >= (size_t)N * 4;
    if (num_inputs >= 4 && nb[3] > 0 && !has_bias) return kLiteRtStatusErrorInvalidArgument;
    if (nb[0] < (size_t)M * K * 4 || nb[1] < (size_t)N * (K / 4) ||
        nb[2] < (size_t)N * (K / 64) * 2 || ob < (size_t)M * N * 4)
        return kLiteRtStatusErrorInvalidArgument;

    const size_t nlock = num_inputs;
    void* ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    bool locked[4] = {false, false, false, false};
    for (size_t i = 0; i < nlock; ++i) {
        if (LiteRtLockTensorBuffer(inputs[i], &ptr[i], kLiteRtTensorBufferLockModeRead) !=
            kLiteRtStatusOk) {
            for (size_t j = 0; j < i; ++j)
                if (locked[j]) LiteRtUnlockTensorBuffer(inputs[j]);
            return kLiteRtStatusErrorRuntimeFailure;
        }
        locked[i] = true;
    }
    void* outp = nullptr;
    if (LiteRtLockTensorBuffer(outputs[0], &outp, kLiteRtTensorBufferLockModeWrite) !=
        kLiteRtStatusOk) {
        for (size_t j = 0; j < nlock; ++j)
            if (locked[j]) LiteRtUnlockTensorBuffer(inputs[j]);
        return kLiteRtStatusErrorRuntimeFailure;
    }

    const float* bias = has_bias ? reinterpret_cast<const float*>(ptr[3]) : nullptr;
    qb2w_fc_gemm(reinterpret_cast<const float*>(ptr[0]), reinterpret_cast<const uint8_t*>(ptr[1]),
                 reinterpret_cast<const uint16_t*>(ptr[2]), bias, reinterpret_cast<float*>(outp),
                 M, N, K, op->threads);

    LiteRtUnlockTensorBuffer(outputs[0]);
    for (size_t j = 0; j < nlock; ++j)
        if (locked[j]) LiteRtUnlockTensorBuffer(inputs[j]);
    return kLiteRtStatusOk;
}

Op g_op;

}  // namespace

extern "C" void qb2w_fc_gemm_ref(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                                 const float* bias, float* y, int M, int N, int K) {
    const int kw = K >> 2;
    const int nb = K >> 6;
    for (int m = 0; m < M; ++m) {
        const float* xm = x + (size_t)m * K;
        for (int r = 0; r < N; ++r) {
            const uint8_t* wr = w_packed + (size_t)r * kw;
            const uint16_t* sr = scales_f16 + (size_t)r * nb;
            float acc = bias ? bias[r] : 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wr + (size_t)b * 16;
                const float* xb = xm + 64 * b;
                float blk = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = wb[j];
                    for (int i = 0; i < 4; ++i) {
                        const int code = (byte >> (2 * i)) & 3;
                        blk += xb[4 * j + i] * kQ2Lut[code];
                    }
                }
                acc += fp16_to_f32(sr[b]) * blk;
            }
            y[(size_t)m * N + r] = acc;
        }
    }
}

extern "C" void qb2w_fc_gemm(const float* x, const uint8_t* w_packed, const uint16_t* scales_f16,
                             const float* bias, float* y, int M, int N, int K, int threads) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 64 != 0) return;
    const int nth = threads > 0 ? threads : omp_get_max_threads();
#if defined(__AVX2__) && defined(__FMA__) && !defined(MFA_FORCE_SCALAR)
    if (M == 1)
        gemm_avx2_m1(x, w_packed, scales_f16, bias, y, N, K, nth);
    else
        gemm_avx2_multi(x, w_packed, scales_f16, bias, y, M, N, K, nth);
#elif defined(__aarch64__) && !defined(MFA_FORCE_SCALAR)
    gemm_neon(x, w_packed, scales_f16, bias, y, M, N, K, nth);
#else
    (void)nth;
    qb2w_fc_gemm_ref(x, w_packed, scales_f16, bias, y, M, N, K);
#endif
}

extern "C" void qb2w_fc_kernel(int threads, LiteRtCustomOpKernel* kernel, void** user_data) {
    g_op.threads = threads;
    kernel->Init = Init;
    kernel->GetOutputLayouts = OutLayouts;
    kernel->Run = Run;
    kernel->Destroy = Destroy;
    *user_data = &g_op;
}
