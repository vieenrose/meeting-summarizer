// voxsum.i8_attention: fused attention over the int8 KV cache of Google's Gemma-4 mobile graph.
//
// Replaces runtime_bmm(q,K) -> SELECT_V2(mask) -> SOFTMAX -> runtime_bmm(P,V) (see
// tools/litert_fused/rewrite_mobile_attention.py). Only the live columns are touched: mask true
// and column < param[2]; nothing of the size of the cache is allocated (scores are kept for a
// batch of rows, keys and values are converted per task), so neither the XNNPACK workspaces that
// grow with ctx^2 nor a float copy of the cache exist: the op runs at a 64k cache.
// Rows t >= param[1] - param[0] (padding of a partial prefill chunk) produce zeros.
//
// Inputs : 0 q      (1,KV,R,d) f32      row r belongs to token r % T
//          1 K      (1,KV,C,d) int8     per-tensor scale/zero in meta_f
//          2 V      (1,KV,d,C) int8     transposed: column j of row x is V[x*C + j]
//          3 mask   (1,1,T,C)  bool
//          4 param  (1,1,1,7)  int32    [start, end, end, ...]
//          5 meta_f [beta, k_scale, k_zero, v_scale, v_zero]
//          6 meta_i [KV, R, d, T]
// Output : 0 ctx    (1,KV,R,d) f32
//
// Masked columns are excluded from the softmax (the graph selects a large negative value,
// whose exp underflows to 0). Sums and the output are accumulated in double: the next layers
// quantize their input on static int8 ranges, and a reimplemented attention must stay close
// to the reference for the argmax to agree (lesson of vieenrose/LiteRT turboquant-tq3). The
// dot products run in float (vectorized) over chunks summed in double; the softmax normalizer is
// kept in double.
#include "i8_attn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "litert/c/litert_tensor_buffer.h"

namespace {

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// C[u][v] = sum_k A[u][k] * B[v][k] for a tile of mu <= 4 rows of A and nv <= 4 rows of B
// (both row-major along k). Used for q.K^T and P.V^T, whose reduction dims are contiguous.
// Partial sums run in float over chunks of KC elements and are added in double: a plain float
// accumulation over a 4k-column P.V^T flips near-tied argmaxes of the next layers (measured on
// E4B: greedy output differs from the unfused graph at token 44; chunked: identical).
static constexpr int KC = 64;
static inline void dot_tile(const float* A, size_t lda, int mu, const float* B, size_t ldb, int nv,
                            int k, float out[4][4]) {
  double acc[4][4] = {};
#if defined(__aarch64__)
  if (mu == 4 && nv == 4 && (k & 3) == 0) {
    for (int x0 = 0; x0 < k; x0 += KC) {
      const int x1 = std::min(k, x0 + KC);
      float32x4_t c[4][4];
      for (int u = 0; u < 4; ++u) for (int v = 0; v < 4; ++v) c[u][v] = vdupq_n_f32(0.f);
      for (int x = x0; x < x1; x += 4) {
        float32x4_t a[4], b[4];
        for (int u = 0; u < 4; ++u) a[u] = vld1q_f32(A + u * lda + x);
        for (int v = 0; v < 4; ++v) b[v] = vld1q_f32(B + v * ldb + x);
        for (int u = 0; u < 4; ++u)
          for (int v = 0; v < 4; ++v) c[u][v] = vfmaq_f32(c[u][v], a[u], b[v]);
      }
      for (int u = 0; u < 4; ++u) for (int v = 0; v < 4; ++v) acc[u][v] += vaddvq_f32(c[u][v]);
    }
    for (int u = 0; u < 4; ++u) for (int v = 0; v < 4; ++v) out[u][v] = (float)acc[u][v];
    return;
  }
#endif
  for (int u = 0; u < mu; ++u)
    for (int v = 0; v < nv; ++v) {
      const float* a = A + u * lda;
      const float* b = B + v * ldb;
      for (int x0 = 0; x0 < k; x0 += KC) {
        const int x1 = std::min(k, x0 + KC);
        float part = 0.f;
#pragma omp simd reduction(+ : part)
        for (int x = x0; x < x1; ++x) part += a[x] * b[x];
        acc[u][v] += part;
      }
      out[u][v] = (float)acc[u][v];
    }
}

struct Op {
  int threads = 0;
};

// What was read from each KV cache since the last i8_attn_uses (see i8_attn.h).
std::vector<I8AttnUse> g_uses;
static void note_use(const void* K, const void* V, int KV, int d, int C, int lo, int hi) {
  for (auto& u : g_uses)
    if (u.k == K) {
      u.v = V; u.kv = KV; u.d = d; u.c = C;
      if (lo < hi) {
        if (u.lo >= u.hi) { u.lo = lo; u.hi = hi; }
        else { u.lo = std::min(u.lo, lo); u.hi = std::max(u.hi, hi); }
      }
      return;
    }
  g_uses.push_back({K, V, KV, d, C, lo, hi});
}

LiteRtStatus Init(void*, const void*, size_t) { return kLiteRtStatusOk; }

LiteRtStatus OutLayouts(void*, size_t num_inputs, const LiteRtLayout* in, size_t num_outputs,
                        LiteRtLayout* out) {
  if (num_inputs < 1 || num_outputs != 1) return kLiteRtStatusErrorInvalidArgument;
  out[0] = in[0];                       // ctx has the shape of q
  return kLiteRtStatusOk;
}

LiteRtStatus Destroy(void*) { return kLiteRtStatusOk; }

LiteRtStatus Run(void* user_data, size_t num_inputs, const LiteRtTensorBuffer* inputs,
                 size_t num_outputs, LiteRtTensorBuffer* outputs) {
  if (num_inputs != 7 || num_outputs != 1) {
    fprintf(stderr, "i8_attention: %zu inputs, %zu outputs\n", num_inputs, num_outputs);
    return kLiteRtStatusErrorInvalidArgument;
  }
  const Op* op = static_cast<const Op*>(user_data);
  size_t nb[7], ob;
  void* p[7];
  void* po;
  for (int i = 0; i < 7; ++i) {
    if (LiteRtGetTensorBufferSize(inputs[i], &nb[i]) != kLiteRtStatusOk ||
        LiteRtLockTensorBuffer(inputs[i], &p[i], kLiteRtTensorBufferLockModeRead) != kLiteRtStatusOk) {
      fprintf(stderr, "i8_attention: cannot lock input %d\n", i);
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  if (LiteRtGetTensorBufferSize(outputs[0], &ob) != kLiteRtStatusOk ||
      LiteRtLockTensorBuffer(outputs[0], &po, kLiteRtTensorBufferLockModeWrite) != kLiteRtStatusOk)
    return kLiteRtStatusErrorRuntimeFailure;

  const float* q = (const float*)p[0];
  const int8_t* K = (const int8_t*)p[1];
  const int8_t* V = (const int8_t*)p[2];
  const uint8_t* mask = (const uint8_t*)p[3];
  const int32_t* param = (const int32_t*)p[4];
  const float* mf = (const float*)p[5];
  const int32_t* mi = (const int32_t*)p[6];
  float* out = (float*)po;
  const int KV = mi[0], R = mi[1], d = mi[2], T = mi[3];
  const int C = (int)(nb[3] / (size_t)T);
  LiteRtStatus st = kLiteRtStatusOk;
  if ((size_t)KV * C * d > nb[1] || (size_t)KV * d * C > nb[2] || (size_t)KV * R * d * 4 > nb[0] ||
      ob < (size_t)KV * R * d * 4) {
    st = kLiteRtStatusErrorInvalidArgument;
    fprintf(stderr, "i8_attention: sizes q %zu K %zu V %zu mask %zu param %zu mf %zu mi %zu out %zu; KV %d R %d d %d T %d C %d\n",
            nb[0], nb[1], nb[2], nb[3], nb[4], nb[5], nb[6], ob, KV, R, d, T, C);
  } else {
    const int end = param[2] > 0 ? std::min(param[2], C) : C;
    const float beta = mf[0], ks = mf[1], kz = mf[2], vs = mf[3], vz = mf[4];
    const int rows = KV * R;
    // Rows past the tokens of this call (a partial prefill chunk) are padding: their output is
    // never used, and with position 0 they would pull column 0 into a sliding window.
    // (MFA_PAD_ROWS=1 computes them as before, for a value-for-value comparison with the old op.)
    static const bool pad_rows = getenv("MFA_PAD_ROWS") != nullptr;
    const int live = (!pad_rows && param[1] > param[0]) ? std::min(T, param[1] - param[0]) : T;
    // visible column range of each token row (causal or sliding window: contiguous)
    std::vector<int> lo(T, 0), hi(T, 0);
    for (int t = 0; t < live; ++t) {
      const uint8_t* m = mask + (size_t)t * C;
      int a = 0, b = end;
      while (a + 8 <= b) {            // a window mask starts with up to ctx zero bytes
        uint64_t w; memcpy(&w, m + a, 8);
        if (w) break;
        a += 8;
      }
      while (a < b && !m[a]) ++a;
      while (b > a && !m[b - 1]) --b;
      lo[t] = a; hi[t] = b;
    }
    // Blocks of RB rows of one KV head share every K/V row they read. Within a block the column
    // range is the union of the rows' ranges; masked columns are dropped at the softmax.
    const int RB = 4, JB = 256, XB = 8, RG = 8;   // RG: row blocks per task
    const int nrb = (R + RB - 1) / RB;
    std::vector<int> blo(nrb), bhi(nrb);          // the same for every KV head
    int jlo = C, jhi = 0;
    for (int rb = 0; rb < nrb; ++rb) {
      int a = C, b = 0;
      for (int r = rb * RB; r < std::min(R, rb * RB + RB); ++r) {
        const int t = r % T;
        if (lo[t] < hi[t]) { a = std::min(a, lo[t]); b = std::max(b, hi[t]); }
      }
      if (b <= a) a = b = 0;
      else { jlo = std::min(jlo, a); jhi = std::max(jhi, b); }
      blo[rb] = a; bhi[rb] = b;
    }
    if (jhi < jlo) jlo = jhi = 0;
    note_use(K, V, KV, d, C, jlo, jhi);
    std::vector<double> sums(rows, 0.0);
    // Few rows (decode: one token) gain nothing from many threads on a short cache, and every
    // extra OpenMP thread competes with XNNPACK's own pool between ops; prefill rows, and a
    // decode step over a long cache, use them all.
    const int all = op->threads > 0 ? op->threads : omp_get_max_threads();
    const int nth = (rows <= 32 && jhi - jlo <= 8192) ? std::min(2, all) : all;
    // Nothing of the size of the cache is allocated. The rows are processed in batches of row
    // blocks whose scores (batch rows x batch columns) stay under S_BYTES; the int8 keys and
    // values are converted to float (zero point removed) per task into a per-thread buffer:
    // JB key rows, or XB value rows over the batch columns. The arithmetic is the one of the
    // version that converted the whole cache per call, value for value.
    const size_t S_BYTES = (size_t)32 << 20;
    static std::vector<float> scratch;   // scores, then probabilities (Run is not reentrant)
    const int nxb = (d + XB - 1) / XB;
    for (int rb0 = 0; rb0 < nrb;) {
      // batch [rb0, rb1): columns [c0, c1), 4-aligned
      int c0 = C, c1 = 0, rb1 = rb0;
      while (rb1 < nrb) {
        int n0 = c0, n1 = c1;
        if (blo[rb1] < bhi[rb1]) { n0 = std::min(c0, blo[rb1] & ~3); n1 = std::max(c1, std::min(C, (bhi[rb1] + 3) & ~3)); }
        if (rb1 > rb0 && n1 > n0 && (size_t)KV * (rb1 + 1 - rb0) * RB * (n1 - n0) * 4 > S_BYTES) break;
        c0 = n0; c1 = n1; ++rb1;
      }
      const int r_lo = rb0 * RB, r_hi = std::min(R, rb1 * RB), nr_b = r_hi - r_lo;
      if (c1 <= c0) {                     // nothing visible: zero output
        for (int h = 0; h < KV; ++h)
          memset(out + ((size_t)h * R + r_lo) * d, 0, (size_t)nr_b * d * 4);
        rb0 = rb1;
        continue;
      }
      const int W = c1 - c0;
      scratch.resize(std::max(scratch.size(), (size_t)KV * nr_b * W));
      float* const S = scratch.data();    // row (h, r) at S + (h*nr_b + r - r_lo)*W, column j at [j - c0]
      const int jb0 = c0 / JB, jb1 = (c1 + JB - 1) / JB;
      const int nrg = (rb1 - rb0 + RG - 1) / RG;
      // phase 1: scores, tasks = (head, block of JB columns, RG row blocks); 4x4 tiles
#pragma omp parallel num_threads(nth)
      {
        static thread_local std::vector<float> kf;
        kf.resize((size_t)JB * d);
#pragma omp for schedule(dynamic)
        for (int task = 0; task < KV * (jb1 - jb0) * nrg; ++task) {
          const int rg = task % nrg, hj = task / nrg;
          const int h = hj / (jb1 - jb0), jb = jb0 + hj % (jb1 - jb0);
          const int u0 = std::max(c0, jb * JB), u1 = std::min(c1, jb * JB + JB);
          bool conv = false;
          for (int rb = rb0 + rg * RG; rb < std::min(rb1, rb0 + rg * RG + RG); ++rb) {
            const int j0 = std::max(blo[rb], jb * JB), j1 = std::min(bhi[rb], jb * JB + JB);
            if (j0 >= j1) continue;
            if (!conv) {
              for (int j = u0; j < u1; ++j) {
                const int8_t* kr = K + ((size_t)h * C + j) * d;
                float* f = kf.data() + (size_t)(j - u0) * d;
                for (int x = 0; x < d; ++x) f[x] = (float)kr[x] - kz;
              }
              conv = true;
            }
            const int r0 = rb * RB, nr = std::min(R, r0 + RB) - r0;
            const float* qb = q + ((size_t)h * R + r0) * d;
            for (int j = j0; j < j1; j += 4) {
              const int nj = std::min(4, j1 - j);
              float tile[4][4];
              dot_tile(qb, d, nr, kf.data() + (size_t)(j - u0) * d, d, nj, d, tile);
              for (int u = 0; u < nr; ++u) {
                float* Sr = S + ((size_t)h * nr_b + r0 - r_lo + u) * W + (j - c0);
                for (int v = 0; v < nj; ++v) Sr[v] = beta * ks * tile[u][v];
              }
            }
          }
        }
      }
      // phase 2: softmax per row over its visible columns; the normalizer in double
#pragma omp parallel for schedule(static) num_threads(nth)
      for (int i = 0; i < KV * nr_b; ++i) {
        const int h = i / nr_b, r = r_lo + i % nr_b, t = r % T, rb = r / RB;
        const int a = blo[rb], b = bhi[rb];
        float* Sr = S + (size_t)i * W - c0;       // indexed by absolute column
        const uint8_t* m = mask + (size_t)t * C;
        float mx = -INFINITY;
        for (int j = lo[t]; j < hi[t]; ++j) if (m[j]) mx = std::max(mx, Sr[j]);
        double sum = 0.0;
        // phase 3 reads 4-aligned ranges: zero the margins around [a, b)
        for (int j = a & ~3; j < a; ++j) Sr[j] = 0.f;
        for (int j = b; j < std::min(C, (b + 3) & ~3); ++j) Sr[j] = 0.f;
        for (int j = a; j < b; ++j) {
          const float pj = (j >= lo[t] && j < hi[t] && m[j]) ? expf(Sr[j] - mx) : 0.f;
          Sr[j] = pj;
          sum += pj;
        }
        sums[h * R + r] = sum;
      }
      // phase 3: P.Vf^T (Vf centred), tasks = (head, block of XB dims, RG row blocks)
#pragma omp parallel num_threads(nth)
      {
        static thread_local std::vector<float> vf;
        vf.resize(std::max(vf.size(), (size_t)XB * W));
#pragma omp for schedule(dynamic)
        for (int task = 0; task < KV * nxb * nrg; ++task) {
          const int rg = task % nrg, hx = task / nrg;
          const int h = hx / nxb, xb = hx % nxb;
          const int x0 = xb * XB, x1 = std::min(d, x0 + XB);
          const int g0 = rb0 + rg * RG, g1 = std::min(rb1, g0 + RG);
          int v0 = C, v1 = 0;                          // columns this group reads
          for (int rb = g0; rb < g1; ++rb)
            if (blo[rb] < bhi[rb]) { v0 = std::min(v0, blo[rb] & ~3); v1 = std::max(v1, std::min(C, (bhi[rb] + 3) & ~3)); }
          for (int x = x0; x < x1 && v0 < v1; ++x) {
            const int8_t* vr = V + ((size_t)h * d + x) * C;
            float* f = vf.data() + (size_t)(x - x0) * W - c0;
            for (int j = v0; j < v1; ++j) f[j] = (float)vr[j] - vz;
          }
          for (int rb = g0; rb < g1; ++rb) {
            const int a = blo[rb], b = bhi[rb];
            const int r0 = rb * RB, nr = std::min(R, r0 + RB) - r0;
            const int k0 = a & ~3;                     // aligned start; P is 0 outside [a, b)
            const int k1 = std::min(C, (b + 3) & ~3);
            for (int x = x0; x < x1; x += 4) {
              const int nx = std::min(4, x1 - x);
              float tile[4][4];
              if (k1 > k0)
                dot_tile(S + ((size_t)h * nr_b + r0 - r_lo) * W + (k0 - c0), W, nr,
                         vf.data() + (size_t)(x - x0) * W + (k0 - c0), W, nx, k1 - k0, tile);
              for (int u = 0; u < nr; ++u) {
                const int i = h * R + r0 + u;
                for (int v = 0; v < nx; ++v)
                  out[(size_t)i * d + x + v] = (k1 > k0 && sums[i] > 0.0) ? (float)((double)tile[u][v] * (double)vs / sums[i]) : 0.f;
              }
            }
          }
        }
      }
      rb0 = rb1;
    }
  }
  for (int i = 0; i < 7; ++i) LiteRtUnlockTensorBuffer(inputs[i]);
  LiteRtUnlockTensorBuffer(outputs[0]);
  return st;
}

Op g_op;

}  // namespace

extern "C" int i8_attn_uses(I8AttnUse* out, int cap) {
  int n = 0;
  for (auto& u : g_uses) {
    if (n < cap) out[n++] = u;
    u.lo = u.hi = 0;
  }
  return n;
}

extern "C" void i8_attn_kernel(int threads, LiteRtCustomOpKernel* kernel, void** user_data) {
  g_op.threads = threads;
  kernel->Init = Init;
  kernel->GetOutputLayouts = OutLayouts;
  kernel->Run = Run;
  kernel->Destroy = Destroy;
  *user_data = &g_op;
}
