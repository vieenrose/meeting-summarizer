// Native ARM64 parity & microbenchmark harness for split_attn and i8_attn.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "i8_attn.h"
#include "litert/c/litert_tensor_buffer.h"
#include "split_attn.h"

struct LiteRtTensorBufferT {
  void* data;
  size_t size;
};

extern "C" {
LiteRtStatus LiteRtGetTensorBufferSize(LiteRtTensorBuffer tensor_buffer, size_t* size) {
  if (!tensor_buffer || !size) return kLiteRtStatusErrorInvalidArgument;
  *size = tensor_buffer->size;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer tensor_buffer, void** host_mem_addr,
                                    LiteRtTensorBufferLockMode) {
  if (!tensor_buffer || !host_mem_addr) return kLiteRtStatusErrorInvalidArgument;
  *host_mem_addr = tensor_buffer->data;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer) {
  return kLiteRtStatusOk;
}

// Scalar reference symbols compiled with -DMFA_FORCE_SCALAR and renamed.
void split_attn_kernel_ref(int threads, LiteRtCustomOpKernel* kernel, void** user_data);
void split_kv_write_k_ref(const float* slice, int KV, int TS, int d, int n, int start, int8_t* cache,
                          float* scale, int C);
void split_kv_write_v_ref(const float* slice, int KV, int TS, int d, int n, int start, int8_t* cache,
                          float* scale, int C);
void i8_attn_kernel_ref(int threads, LiteRtCustomOpKernel* kernel, void** user_data);
}

namespace {

struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ULL;
  uint32_t next_u32() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
  }
  float uniform(float lo, float hi) {
    return lo + (hi - lo) * ((next_u32() >> 8) * (1.0f / 16777216.0f));
  }
  int8_t i8() { return (int8_t)((int)(next_u32() % 255) - 127); }
};

template <typename Fn>
double bench_median_ms(Fn&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> times(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  std::sort(times.begin(), times.end());
  return times[iters / 2];
}

void run_split_attn_case(const char* name, int KV, int R, int d, int T, int C, int threads,
                         int warmup, int iters) {
  Rng rng;
  const size_t W = (size_t)C + T;
  std::vector<float> q((size_t)KV * R * d);
  std::vector<int8_t> Kc((size_t)KV * C * d);
  std::vector<float> Ks((size_t)KV * C);
  std::vector<int8_t> Vc((size_t)KV * d * C);
  std::vector<float> Vs((size_t)KV * C);
  std::vector<float> sn((size_t)KV * R * T);
  std::vector<float> vn((size_t)KV * d * T);
  std::vector<float> mask((size_t)T * W, -1e9f);
  std::vector<int32_t> meta = {KV, R, d, T, C, 0, 0};
  std::vector<float> out_ref((size_t)KV * R * d, 0.f);
  std::vector<float> out_opt((size_t)KV * R * d, 0.f);

  const float q_scale = 1.0f / std::sqrt((float)d);
  for (auto& x : q) x = rng.uniform(-1.0f, 1.0f) * q_scale;
  for (auto& x : Kc) x = rng.i8();
  for (auto& x : Ks) x = rng.uniform(0.005f, 0.05f);
  for (auto& x : Vc) x = rng.i8();
  for (auto& x : Vs) x = rng.uniform(0.005f, 0.05f);
  for (auto& x : sn) x = rng.uniform(-3.0f, 3.0f);
  for (auto& x : vn) x = rng.uniform(-1.0f, 1.0f);

  // Realistic causal/sliding window mask: for C=512, say 384 visible; for C=32768, say 16384 visible.
  const int vis_c = std::min(C, std::max(128, C / 2));
  for (int t = 0; t < T; ++t) {
    float* m = mask.data() + (size_t)t * W;
    for (int j = 0; j < vis_c; ++j) m[j] = 0.0f;
    for (int u = 0; u <= t; ++u) m[C + u] = 0.0f;
  }

  LiteRtTensorBufferT bufs[9] = {
      {q.data(), q.size() * sizeof(float)},
      {Kc.data(), Kc.size()},
      {Ks.data(), Ks.size() * sizeof(float)},
      {Vc.data(), Vc.size()},
      {Vs.data(), Vs.size() * sizeof(float)},
      {sn.data(), sn.size() * sizeof(float)},
      {vn.data(), vn.size() * sizeof(float)},
      {mask.data(), mask.size() * sizeof(float)},
      {meta.data(), meta.size() * sizeof(int32_t)},
  };
  LiteRtTensorBuffer inputs[9];
  for (int i = 0; i < 9; ++i) inputs[i] = &bufs[i];

  LiteRtTensorBufferT obuf_ref{out_ref.data(), out_ref.size() * sizeof(float)};
  LiteRtTensorBufferT obuf_opt{out_opt.data(), out_opt.size() * sizeof(float)};
  LiteRtTensorBuffer outp_ref = &obuf_ref;
  LiteRtTensorBuffer outp_opt = &obuf_opt;

  LiteRtCustomOpKernel k_ref{}, k_opt{};
  void *ud_ref = nullptr, *ud_opt = nullptr;
  split_attn_kernel_ref(threads, &k_ref, &ud_ref);
  split_attn_kernel(threads, &k_opt, &ud_opt);

  k_ref.Run(ud_ref, 9, inputs, 1, &outp_ref);
  k_opt.Run(ud_opt, 9, inputs, 1, &outp_opt);

  float max_diff = 0.f;
  for (size_t i = 0; i < out_ref.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_opt[i]));
  }

  double ms_ref = bench_median_ms([&]() { k_ref.Run(ud_ref, 9, inputs, 1, &outp_ref); }, warmup, iters);
  double ms_opt = bench_median_ms([&]() { k_opt.Run(ud_opt, 9, inputs, 1, &outp_opt); }, warmup, iters);

  printf("%-36s | th=%d | max|diff|=%.3e | ref=%8.3f ms | opt=%8.3f ms | speedup=%5.2fx\n",
         name, threads, max_diff, ms_ref, ms_opt, ms_ref / ms_opt);
  fflush(stdout);
}

void run_kv_write_case(const char* name, bool is_v, int KV, int TS, int d, int n, int C,
                       int warmup, int iters) {
  Rng rng;
  std::vector<float> slice((size_t)KV * TS * d);
  for (auto& x : slice) x = rng.uniform(-5.0f, 5.0f);

  std::vector<int8_t> cache_ref((size_t)KV * C * d, 0), cache_opt((size_t)KV * C * d, 0);
  std::vector<float> scale_ref((size_t)KV * C, 0.f), scale_opt((size_t)KV * C, 0.f);
  const int start = 1000;

  if (is_v) {
    split_kv_write_v_ref(slice.data(), KV, TS, d, n, start, cache_ref.data(), scale_ref.data(), C);
    split_kv_write_v(slice.data(), KV, TS, d, n, start, cache_opt.data(), scale_opt.data(), C);
  } else {
    split_kv_write_k_ref(slice.data(), KV, TS, d, n, start, cache_ref.data(), scale_ref.data(), C);
    split_kv_write_k(slice.data(), KV, TS, d, n, start, cache_opt.data(), scale_opt.data(), C);
  }

  int max_i8_diff = 0;
  for (size_t i = 0; i < cache_ref.size(); ++i) {
    max_i8_diff = std::max(max_i8_diff, std::abs((int)cache_ref[i] - (int)cache_opt[i]));
  }
  float max_s_diff = 0.f;
  for (size_t i = 0; i < scale_ref.size(); ++i) {
    max_s_diff = std::max(max_s_diff, std::fabs(scale_ref[i] - scale_opt[i]));
  }

  double ms_ref = bench_median_ms([&]() {
    if (is_v) split_kv_write_v_ref(slice.data(), KV, TS, d, n, start, cache_ref.data(), scale_ref.data(), C);
    else split_kv_write_k_ref(slice.data(), KV, TS, d, n, start, cache_ref.data(), scale_ref.data(), C);
  }, warmup, iters);
  double ms_opt = bench_median_ms([&]() {
    if (is_v) split_kv_write_v(slice.data(), KV, TS, d, n, start, cache_opt.data(), scale_opt.data(), C);
    else split_kv_write_k(slice.data(), KV, TS, d, n, start, cache_opt.data(), scale_opt.data(), C);
  }, warmup, iters);

  printf("%-36s | i8_diff=%d scale_diff=%.3e | ref=%8.3f ms | opt=%8.3f ms | speedup=%5.2fx\n",
         name, max_i8_diff, max_s_diff, ms_ref, ms_opt, ms_ref / ms_opt);
  fflush(stdout);
}

void run_i8_attn_case(const char* name, int KV, int R, int d, int T, int C, int threads,
                      int warmup, int iters) {
  Rng rng;
  std::vector<float> q((size_t)KV * R * d);
  std::vector<int8_t> K((size_t)KV * C * d);
  std::vector<int8_t> V((size_t)KV * d * C);
  std::vector<uint8_t> mask((size_t)T * C, 0);
  std::vector<int32_t> param = {0, C, C, 0, 0, 0, 0};
  std::vector<float> mf = {1.0f / std::sqrt((float)d), 0.02f, 3.0f, 0.02f, -2.0f};
  std::vector<int32_t> mi = {KV, R, d, T};
  std::vector<float> out_ref((size_t)KV * R * d, 0.f);
  std::vector<float> out_opt((size_t)KV * R * d, 0.f);

  const float q_scale = 1.0f / std::sqrt((float)d);
  for (auto& x : q) x = rng.uniform(-1.0f, 1.0f) * q_scale;
  for (auto& x : K) x = rng.i8();
  for (auto& x : V) x = rng.i8();

  const int vis_c = std::min(C, std::max(128, C / 2));
  for (int t = 0; t < T; ++t) {
    uint8_t* m = mask.data() + (size_t)t * C;
    for (int j = 0; j < vis_c; ++j) m[j] = 1;
  }

  LiteRtTensorBufferT bufs[7] = {
      {q.data(), q.size() * sizeof(float)},
      {K.data(), K.size()},
      {V.data(), V.size()},
      {mask.data(), mask.size()},
      {param.data(), param.size() * sizeof(int32_t)},
      {mf.data(), mf.size() * sizeof(float)},
      {mi.data(), mi.size() * sizeof(int32_t)},
  };
  LiteRtTensorBuffer inputs[7];
  for (int i = 0; i < 7; ++i) inputs[i] = &bufs[i];

  LiteRtTensorBufferT obuf_ref{out_ref.data(), out_ref.size() * sizeof(float)};
  LiteRtTensorBufferT obuf_opt{out_opt.data(), out_opt.size() * sizeof(float)};
  LiteRtTensorBuffer outp_ref = &obuf_ref;
  LiteRtTensorBuffer outp_opt = &obuf_opt;

  LiteRtCustomOpKernel k_ref{}, k_opt{};
  void *ud_ref = nullptr, *ud_opt = nullptr;
  i8_attn_kernel_ref(threads, &k_ref, &ud_ref);
  i8_attn_kernel(threads, &k_opt, &ud_opt);

  k_ref.Run(ud_ref, 7, inputs, 1, &outp_ref);
  k_opt.Run(ud_opt, 7, inputs, 1, &outp_opt);

  float max_diff = 0.f;
  for (size_t i = 0; i < out_ref.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_opt[i]));
  }

  double ms_ref = bench_median_ms([&]() { k_ref.Run(ud_ref, 7, inputs, 1, &outp_ref); }, warmup, iters);
  double ms_opt = bench_median_ms([&]() { k_opt.Run(ud_opt, 7, inputs, 1, &outp_opt); }, warmup, iters);

  printf("%-36s | th=%d | max|diff|=%.3e | ref=%8.3f ms | opt=%8.3f ms | speedup=%5.2fx\n",
         name, threads, max_diff, ms_ref, ms_opt, ms_ref / ms_opt);
  fflush(stdout);
}

}  // namespace

int main() {
  printf("=== split_attn ===\n");
  run_split_attn_case("split_attn local decode (d=256,C=512)", 2, 4, 256, 1, 512, 2, 3, 15);
  run_split_attn_case("split_attn edge/rem (R=3,T=3,vis=501)", 2, 3, 256, 3, 512, 2, 1, 3);
  run_split_attn_case("split_attn big edge (R=35,T=7,vis=501)", 2, 35, 256, 7, 512, 4, 1, 3);
  run_split_attn_case("split_attn global decode (d=512,C=32k)", 2, 4, 512, 1, 32768, 2, 2, 5);
  run_split_attn_case("split_attn local prefill (d=256,C=512)", 2, 2048, 256, 512, 512, 4, 1, 3);
  run_split_attn_case("split_attn local prefill (d=256,C=512)", 2, 2048, 256, 512, 512, 8, 1, 3);
  run_split_attn_case("split_attn global prefill (d=512,C=32k)", 2, 2048, 512, 512, 32768, 4, 1, 3);
  run_split_attn_case("split_attn global prefill (d=512,C=32k)", 2, 2048, 512, 512, 32768, 8, 1, 3);

  printf("\n=== split_kv_write ===\n");
  run_kv_write_case("split_kv_write_k (d=256,n=512,C=32k)", false, 2, 512, 256, 512, 32768, 2, 5);
  run_kv_write_case("split_kv_write_k (d=512,n=512,C=32k)", false, 2, 512, 512, 512, 32768, 2, 5);
  run_kv_write_case("split_kv_write_v (d=256,n=512,C=32k)", true, 2, 512, 256, 512, 32768, 2, 5);
  run_kv_write_case("split_kv_write_v (d=512,n=512,C=32k)", true, 2, 512, 512, 512, 32768, 2, 5);

  printf("\n=== i8_attn ===\n");
  run_i8_attn_case("i8_attn local decode (d=256,C=512)", 2, 4, 256, 1, 512, 2, 3, 15);
  run_i8_attn_case("i8_attn edge/rem (R=3,T=3,vis=501)", 2, 3, 256, 3, 512, 2, 1, 3);
  run_i8_attn_case("i8_attn big edge (R=35,T=7,vis=501)", 2, 35, 256, 7, 512, 4, 1, 3);
  run_i8_attn_case("i8_attn global decode (d=512,C=32k)", 2, 4, 512, 1, 32768, 2, 2, 5);
  run_i8_attn_case("i8_attn local prefill (d=256,C=512)", 2, 2048, 256, 512, 512, 4, 1, 3);
  run_i8_attn_case("i8_attn local prefill (d=256,C=512)", 2, 2048, 256, 512, 512, 8, 1, 3);
  run_i8_attn_case("i8_attn global prefill (d=512,C=32k)", 2, 2048, 512, 512, 32768, 4, 1, 3);
  run_i8_attn_case("i8_attn global prefill (d=512,C=32k)", 2, 2048, 512, 512, 32768, 8, 1, 3);
  return 0;
}
