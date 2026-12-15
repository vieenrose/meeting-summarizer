// test_qb2w_fc.cc - unit tests + microbenchmark for voxsum.qb2w_fc (2-bit block64 FC).
// Build: cmake -DLITERT_LIB=... tools/litert_fused/mfa5_v8 && ninja test_qb2w_fc
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "litert/c/litert_custom_op_kernel.h"
#include "qb2w_fc.h"

namespace {

int g_failures = 0;
int g_assertions = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        ++g_assertions;                                                   \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

static uint16_t f32_to_fp16(float f) {
    uint32_t b;
    memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;  // not used with our test values
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static inline uint32_t xs32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static void fill_q(uint8_t* w_packed, int N, int K, uint32_t seed) {
    const int8_t tab[4] = {-2, -1, 0, 1};
    const int kw = K / 4;
    uint32_t s = seed ? seed : 1u;
    for (int r = 0; r < N; ++r) {
        for (int j = 0; j < kw; ++j) {
            uint32_t v = xs32(s);
            int8_t q0 = tab[(v >> 0) & 3], q1 = tab[(v >> 2) & 3];
            int8_t q2 = tab[(v >> 4) & 3], q3 = tab[(v >> 6) & 3];
            w_packed[(size_t)r * kw + j] = (uint8_t)((q0 & 3) | ((q1 & 3) << 2) |
                                                    ((q2 & 3) << 4) | ((q3 & 3) << 6));
        }
    }
}

static void fill_x(std::vector<float>& x, int M, int K, uint32_t seed, float amp) {
    uint32_t s = seed ? seed : 7u;
    x.resize((size_t)M * K);
    for (size_t i = 0; i < x.size(); ++i) {
        uint32_t v = xs32(s);
        float u = (float)(int32_t)v / 2147483648.0f;  // [-1, 1)
        x[i] = u * amp;
    }
}

static void fill_scales(std::vector<uint16_t>& sc, int N, int K, uint32_t seed, int mode) {
    static const float normal_sc[4] = {6.103515625e-5f, 0.0001220703125f, 0.00048828125f,
                                       0.0009765625f};
    static const float large_sc[4] = {1.0f, 16.0f, 256.0f, 1024.0f};
    static const float tiny_sc[3] = {6.103515625e-5f, 0.0001220703125f, 0.25f};
    const int nb = K / 64;
    sc.resize((size_t)N * nb);
    uint32_t s = seed ? seed : 3u;
    for (size_t i = 0; i < sc.size(); ++i) {
        uint32_t v = xs32(s);
        float f;
        if (mode == 1) f = large_sc[v & 3];
        else if (mode == 2) f = tiny_sc[v % 3];
        else f = normal_sc[v & 3];
        sc[i] = f32_to_fp16(f);
    }
}

struct Case {
    int M, N, K;
    bool bias;
    int scale_mode;
};

static float run_case(const Case& c, int threads, float* out_max_rel = nullptr) {
    const int M = c.M, N = c.N, K = c.K;
    const int nb = K / 64;
    std::vector<uint8_t> w;
    w.resize((size_t)N * (K / 4));
    fill_q(w.data(), N, K, 12345u + (uint32_t)M * 17 + (uint32_t)K);
    std::vector<float> x;
    fill_x(x, M, K, 999u + (uint32_t)N, 0.0625f);
    std::vector<uint16_t> sc;
    fill_scales(sc, N, K, 555u + (uint32_t)M, c.scale_mode);
    std::vector<float> bias;
    if (c.bias) {
        bias.resize(N);
        uint32_t s = 77u;
        for (int r = 0; r < N; ++r) bias[r] = ((float)(int32_t)xs32(s) / 2147483648.0f) * 0.5f;
    }
    std::vector<float> y((size_t)M * N, 0.0f), yref((size_t)M * N, 0.0f);
    qb2w_fc_gemm(x.data(), w.data(), sc.data(), c.bias ? bias.data() : nullptr, y.data(), M, N, K,
                 threads);
    qb2w_fc_gemm_ref(x.data(), w.data(), sc.data(), c.bias ? bias.data() : nullptr, yref.data(), M,
                     N, K);
    float max_abs = 0.0f, max_rel = 0.0f;
    for (size_t i = 0; i < y.size(); ++i) {
        const float d = std::fabs(y[i] - yref[i]);
        if (!std::isfinite(y[i])) max_abs = INFINITY;
        if (d > max_abs) max_abs = d;
        const float den = std::max(1.0f, std::fabs(yref[i]));
        const float rel = d / den;
        if (rel > max_rel) max_rel = rel;
    }
    if (out_max_rel) *out_max_rel = max_rel;
    printf("  case M=%d N=%d K=%d bias=%d mode=%d thr=%d: max_abs=%.3e max_rel=%.3e (nb=%d)\n",
           M, N, K, (int)c.bias, c.scale_mode, threads, max_abs, max_rel, nb);
    return max_abs;
}

static void test_parity() {
    printf("[TEST] qb2w_fc scalar vs SIMD parity\n");
    // M sweep (decode M=1 + prefill M>1 paths).
    for (int M : {1, 2, 7, 16, 64, 128}) {
        for (int b : {0, 1}) {
            Case c{M, 17, 256, b != 0, 0};
            float absd = run_case(c, 4);
            CHECK(absd < 1e-5f);
        }
    }
    // N sweep (including nr=1/2/3/4 row-tail paths in AVX2 kernels).
    for (int N : {1, 17, 64, 2560, 10240}) {
        Case c{3, N, 256, true, 0};
        float absd = run_case(c, 4);
        CHECK(absd < 1e-5f);
    }
    // K sweep (multiple of 64, block64 unpack across all 8 vectors).
    for (int K : {64, 256, 2560, 10240}) {
        Case c{3, 17, K, true, 0};
        float absd = run_case(c, 4);
        CHECK(absd < 1e-5f);
    }
    // Larger realistic shapes.
    {
        Case c{16, 64, 2560, true, 0};
        CHECK(run_case(c, 8) < 1e-5f);
    }
    {
        Case c{64, 32, 10240, false, 2};
        CHECK(run_case(c, 8) < 1e-5f);
    }
    {
        Case c{128, 17, 2560, true, 0};
        CHECK(run_case(c, 8) < 1e-5f);
    }
    // Large fp16 scales: relative parity (magnitudes are O(1e3)).
    {
        Case c{2, 17, 64, true, 1};
        float rel = 0.0f;
        float absd = run_case(c, 4, &rel);
        printf("  large-scale case: max_abs=%.3e max_rel=%.3e\n", absd, rel);
        CHECK(rel < 1e-5f);
    }
    // Multi-thread OpenMP parity (1, 4, 8 threads) and output equality.
    {
        const int M = 4, N = 2560, K = 2560;
        std::vector<uint8_t> w((size_t)N * (K / 4));
        fill_q(w.data(), N, K, 4242u);
        std::vector<float> x;
        fill_x(x, M, K, 99u, 0.0625f);
        std::vector<float> bias(N, 0.0f);
        for (int r = 0; r < N; ++r) bias[r] = (r % 7 - 3) * 0.01f;
        std::vector<uint16_t> sc;
        fill_scales(sc, N, K, 31337u, 0);
        std::vector<float> yref((size_t)M * N, 0.0f);
        qb2w_fc_gemm_ref(x.data(), w.data(), sc.data(), bias.data(), yref.data(), M, N, K);
        std::vector<float> y1((size_t)M * N), y4((size_t)M * N), y8((size_t)M * N);
        qb2w_fc_gemm(x.data(), w.data(), sc.data(), bias.data(), y1.data(), M, N, K, 1);
        qb2w_fc_gemm(x.data(), w.data(), sc.data(), bias.data(), y4.data(), M, N, K, 4);
        qb2w_fc_gemm(x.data(), w.data(), sc.data(), bias.data(), y8.data(), M, N, K, 8);
        float m1 = 0, m4 = 0, m8 = 0;
        for (size_t i = 0; i < y1.size(); ++i) {
            m1 = std::max(m1, std::fabs(y1[i] - yref[i]));
            m4 = std::max(m4, std::fabs(y4[i] - yref[i]));
            m8 = std::max(m8, std::fabs(y8[i] - yref[i]));
        }
        printf("  threads 1/4/8 max_abs vs ref: %.3e %.3e %.3e\n", m1, m4, m8);
        CHECK(m1 < 1e-5f && m4 < 1e-5f && m8 < 1e-5f);
        CHECK(memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0);
        CHECK(memcmp(y1.data(), y8.data(), y1.size() * sizeof(float)) == 0);
    }
}

static void test_kernel_metadata() {
    printf("[TEST] qb2w_fc kernel registration/layout rules\n");
    LiteRtCustomOpKernel k{};
    void* ud = nullptr;
    qb2w_fc_kernel(4, &k, &ud);
    CHECK(k.Init && k.GetOutputLayouts && k.Run && k.Destroy && ud != nullptr);
    LiteRtLayout in[3]{}, out[1]{};
    in[0].rank = 3;
    in[0].dimensions[0] = 1;
    in[0].dimensions[1] = 7;
    in[0].dimensions[2] = 256;
    in[1].rank = 2;
    in[1].dimensions[0] = 64;
    in[1].dimensions[1] = 256 / 4;
    in[2].rank = 2;
    in[2].dimensions[0] = 64;
    in[2].dimensions[1] = 256 / 64;
    CHECK(k.GetOutputLayouts(ud, 3, in, 1, out) == kLiteRtStatusOk);
    CHECK(out[0].rank == 3);
    CHECK(out[0].dimensions[0] == 1 && out[0].dimensions[1] == 7 && out[0].dimensions[2] == 64);
    CHECK(k.GetOutputLayouts(ud, 2, in, 1, out) == kLiteRtStatusErrorInvalidArgument);
    CHECK(k.GetOutputLayouts(ud, 3, in, 2, out) == kLiteRtStatusErrorInvalidArgument);
}

static void bench_one(const char* name, int M, int N, int K, int threads, int iters) {
    const int nb = K / 64;
    std::vector<uint8_t> w((size_t)N * (K / 4));
    fill_q(w.data(), N, K, 1u);
    std::vector<float> x;
    fill_x(x, M, K, 2u, 0.0625f);
    std::vector<uint16_t> sc;
    fill_scales(sc, N, K, 3u, 0);
    std::vector<float> y((size_t)M * N, 0.0f);
    qb2w_fc_gemm(x.data(), w.data(), sc.data(), nullptr, y.data(), M, N, K, threads);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
        qb2w_fc_gemm(x.data(), w.data(), sc.data(), nullptr, y.data(), M, N, K, threads);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double bytes = (double)M * K * 4.0 + (double)M * N * 4.0 +
                         (double)N * (K / 4) + (double)N * nb * 2.0;
    const double gbs = bytes / (ms * 1e-3) / 1e9;
    printf("  %-8s M=%-3d N=%-5d K=%-5d thr=%d: %8.2f ms  %7.2f GB/s\n", name, M, N, K, threads, ms,
           gbs);
}

static void test_bench() {
    printf("[TEST] qb2w_fc microbenchmark (decode M=1, prefill M=128)\n");
    const int thr = 8;
    bench_one("decode", 1, 2560, 10240, thr, 7);
    bench_one("decode", 1, 10240, 2560, thr, 7);
    bench_one("prefill", 128, 2560, 10240, thr, 3);
    bench_one("prefill", 128, 10240, 2560, thr, 3);
    int mt = 1;
#ifdef _OPENMP
    mt = omp_get_max_threads();
#endif
    printf("  (OpenMP max threads on this host: %d)\n", mt);
}

}  // namespace

int main() {
    test_kernel_metadata();
    test_parity();
    test_bench();
    printf("\nSummary: %d assertions, %d failures\n", g_assertions, g_failures);
    return g_failures == 0 ? 0 : 1;
}
