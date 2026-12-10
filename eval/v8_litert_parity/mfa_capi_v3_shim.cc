// mfa_capi_v3_shim.cc - thin extern "C" ABI over mfa5_v8 (PR #10) for the Prime8 LiteRT parity harness.
//
// Why: mfa5_v8's libmfa.so only exports the low-level C ABI (mfa_open / mfa_prefill / mfa_step / ...).
// `Engine::set_vocab_pieces`, `Engine::set_vocab_text_pieces`, `make_brief500_v3_config()` and the
// mode-scoped `OutputGuard` (BRIEF_500 v3 guard, TITLE, RAG_QA) are C++ only. This file is compiled TOGETHER
// with the unmodified mfa5_v8 sources into `libmfa_parity.so` (see build_shim.sh) and exports them with a
// plain C ABI so Python (ctypes) can drive them. Nothing under tools/litert_fused/mfa5_v8 is edited.
//
// Decode loop: a copy of Engine::generate(ids, GenerateConfig) built only from the public Engine API
// (prefill_prefix + step) and mfa::OutputGuard, with ONE addition: an optional final-logit softcap
// (30 * tanh(x / 30)) applied BEFORE the guards. The LiteRT export has no softcap and Engine::generate()
// guards operate on raw logits, whereas the Python reference (dry_mfa_v3.py on the HF model) guards softcapped
// logits; softcap = 0 reproduces Engine::generate() exactly.
//
// Mode isolation (the contract this harness verifies): make_brief500_v3_config() is applied ONLY for
// mode == 0 (SUMMARY_BRIEF_500). TITLE (1) and RAG_QA (2) get a plain GenerateConfig, so brief_guard.v3,
// dry.brief_v3_breakers, the c_live ramp and the timestamp FSM are never enabled there.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "mfa_engine.h"
#include "mfa_guards.h"

namespace {

thread_local std::string g_err;

struct Handle {
    std::unique_ptr<mfa::Engine> e;
    bool pieces_set = false;
    bool text_set = false;
    int vocab = 0;
    std::atomic<bool> cancel{false};
    mfa::VocabTable vt;  // Engine's VocabTable is private: same class, same set_pieces/set_text_pieces calls
};

struct VocabHandle {
    mfa::VocabTable vt;
};

struct GuardHandle {
    mfa::OutputGuard guard;
    mfa::GenerateConfig cfg;
    VocabHandle* vh = nullptr;
};

std::vector<std::string> to_strings(int n, const char* const* p, const int* len) {
    std::vector<std::string> v;
    v.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v.emplace_back(p[i] ? p[i] : "", p[i] ? static_cast<size_t>(len[i]) : 0u);
    return v;
}

// Single source of truth for the per-mode GenerateConfig (used by mfap_generate AND mfap_describe_config).
mfa::GenerateConfig build_cfg(int mode, int use_v3, int eos) {
    mfa::GenerateConfig c;
    if (mode == 0) {
        if (use_v3) {
            c = mfa::make_brief500_v3_config(eos);
        } else {
            c.mode = mfa::TaskMode::SUMMARY_BRIEF_500;  // legacy guards (c_live ramp + timestamp FSM)
        }
    } else if (mode == 1) {
        c.mode = mfa::TaskMode::TITLE;
    } else {
        c.mode = mfa::TaskMode::RAG_QA;
    }
    c.eos_token_id = eos;
    return c;
}

int sample(const float* lg, int V, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 0.f || top_k == 1) return static_cast<int>(std::max_element(lg, lg + V) - lg);
    std::vector<int> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[static_cast<size_t>(i)] = i;
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize(static_cast<size_t>(k));
    std::vector<double> p(static_cast<size_t>(k));
    double mx = lg[idx[0]], sum = 0;
    for (int i = 0; i < k; ++i) { p[static_cast<size_t>(i)] = std::exp((lg[idx[static_cast<size_t>(i)]] - mx) / temp); sum += p[static_cast<size_t>(i)]; }
    for (auto& x : p) x /= sum;
    int keep = k;
    if (top_p > 0.f && top_p < 1.f) {
        double c = 0;
        for (int i = 0; i < k; ++i) { c += p[static_cast<size_t>(i)]; if (c >= top_p) { keep = i + 1; break; } }
    }
    std::discrete_distribution<int> d(p.begin(), p.begin() + keep);
    return idx[static_cast<size_t>(d(rng))];
}

}  // namespace

extern "C" {

typedef struct {
    int prefilled, reused, generated;
    double prefill_s, decode_s;
    char reason[16];
    int mode, v3_enabled, softcap_applied;
} mfap_stats;

const char* mfap_abi_version() { return "mfap-1"; }
const char* mfap_last_error() { return g_err.c_str(); }

// ---- engine ---------------------------------------------------------------------------------------------
void* mfap_open(const char* dir, const char* main, int ctx, int threads, const char* cache) {
    try {
        auto* h = new Handle();
        h->e.reset(new mfa::Engine(dir, main, ctx, threads, cache ? cache : "", 0));
        h->vocab = h->e->vocab();
        return h;
    } catch (std::exception& ex) {
        g_err = ex.what();
        return nullptr;
    }
}
void mfap_close(void* h) { delete static_cast<Handle*>(h); }
int mfap_vocab(void* h) { return static_cast<Handle*>(h)->vocab; }
int mfap_context(void* h) { return static_cast<Handle*>(h)->e->context(); }
void mfap_cancel(void* h) { static_cast<Handle*>(h)->cancel = true; }
int mfap_vocab_text_set(void* h) { return static_cast<Handle*>(h)->text_set ? 1 : 0; }

// Engine::set_vocab_pieces(pieces) + Engine::set_vocab_text_pieces(texts, flags).
// n <= engine vocab (padded with empty / flags 0). flags bit0 = special, bit1 = byte-fallback.
int mfap_set_vocab_text_pieces(void* hp, int n, const char* const* pieces, const int* plens,
                               const char* const* texts, const int* tlens, const uint8_t* flags) {
    try {
        auto* h = static_cast<Handle*>(hp);
        if (n <= 0 || n > h->vocab) { g_err = "vocab upload: n=" + std::to_string(n) + " vs engine vocab " + std::to_string(h->vocab); return -1; }
        auto pv = to_strings(n, pieces, plens), tv = to_strings(n, texts, tlens);
        std::vector<uint8_t> fv(flags, flags + n);
        pv.resize(static_cast<size_t>(h->vocab));
        tv.resize(static_cast<size_t>(h->vocab));
        fv.resize(static_cast<size_t>(h->vocab), 0);
        h->vt.set_pieces(pv);
        h->vt.set_text_pieces(tv, fv);
        h->e->set_vocab_pieces(std::move(pv));
        h->e->set_vocab_text_pieces(std::move(tv), std::move(fv));
        h->pieces_set = h->text_set = true;
        return 0;
    } catch (std::exception& ex) {
        g_err = ex.what();
        return -1;
    }
}

// Per-mode config view (no model needed). out[16]:
// 0 mode 1 v3.enabled 2 dry.brief_v3_breakers 3 period_ramp 4 ts_fsm 5 dry.mult*1000 6 dry.last_n
// 7 max_h2 8 ramp_start 9 ramp_end 10 hard_stop 11 dup_ngram 12 max_new 13 top_k 14 eos 15 title_max_tokens
int mfap_describe_config(int mode, int use_v3, int eos, int32_t* out) {
    const mfa::GenerateConfig c = build_cfg(mode, use_v3, eos);
    out[0] = static_cast<int32_t>(c.mode);
    out[1] = c.brief_guard.v3.enabled;
    out[2] = c.dry.brief_v3_breakers;
    out[3] = c.brief_guard.enable_period_eos_ramp;
    out[4] = c.brief_guard.enable_timestamp_fsm;
    out[5] = static_cast<int32_t>(std::lround(c.dry.multiplier * 1000.0));
    out[6] = c.dry.penalty_last_n;
    out[7] = c.brief_guard.v3.max_h2;
    out[8] = c.brief_guard.v3.ramp_start;
    out[9] = c.brief_guard.v3.ramp_end;
    out[10] = c.brief_guard.v3.hard_stop;
    out[11] = c.brief_guard.v3.dup_ngram;
    out[12] = c.max_new;
    out[13] = c.top_k;
    out[14] = c.eos_token_id;
    out[15] = c.title_max_tokens;
    return 16;
}

// ---- decode ---------------------------------------------------------------------------------------------
// Returns #generated tokens (stop token excluded), -1 error (mfap_last_error), -2 contract violation:
// SUMMARY_BRIEF_500 v3 (or TITLE) before mfap_set_vocab_text_pieces().
int mfap_generate(void* hp, int mode, int use_v3, const int* ids, int n, int max_new, float temp, int top_k,
                  float top_p, unsigned seed, int eos, const int* stops, int nstops, float softcap, int* out,
                  int out_cap, mfap_stats* st) {
    try {
        auto* h = static_cast<Handle*>(hp);
        mfa::Engine& e = *h->e;
        if (mode < 0 || mode > 2 || n < 2) { g_err = "bad mode/prompt"; return -1; }
        const bool v3 = (mode == 0) && use_v3;
        if (v3 && !h->text_set) { g_err = "SUMMARY_BRIEF_500 v3 requires set_vocab_text_pieces() first"; return -2; }
        if (mode == 1 && !h->pieces_set) { g_err = "TITLE needs set_vocab_pieces() (newline stop)"; return -2; }
        mfa::GenerateConfig cfg = build_cfg(mode, use_v3, eos);
        cfg.max_new = max_new;
        cfg.temp = temp;
        cfg.top_k = top_k;
        cfg.top_p = top_p;
        cfg.seed = seed;
        cfg.stop_token_ids.assign(stops, stops + nstops);
        if (n >= e.context()) { g_err = "prompt of " + std::to_string(n) + " tokens, cache " + std::to_string(e.context()); return -1; }

        mfa::OutputGuard guard;
        guard.reset(cfg, h->vt);
        const int eff_max_new = std::min(guard.effective_max_new(), out_cap);
        h->cancel = false;
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double t0 = now();
        const int reuse = e.prefill_prefix(std::vector<int>(ids, ids + n));
        const double t1 = now();
        std::vector<float> lg(static_cast<size_t>(h->vocab));
        std::mt19937 rng(seed);
        const std::vector<int> stop_v(stops, stops + nstops);
        const char* reason = "length";
        int gen = 0, tok = ids[n - 1], pos = n - 1;
        for (int g = 0; g < eff_max_new; ++g, ++pos) {
            if (pos >= e.context()) { reason = "ctx"; break; }
            if (h->cancel) { reason = "cancel"; break; }
            const float* raw = e.step(tok, pos);
            memcpy(lg.data(), raw, lg.size() * sizeof(float));
            if (softcap > 0.f) {
                for (auto& x : lg) x = softcap * std::tanh(x / softcap);
            }
            guard.apply_logits(lg.data(), h->vocab, h->vt);
            tok = sample(lg.data(), h->vocab, cfg.temp, cfg.top_k, cfg.top_p, rng);
            if (std::find(stop_v.begin(), stop_v.end(), tok) != stop_v.end()) { reason = "stop"; break; }
            out[gen++] = tok;
            if (guard.on_token(tok, h->vt)) { reason = "stop"; break; }
        }
        if (st) {
            st->prefilled = std::max(0, n - 1 - reuse);
            st->reused = reuse;
            st->generated = gen;
            st->prefill_s = t1 - t0;
            st->decode_s = now() - t1;
            std::snprintf(st->reason, sizeof(st->reason), "%s", reason);
            st->mode = mode;
            st->v3_enabled = cfg.brief_guard.v3.enabled ? 1 : 0;
            st->softcap_applied = softcap > 0.f ? 1 : 0;
        }
        return gen;
    } catch (std::exception& ex) {
        g_err = ex.what();
        return -1;
    }
}

// ---- model-free helpers (unit tests / isolation checks) ---------------------------------------------------
void* mfap_vt_new() { return new VocabHandle(); }
void mfap_vt_free(void* v) { delete static_cast<VocabHandle*>(v); }
int mfap_vt_set(void* v, int n, const char* const* pieces, const int* plens, const char* const* texts,
                const int* tlens, const uint8_t* flags) {
    try {
        auto* vh = static_cast<VocabHandle*>(v);
        vh->vt.set_pieces(to_strings(n, pieces, plens));
        if (texts && flags) vh->vt.set_text_pieces(to_strings(n, texts, tlens), std::vector<uint8_t>(flags, flags + n));
        return 0;
    } catch (std::exception& ex) { g_err = ex.what(); return -1; }
}
// bit0 = is_special_text, bit1 = is_byte_token; copies text_piece(id) into buf; returns its byte length.
int mfap_vt_info(void* v, int id, int* flags_out, char* buf, int cap) {
    auto* vh = static_cast<VocabHandle*>(v);
    *flags_out = (vh->vt.is_special_text(id) ? 1 : 0) | (vh->vt.is_byte_token(id) ? 2 : 0);
    const std::string& t = vh->vt.text_piece(id);
    const int len = static_cast<int>(t.size());
    if (buf && cap > 0) std::memcpy(buf, t.data(), static_cast<size_t>(std::min(len, cap)));
    return len;
}

void* mfap_guard_new(void* v, int mode, int use_v3, int eos, int max_new) {
    auto* g = new GuardHandle();
    g->vh = static_cast<VocabHandle*>(v);
    g->cfg = build_cfg(mode, use_v3, eos);
    if (max_new > 0) g->cfg.max_new = max_new;
    g->guard.reset(g->cfg, g->vh->vt);
    return g;
}
void mfap_guard_free(void* g) { delete static_cast<GuardHandle*>(g); }
// Applies the mode-scoped guard to logits[0..V) in place; returns the number of logits that changed.
int mfap_guard_apply(void* gp, float* logits, int V) {
    auto* g = static_cast<GuardHandle*>(gp);
    std::vector<float> before(logits, logits + V);
    g->guard.apply_logits(logits, V, g->vh->vt);
    int changed = 0;
    for (int i = 0; i < V; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &before[static_cast<size_t>(i)], 4);
        std::memcpy(&b, &logits[i], 4);
        changed += (a != b);
    }
    return changed;
}
int mfap_guard_on_token(void* gp, int tok) {
    auto* g = static_cast<GuardHandle*>(gp);
    return g->guard.on_token(tok, g->vh->vt) ? 1 : 0;
}
int mfap_guard_effective_max_new(void* gp) { return static_cast<GuardHandle*>(gp)->guard.effective_max_new(); }

}  // extern "C"
