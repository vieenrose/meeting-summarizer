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
// Token-for-token contract (softcap = 0): the decode loop mirrors Engine::generate() exactly, INCLUDING the
// fact that the stop token is emitted into `out` before the loop breaks (Engine::generate pushes the token,
// then tests it against the stop set, mfa_engine.cc). ABI "mfap-2". nstops == 0 uses the engine's default
// stop set (Handle::stops, mirroring Engine::stops_ = {106, 1, 50}), so a caller that wants the app's stop
// behaviour gets the same tokens the shipped engine returns. Verified by softcap0_parity_fixture.cc.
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
#include <stdexcept>
#include <string>
#include <vector>

#include "mfa_engine.h"
#include "mfa_guards.h"

namespace {

thread_local std::string g_err;

// The engine's default stop set (Engine::stops_{106, 1, 50}, mfa_engine.h:102). stops_ is private with no
// getter, so the shim mirrors the same set: mfap_get_stops()/mfap_set_stops() and Engine::set_stops() stay
// in sync by convention, and nstops == 0 in mfap_generate means "use the engine's stops", never "no stops".
const std::vector<int> kDefaultStops{106, 1, 50};

struct Handle {
    std::unique_ptr<mfa::Engine> e;
    bool pieces_set = false;
    bool text_set = false;
    int vocab = 0;
    std::atomic<bool> cancel{false};
    mfa::VocabTable vt;  // Engine's VocabTable is private: same class, same set_pieces/set_text_pieces calls
    // Mirrors Engine::stops_ default; see kDefaultStops.
    std::vector<int> stops{kDefaultStops};
};

struct VocabHandle {
    mfa::VocabTable vt;
    bool pieces_set = false;
    bool text_set = false;
};

struct GuardHandle {
    mfa::OutputGuard guard;
    mfa::GenerateConfig cfg;
    std::shared_ptr<VocabHandle> vh;  // owning shared ptr: vt_free cannot UAF a live guard
};
struct SharedVt { std::shared_ptr<VocabHandle> p; };
std::shared_ptr<VocabHandle> unwrap_vt(void* v) {
    if (!v) return nullptr;
    return static_cast<SharedVt*>(v)->p;
}

std::vector<std::string> to_strings(int n, const char* const* p, const int* len) {
    if (n < 0 || (n > 0 && (!p || !len))) throw std::invalid_argument("to_strings: null array with n>0");
    std::vector<std::string> v;
    v.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (len[i] < 0) throw std::invalid_argument("to_strings: negative length");
        v.emplace_back(p[i] ? p[i] : "", p[i] ? static_cast<size_t>(len[i]) : 0u);
    }
    return v;
}

// Single source of truth for the per-mode GenerateConfig (used by mfap_generate AND mfap_describe_config).
mfa::GenerateConfig build_cfg(int mode, int use_v3, int eos) {
    if (mode < 0 || mode > 2) throw std::invalid_argument("build_cfg: unknown mode " + std::to_string(mode));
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

// Mirrors Engine::Impl::sample (mfa_engine.cc) exactly: top_k<=0 -> 64, partial_sort on
// pair<float,int>, single uniform_real_distribution<double>(0,tot) draw, same tie-break.
int sample(const float* L, int V, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 0.f || top_k == 1) return static_cast<int>(std::max_element(L, L + V) - L);
    const int k = std::min<int>(top_k > 0 ? top_k : 64, V);
    std::vector<std::pair<float, int>> cand(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) cand[static_cast<size_t>(i)] = {L[i], i};
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    double sum = 0;
    std::vector<double> p(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) sum += p[static_cast<size_t>(i)] = std::exp((cand[static_cast<size_t>(i)].first - cand[0].first) / temp);
    int keep = k;
    double acc = 0;
    for (int i = 0; i < k; ++i) { acc += p[static_cast<size_t>(i)] / sum; if (acc >= top_p) { keep = i + 1; break; } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[static_cast<size_t>(i)];
    double r = std::uniform_real_distribution<double>(0, tot)(rng);
    for (int i = 0; i < keep; ++i) { r -= p[static_cast<size_t>(i)]; if (r <= 0) return cand[static_cast<size_t>(i)].second; }
    return cand[static_cast<size_t>(keep - 1)].second;
}

}  // namespace

extern "C" {

typedef struct {
    int prefilled, reused, generated;
    double prefill_s, decode_s;
    char reason[16];
    int mode, v3_enabled, softcap_applied;
} mfap_stats;

const char* mfap_abi_version() { return "mfap-2"; }
const char* mfap_last_error() { return g_err.c_str(); }

// ---- engine ---------------------------------------------------------------------------------------------
void* mfap_open(const char* dir, const char* main, int ctx, int threads, const char* cache) {
    if (!dir || !main) { g_err = "mfap_open: null dir/main"; return nullptr; }
    try {
        auto h = std::make_unique<Handle>();
        h->e = std::make_unique<mfa::Engine>(dir, main, ctx, threads, cache ? cache : "", 0);
        h->vocab = h->e->vocab();
        return h.release();
    } catch (const std::exception& ex) {
        g_err = ex.what();
        return nullptr;
    } catch (...) {
        g_err = "mfap_open: unknown exception";
        return nullptr;
    }
}
void mfap_close(void* h) { try { delete static_cast<Handle*>(h); } catch (const std::exception& ex) { g_err = ex.what(); } }
int mfap_vocab(void* h) {
    try { if (!h) { g_err = "mfap_vocab: null handle"; return -1; } return static_cast<Handle*>(h)->vocab; }
    catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
int mfap_context(void* h) {
    try { if (!h) { g_err = "mfap_context: null handle"; return -1; } return static_cast<Handle*>(h)->e->context(); }
    catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
void mfap_cancel(void* h) {
    try { if (!h) { g_err = "mfap_cancel: null handle"; return; } static_cast<Handle*>(h)->cancel = true; }
    catch (const std::exception& ex) { g_err = ex.what(); }
}
int mfap_vocab_text_set(void* h) {
    try { if (!h) { g_err = "mfap_vocab_text_set: null handle"; return 0; } return static_cast<Handle*>(h)->text_set ? 1 : 0; }
    catch (const std::exception& ex) { g_err = ex.what(); return 0; }
}
// Engine stop set (mirrors Engine::stops_; see Handle). Returns #written, or needed count if cap too small.
int mfap_get_stops(void* h, int* out, int cap) {
    try {
        if (!h) { g_err = "mfap_get_stops: null handle"; return -1; }
        const auto& s = static_cast<Handle*>(h)->stops;
        if (out && cap > 0) std::memcpy(out, s.data(), sizeof(int) * static_cast<size_t>(std::min<int>(cap, static_cast<int>(s.size()))));
        return static_cast<int>(s.size());
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
int mfap_set_stops(void* h, const int* stops, int n) {
    try {
        if (!h) { g_err = "mfap_set_stops: null handle"; return -1; }
        auto* hh = static_cast<Handle*>(h);
        // n == 0 restores the engine defaults rather than leaving the handle with NO stop token at all
        // (Engine::generate has the same fallback: empty cfg.stop_token_ids -> stops_).
        if (n <= 0 || !stops) { hh->stops = kDefaultStops; hh->e->set_stops(hh->stops); return 0; }
        hh->stops.assign(stops, stops + n);
        hh->e->set_stops(hh->stops);
        return 0;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
// Deterministic sampler draws (mirrors Engine::Impl::sample) for parity tests without a model.
int mfap_sample_draws(const float* lg, int V, float temp, int top_k, float top_p, unsigned seed, int n, int* out) {
    try {
        if (!lg || V <= 0 || n < 0 || (n > 0 && !out)) { g_err = "mfap_sample_draws: bad args"; return -1; }
        std::mt19937 rng(seed);
        for (int i = 0; i < n; ++i) out[i] = sample(lg, V, temp, top_k, top_p, rng);
        return n;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

// Engine::set_vocab_pieces(pieces) + Engine::set_vocab_text_pieces(texts, flags).
// n <= engine vocab (padded with empty / flags 0). flags bit0 = special, bit1 = byte-fallback.
int mfap_set_vocab_text_pieces(void* hp, int n, const char* const* pieces, const int* plens,
                               const char* const* texts, const int* tlens, const uint8_t* flags) {
    try {
        auto* h = static_cast<Handle*>(hp);
        if (!h || !h->e) { g_err = "mfap_set_vocab_text_pieces: null handle"; return -1; }
        if (!pieces || !plens || !texts || !tlens || !flags) { g_err = "mfap_set_vocab_text_pieces: null array"; return -1; }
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
  try {
    if (!out) { g_err = "mfap_describe_config: null out"; return -1; }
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
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

// ---- decode ---------------------------------------------------------------------------------------------
// Returns #generated tokens (a terminating stop token IS included, exactly like Engine::generate),
// -1 error (mfap_last_error), -2 contract violation:
// SUMMARY_BRIEF_500 v3 (or TITLE) before mfap_set_vocab_text_pieces().
int mfap_generate(void* hp, int mode, int use_v3, const int* ids, int n, int max_new, float temp, int top_k,
                  float top_p, unsigned seed, int eos, const int* stops, int nstops, float softcap, int* out,
                  int out_cap, mfap_stats* st) {
    try {
        auto* h = static_cast<Handle*>(hp);
        if (!h || !h->e) { g_err = "mfap_generate: null handle"; return -1; }
        mfa::Engine& e = *h->e;
        if (mode < 0 || mode > 2 || n < 1 || !ids) { g_err = "bad mode/prompt"; return -1; }
        if (out_cap < 0 || (max_new > 0 && out_cap > 0 && !out)) { g_err = "mfap_generate: bad out/out_cap"; return -1; }
        // Precondition documented: n>=2 for prefill_prefix path; n==1 handled by skipping prefill (first step feeds ids[0] at pos 0). eff_max_new==0 is prefill-only (n-1 prefetched, or n==1: nothing).
        const bool v3 = (mode == 0) && use_v3;
        if (v3 && !h->text_set) { g_err = "SUMMARY_BRIEF_500 v3 requires set_vocab_text_pieces() first"; return -2; }
        if (mode == 1 && !h->pieces_set) { g_err = "TITLE needs set_vocab_pieces() (newline stop)"; return -2; }
        mfa::GenerateConfig cfg = build_cfg(mode, use_v3, eos);
        cfg.max_new = max_new;
        cfg.temp = temp;
        cfg.top_k = top_k;
        cfg.top_p = top_p;
        cfg.seed = seed;
        if (nstops < 0 || (nstops > 0 && !stops)) { g_err = "mfap_generate: bad stops"; return -1; }
        std::vector<int> eff_stops = (nstops > 0 && stops) ? std::vector<int>(stops, stops + nstops) : h->stops;
        if (eos >= 0 && std::find(eff_stops.begin(), eff_stops.end(), eos) == eff_stops.end()) eff_stops.push_back(eos);  // mirror Engine eos union (PR #10 P1-1)
        if (eff_stops.empty()) eff_stops = kDefaultStops;  // never decode with an empty stop set
        cfg.stop_token_ids = eff_stops;
        if (n >= e.context()) { g_err = "prompt of " + std::to_string(n) + " tokens, cache " + std::to_string(e.context()); return -1; }

        mfa::OutputGuard guard;
        guard.reset(cfg, h->vt);
        if (out_cap == 0 && max_new > 0) { /* out_cap 0 with max_new>0: nothing to write */ }
        if (!out && out_cap > 0) { g_err = "mfap_generate: null out"; return -1; }
        const int eff_max_new = std::min(guard.effective_max_new(), out_cap);
        h->cancel = false;
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const double t0 = now();
        const int reuse = (n >= 2) ? e.prefill_prefix(std::vector<int>(ids, ids + n)) : 0;
        const double t1 = now();
        std::vector<float> lg(static_cast<size_t>(h->vocab));
        std::mt19937 rng(seed);
        const std::vector<int>& stop_v = eff_stops;  // nstops==0 -> engine default stops (Handle::stops)
        const char* reason = "length";
        int gen = 0, tok = ids[n - 1], pos = n - 1;
        for (int g = 0; g < eff_max_new; ++g, ++pos) {
            if (pos >= e.context()) { reason = "ctx"; break; }
            if (h->cancel) { reason = "cancel"; break; }
            const float* raw = e.step(tok, pos);
            memcpy(lg.data(), raw, lg.size() * sizeof(float));
            if (softcap > 0.f) {
                for (auto& x : lg) if (std::isfinite(x)) x = softcap * std::tanh(x / softcap);  // keep -INFINITY (.ids excluded) as -INFINITY
            }
            guard.apply_logits(lg.data(), h->vocab, h->vt);
            tok = sample(lg.data(), h->vocab, cfg.temp, cfg.top_k, cfg.top_p, rng);
            // Engine::generate order: push, THEN test the stop set, THEN guard.on_token. gen < eff_max_new
            // <= out_cap here, so writing the stop token can never overflow `out`.
            out[gen++] = tok;
            if (std::find(stop_v.begin(), stop_v.end(), tok) != stop_v.end()) { reason = "stop"; break; }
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
void* mfap_vt_new() {
    try { return new SharedVt{std::make_shared<VocabHandle>()}; } catch (const std::exception& ex) { g_err = ex.what(); return nullptr; } catch (...) { g_err = "mfap_vt_new: unknown"; return nullptr; }
}
void mfap_vt_free(void* v) { try { delete static_cast<SharedVt*>(v); } catch (const std::exception& ex) { g_err = ex.what(); } }
int mfap_vt_set(void* v, int n, const char* const* pieces, const int* plens, const char* const* texts,
                const int* tlens, const uint8_t* flags) {
    try {
        auto* vh = unwrap_vt(v).get();
        if (!vh || n <= 0 || !pieces || !plens) { g_err = "mfap_vt_set: bad args"; return -1; }
        if ((texts || flags) && !(texts && tlens && flags)) { g_err = "mfap_vt_set: inconsistent texts/tlens/flags"; return -1; }
        vh->vt.set_pieces(to_strings(n, pieces, plens));
        vh->pieces_set = true;
        vh->text_set = false;
        if (texts && flags) { vh->vt.set_text_pieces(to_strings(n, texts, tlens), std::vector<uint8_t>(flags, flags + n)); vh->text_set = true; }
        return 0;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
// bit0 = is_special_text, bit1 = is_byte_token; copies text_piece(id) into buf; returns its byte length.
int mfap_vt_info(void* v, int id, int* flags_out, char* buf, int cap) {
    try {
        auto* vh = unwrap_vt(v).get();
        if (!vh || !flags_out) { g_err = "mfap_vt_info: bad args"; return -1; }
        *flags_out = (vh->vt.is_special_text(id) ? 1 : 0) | (vh->vt.is_byte_token(id) ? 2 : 0);
        const std::string& t = vh->vt.text_piece(id);
        const int len = static_cast<int>(t.size());
        if (buf && cap > 0) {
            const int ncopy = std::min(len, cap - 1);  // reserve room for NUL terminator
            if (ncopy > 0) std::memcpy(buf, t.data(), static_cast<size_t>(ncopy));
            buf[ncopy] = '\0';
        }
        return len;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

void* mfap_guard_new(void* v, int mode, int use_v3, int eos, int max_new) {
    GuardHandle* g = nullptr;
    try {
        auto sp_vh = unwrap_vt(v);
        auto* vh = sp_vh.get();
        if (!vh) { g_err = "mfap_guard_new: null vocab handle"; return nullptr; }
        if (mode == 0 && use_v3 && !(vh->pieces_set && vh->text_set)) {
            g_err = "mfap_guard_new: SUMMARY_BRIEF_500 v3 requires pieces+text pieces (mfap_vt_set with texts/flags)";
            return nullptr;
        }
        if (mode == 1 && !vh->pieces_set) { g_err = "mfap_guard_new: TITLE requires pieces (mfap_vt_set)"; return nullptr; }
        g = new GuardHandle();
        g->vh = sp_vh;  // shared ownership: VocabOnly.close() cannot UAF this guard
        g->cfg = build_cfg(mode, use_v3, eos);
        if (max_new > 0) g->cfg.max_new = max_new;
        g->guard.reset(g->cfg, g->vh->vt);
        return g;
    } catch (const std::exception& ex) {
        g_err = ex.what();
        delete g;
        return nullptr;
    }
}
void mfap_guard_free(void* g) { try { delete static_cast<GuardHandle*>(g); } catch (const std::exception& ex) { g_err = ex.what(); } }
// Applies the mode-scoped guard to logits[0..V) in place; returns the number of logits that changed.
int mfap_guard_apply(void* gp, float* logits, int V) {
  try {
    auto* g = static_cast<GuardHandle*>(gp);
    if (!g || !logits || V <= 0) { g_err = "mfap_guard_apply: bad args"; return -1; }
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
  } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
int mfap_guard_on_token(void* gp, int tok) {
    try {
        auto* g = static_cast<GuardHandle*>(gp);
        if (!g) { g_err = "mfap_guard_on_token: null guard"; return -1; }
        return g->guard.on_token(tok, g->vh->vt) ? 1 : 0;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}
int mfap_guard_effective_max_new(void* gp) {
    try {
        if (!gp) { g_err = "mfap_guard_effective_max_new: null guard"; return -1; }
        return static_cast<GuardHandle*>(gp)->guard.effective_max_new();
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

}  // extern "C"
