// mfa_engine.h - the forked LiteRT-LM CPU engine for Gemma-4 mobile graphs (E2B, E4B), as a
// resident in-process library. Refactored from contrib/mobile_fused_attention/cpp/mfa_engine.cc
// (github.com/vieenrose/LiteRT-LM, branch mobile-fused-attention): the --serve loop's prefill /
// step / sample and its "fed" prefix became this class; every fatal path throws instead of
// exit()ing, because the engine now lives in the app's process. See PROVENANCE.md.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mfa_guards.h"

namespace mfa {

struct Stats {
    int prefilled = 0;     // tokens prefilled by this request
    int reused = 0;        // prompt tokens already in the KV cache
    int generated = 0;
    double prefill_s = 0, decode_s = 0;
    std::string reason;    // stop | length | cancel | ctx
};

class Engine {
public:
    // dir: the model folder (Section2 embedder, Section3 per-layer embedder); main: the fused
    // prefill/decode graph. weight_cache: XNNPACK weight-cache file, built on first load.
    // Throws std::runtime_error on any failure.
    Engine(const std::string& dir, const std::string& main, int ctx, int threads,
           const std::string& weight_cache, int backend = 0);
    ~Engine();

    int context() const;

    // Generate after [ids] (which includes <bos>), reusing the longest prefix already in the
    // cache. max_new = 0 only prefills. on_token returns false to stop. Throws on a bad request.
    std::vector<int> generate(const std::vector<int>& ids, int max_new, float temp, int top_k,
                              float top_p, unsigned seed, const std::function<bool(int)>& on_token,
                              Stats* stats);

    // v8 mode-scoped generate: enforces TaskMode::SUMMARY_BRIEF_500-only [446, 488] period-EOS
    // logit ramp and <=6-stamp non-comma [mm:ss] timestamp FSM, DRY sequence-breakers ('[' / '|'),
    // TITLE <=35-token / '\n' clean stop, and enable_thinking=False framing.
    std::vector<int> generate(const std::vector<int>& ids, const GenerateConfig& cfg,
                              const std::function<bool(int)>& on_token, Stats* stats);

    // Suffix-scoped decode starting from the current hot KV position (kv_pos()) without
    // re-prefilling the cached shared prefix [0..kv_pos()). Pair with fork_kv_pos() / rewind_kv_pos(N).
    std::vector<int> generate_suffix(const std::vector<int>& suffix_ids, const GenerateConfig& cfg,
                                     const std::function<bool(int)>& on_token, Stats* stats);

    // Register UTF-8 tokenizer pieces [0..vocab) used by the mode-scoped timestamp FSM,
    // character-budget c_live ramp, TITLE '\n' stop, and DRY sequence-breakers.
    void set_vocab_pieces(std::vector<std::string> pieces);

    // Optional (needed only by the v3 brief guard, see make_brief500_v3_config): per-token text
    // contribution rebuilding tokenizer.decode(ids, skip_special_tokens=True). flags bit0 = special
    // token (skipped), bit1 = byte-fallback token (text = the single raw byte). Call after
    // set_vocab_pieces.
    void set_vocab_text_pieces(std::vector<std::string> text, std::vector<uint8_t> flags);

    // Suffix-scoped Hot-KV Rewind & Fork API (0 kB extra KV RAM):
    // Prefill [Shared Transcript 0..N] once, checkpoint N = fork_kv_pos(), decode TITLE (<=35 tok),
    // then rewind_kv_pos(N) to restore both SWA-512 ring pointers/masks and global KV bounds to N.
    // Returns false (leaving state unchanged) if pos < 0, pos > kv_pos(), or
    // (kv_pos() - pos) >= swa_window().
    int kv_pos() const;
    int swa_window() const;
    void set_swa_window(int window);
    int fork_kv_pos() const;
    bool rewind_kv_pos(int pos, std::string* err = nullptr);
    const KvCacheState& kv_state() const;
    int swa_snap_count() const;
    size_t swa_snap_bytes() const;

    // Teacher-forced agreement: prefill [ids], then feed [forced] one token at a time and count the
    // steps where the greedy choice is the next forced token. A backend that computes wrong (a
    // corrupted KV cache gets the first token right, then garbage) scores near 0 against the CPU's
    // greedy reply; a correct one near forced.size().
    int agree(const std::vector<int>& ids, const std::vector<int>& forced);

    // Low-level access for an external sampler (grammar, DRY): prefill ids[0, n-1) reusing the cached
    // prefix (returns the tokens reused), then step() feeds one token at pos and returns the logits
    // (valid until the next call). vocab(): logits length.
    int prefill_prefix(const std::vector<int>& ids);
    const float* step(int tok, int pos);
    int vocab() const;

    // Callable from any thread: the running generate() stops after its current step.
    void cancel() { cancel_ = true; }

    // Token ids that end a reply (the model's chat template). Set before generate(); the default is
    // Gemma 4's (<turn|>, <eos>, 50) so an old caller keeps working.
    void set_stops(std::vector<int> stops) { stops_ = std::move(stops); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> cancel_{false};
    std::vector<int> stops_{106, 1, 50};
};

}  // namespace mfa
