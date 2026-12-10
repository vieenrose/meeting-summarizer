// mfa_guards.h - v8 Day 1 KV-cache SWA ring rewind tracker, mode-scoped output guards
// (c_live [446, 488] period-EOS logit ramp + <=6-stamp non-comma [mm:ss] timestamp FSM),
// and sequence-breaker-aware DRY repetition penalty ('[' and '|' citation breakers).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mfa {

// Request / decode task mode (v8 Master Plan v1.4).
// Brief-500 guards ([446, 488] period-EOS ramp and <=6-stamp non-comma [mm:ss] FSM)
// activate STRICTLY when mode == TaskMode::SUMMARY_BRIEF_500 and stay completely OFF
// in TaskMode::TITLE and TaskMode::RAG_QA.
enum class TaskMode {
    SUMMARY_BRIEF_500 = 0,
    TITLE = 1,
    RAG_QA = 2,
};

// Python-aligned prompt framing descriptor (enable_thinking=False, non-conversational header).
struct PromptFraming {
    TaskMode mode = TaskMode::SUMMARY_BRIEF_500;
    bool enable_thinking = false;
    bool non_conversational_header = true;
    std::string header_prefix;
    std::string mode_tag;
};

PromptFraming make_prompt_framing(TaskMode mode, bool enable_thinking = false,
                                  bool non_conversational_header = true);

// UTF-8 helpers (Unicode code points, matching Python len(str)).
int utf8_codepoint_count(const std::string& s);
bool ends_with_sentence_period(const std::string& s);

// Tracks logical KV length, SWA ring-buffer write pointer / wrap state, and per-slot owner
// positions so suffix-scoped hot-KV rewind (`rewind_kv_pos(N)`) uses 0 kB extra KV RAM while
// guaranteeing zero stale tokens remain visible in local SWA or global attention masks.
class KvCacheState {
public:
    KvCacheState() = default;
    KvCacheState(int context_len, int swa_window);

    void init(int context_len, int swa_window);
    void reset();

    // Record writing `count` contiguous tokens starting at logical position `start`.
    void record_write(int start, int count);

    // Validate and rewind logical KV position to `pos` with 0 extra KV allocation.
    // Returns false (and optional reason in `err`) without mutating state if:
    //   - pos < 0
    //   - pos > kv_pos_
    //   - swa_window_ > 0 && (kv_pos_ - pos) >= swa_window_ (SWA ring overwritten)
    bool rewind(int pos, std::string* err = nullptr);

    // Restore logical KV & SWA ring metadata after an exact SWA-window snapshot at `pos` is
    // restored into the physical KV buffers (0 invalidated SWA slots; preserves high_water_pos_
    // so stale global columns >= pos remain sanitized).
    void restore_snapshot(int pos);

    int context_len() const { return context_len_; }
    int swa_window() const { return swa_window_; }
    int kv_pos() const { return kv_pos_; }
    int swa_write_ptr() const { return swa_write_ptr_; }
    int swa_wrap_count() const { return swa_wrap_count_; }
    int high_water_pos() const { return high_water_pos_; }
    int invalidated_swa_slot_count() const { return invalidated_swa_slots_; }
    bool has_invalidated_swa_slots() const { return invalidated_swa_slots_ > 0; }

    // Logical token position currently residing in SWA ring slot `slot`, or -1 if empty/stale.
    int swa_slot_owner(int slot) const;
    // True iff SWA ring slot `slot` holds a valid pre-`cur_pos` token.
    bool is_local_slot_valid(int slot, int cur_pos) const;

    // Mask out any invalidated/stale SWA ring slots (>= start_pos or -1) in an additive float
    // mask of shape (T_rows, C_local + T_rows) produced by the split-cache aux model.
    void sanitize_local_mask(float* mask_local, int T_rows, int C_local, int start_pos,
                             float mask_val = -1e9f) const;

    // Mask out any stale global slots j >= start_pos in an additive float mask of shape
    // (T_rows, C_global + T_rows).
    void sanitize_global_mask(float* mask_global, int T_rows, int C_global, int start_pos,
                              float mask_val = -1e9f) const;

private:
    int context_len_ = 0;
    int swa_window_ = 512;
    int kv_pos_ = 0;
    int swa_write_ptr_ = 0;
    int swa_wrap_count_ = 0;
    int high_water_pos_ = 0;
    int invalidated_swa_slots_ = 0;
    std::vector<int> swa_slot_pos_;
};

// dry_mfa_v3 BriefStructGuard (bit-exact port of BriefStructGuardV3 in dry_mfa_v3.py).
// OFF by default so existing callers keep the legacy ramp/FSM behaviour; use
// make_brief500_v3_config() for the verified Prime8 setup. Strictly SUMMARY_BRIEF_500-only.
struct BriefStructV3Config {
    bool enabled = false;
    int max_h2 = 3;                // heading cap: suppress '##' / '\n#' / line-start '#' at >= max_h2 '## ' lines
    bool frame_clone_stop = true;  // >= 3 identical (4-head, 6-tail) CJK frames in the open section -> force EOS
    int ramp_start = 446;          // stripped-char EOS ramp [446, 488] at sentence boundaries
    int ramp_end = 488;
    double ramp_gain = 14.0;       // +14.0 * (stripped - 446) / 42.0
    double ramp_tail = 18.0;       // +18.0 for 488 < stripped < hard_stop
    int hard_stop = 496;           // stripped >= 496: only EOS stays finite
    float hard_stop_logit = 1e4f;
    float dup_penalty = 15.0f;     // -15.0 on tokens completing a duplicate 5-CJK n-gram
    int dup_ngram = 5;
};

// Brief-500 output guard configuration (ONLY active when mode == TaskMode::SUMMARY_BRIEF_500).
struct BriefGuardConfig {
    // c_live_pieces [446, 488] period-EOS logit ramp: counts codepoints of raw single-token
    // pieces (piece(), skip_special_tokens=False), NOT stripped/decoded chars, so a
    // \u2581-prefixed piece counts 1 phantom char and a byte-fallback token counts 6 per byte;
    // caps thus fire early vs the <=500 stripped-char gate, never late.
    int ramp_start_chars = 446;
    int ramp_end_chars = 488;
    float ramp_min_boost = 1.5f;   // EOS logit boost at c_live == ramp_start_chars after a period
    float ramp_max_boost = 24.0f;  // EOS logit boost at c_live >= ramp_end_chars after a period
    int hard_max_chars = 500;      // Hard cap safety net in SUMMARY_BRIEF_500 (0 = disabled)
    float hard_cap_boost = 32.0f;  // EOS boost once c_live >= hard_max_chars

    // <= 6-stamp / non-comma [mm:ss] timestamp FSM.
    int max_stamps = 6;
    int max_min_digits = 3;        // Supports [0:20], [12:34], [120:05]
    bool enable_period_eos_ramp = true;
    bool enable_timestamp_fsm = true;

    BriefStructV3Config v3{};
};

// DRY repetition penalty configuration with sequence breakers.
struct DryConfig {
    double multiplier = 0.0;       // 0.0 = disabled; typical 0.8 (double: bit-exact vs dry_mfa_v3.py)
    double base = 1.75;            // Exponential growth base (> 1.0)
    int allowed_length = 2;        // Minimum repeat match length before penalizing
    int penalty_last_n = 0;        // 0 = inspect entire generated history

    // Sequence breakers: tokens whose UTF-8 piece matches/contains any breaker reset DRY tracking.
    // Includes '[', '|', and ']' so repeated structured citations like [M1 | 12:34] ... [M2 | 15:20]
    // never incur DRY repetition penalties across or right after citations.
    std::vector<std::string> sequence_breakers = {"\n", ":", "\"", "*", "[", "|", "]"};
    std::vector<int> breaker_token_ids;
    bool match_substring = true;
    // In TaskMode::RAG_QA, guarantee '[' and '|' are included as sequence breakers even if a
    // caller customized sequence_breakers without them (can be disabled explicitly).
    bool ensure_citation_breakers_in_rag = true;
    // SUMMARY_BRIEF_500 only: replace sequence_breakers with kBriefBreakersV3 (statutory numerals
    // 第 條 之 項 款, ASCII 0-9, CJK 零一..千, '##', '[', ']') so legal article lists such as
    // 第二十二條之一 / 之三 never accumulate DRY penalties. Ignored in TITLE and RAG_QA.
    bool brief_v3_breakers = false;
};

// BRIEF_BREAKERS_V3 from dry_mfa_v3.py (substring match on the decoded single-token piece).
extern const std::vector<std::string> kBriefBreakersV3;

// Unified request/decode configuration for mfa::Engine::generate / generate_suffix.
struct GenerateConfig {
    TaskMode mode = TaskMode::SUMMARY_BRIEF_500;
    int max_new = 256;
    float temp = 0.0f;
    int top_k = 1;
    float top_p = 1.0f;
    unsigned seed = 0;

    // Prompt/framing controls aligned with Python v8 pipeline.
    bool enable_thinking = false;
    bool non_conversational_header = true;
    std::vector<int> thought_token_ids;   // Optional thinking-start token ids masked when !enable_thinking

    // TaskMode::TITLE controls (Brief guards always OFF in TITLE).
    int title_max_tokens = 35;            // Enforced cap in TaskMode::TITLE (<= 35 tokens)
    bool title_stop_on_newline = true;    // Stop cleanly on '\n' in TaskMode::TITLE

    // Brief-500 guards (STRICTLY active only when mode == TaskMode::SUMMARY_BRIEF_500).
    BriefGuardConfig brief_guard{};

    // DRY penalty config.
    DryConfig dry{};

    // EOS / stop configuration.
    int eos_token_id = 1;
    float final_logit_softcap = 0.0f;  // 0=off; 30 for un-softcapped Prime8 .tflite
    std::vector<int> eos_boost_token_ids; // Extra EOS/turn-end ids boosted alongside eos_token_id
    std::vector<int> stop_token_ids;      // If empty, Engine uses its configured stops_
};

// Pre-indexed vocabulary pieces for fast O(active_subset) FSM masking and DRY breaker checks.
class VocabTable {
public:
    VocabTable() = default;
    explicit VocabTable(std::vector<std::string> pieces);

    void set_pieces(std::vector<std::string> pieces);
    bool empty() const { return pieces_.empty(); }
    int size() const { return static_cast<int>(pieces_.size()); }
    const std::string& piece(int id) const;

    // Precomputed subsets for fast masking.
    const std::vector<int>& open_bracket_tokens() const { return open_bracket_tokens_; }
    const std::vector<int>& bracket_body_tokens() const { return bracket_body_tokens_; }
    bool has_newline(int id) const;

    // Optional per-token *text contribution* used by the v3 guard to rebuild the decoded text
    // (== tokenizer.decode(ids, skip_special_tokens=True)). `pieces` (set_pieces) stay the
    // single-token decode(skip_special_tokens=False) strings used for classification.
    //   flags bit0 = special token (skipped in the text), bit1 = byte-fallback token (text = 1 raw byte).
    // When never called, text_piece(id) == piece(id) and no token is special / byte.
    void set_text_pieces(std::vector<std::string> text, std::vector<uint8_t> flags);
    bool has_text_pieces() const { return !text_pieces_.empty(); }
    const std::string& text_piece(int id) const;
    bool is_special_text(int id) const;
    bool is_byte_token(int id) const;

    // Lazily built (first SUMMARY_BRIEF_500 v3 request) token classification of the brief v3 guard.
    // Not thread-safe: Engine::generate calls are serialized.
    struct CjkTok { int id; std::u32string cjk; };
    struct BriefV3Index {
        std::vector<int> uncond_h2;        // piece contains "##" or "\n#"
        std::vector<int> linestart_h2;     // else piece.lstrip().startswith("#")
        std::unordered_map<char32_t, std::vector<CjkTok>> by_first_cjk;
        std::vector<CjkTok> long_cjk;      // >= 5 CJK chars before the first sentence boundary
    };
    const BriefV3Index& brief_v3_index() const;

private:
    std::vector<std::string> text_pieces_;
    std::vector<uint8_t> text_flags_;
    mutable std::unique_ptr<BriefV3Index> brief_v3_;
    std::vector<std::string> pieces_;
    std::vector<int> open_bracket_tokens_;
    std::vector<int> bracket_body_tokens_;
    std::vector<uint8_t> newline_flags_;
    static const std::string kEmpty;
};

// Byte-level <=6-stamp / non-comma [mm:ss] timestamp FSM.
class TimestampFsm {
public:
    enum class State {
        OUTSIDE = 0,
        IN_BRACKET_MIN = 1,
        IN_BRACKET_SEC = 2,
        IN_BRACKET_CLOSE = 3,
    };

    void reset(int max_stamps = 6, int max_min_digits = 3);

    // Pure check: whether feeding `piece` from the current state is valid under the FSM.
    bool can_accept(const std::string& piece) const;

    // Advance FSM state by `piece`; returns false if invalid (state unchanged on failure).
    bool advance(const std::string& piece);

    // Mask invalid tokens to -INFINITY in `logits[0..vocab)`.
    void apply_logit_mask(float* logits, int vocab, const VocabTable& vt,
                          const std::vector<int>& exempt_eos_ids = {}) const;

    State state() const { return state_; }
    bool in_bracket() const { return state_ != State::OUTSIDE; }
    int stamp_count() const { return stamp_count_; }
    int max_stamps() const { return max_stamps_; }

private:
    struct SimState {
        State state = State::OUTSIDE;
        int min_digits = 0;
        int sec_digits = 0;
        int stamp_count = 0;
    };

    bool simulate(const std::string& piece, SimState& s) const;

    State state_ = State::OUTSIDE;
    int min_digits_ = 0;
    int sec_digits_ = 0;
    int stamp_count_ = 0;
    int max_stamps_ = 6;
    int max_min_digits_ = 3;
};

// Sequence-breaker-aware DRY repetition penalty processor.
class DryPenalty {
public:
    void configure(const DryConfig& cfg, const VocabTable& vt, TaskMode mode);
    bool enabled() const { return cfg_.multiplier > 0.0f && cfg_.base >= 1.0f; }
    bool is_breaker(int tok) const;

    // Apply DRY penalties in-place to `logits[0..vocab)` given recent token `history`.
    // Returns number of candidate tokens penalized (for diagnostics/tests).
    int apply(float* logits, int vocab, const std::vector<int>& history) const;

private:
    DryConfig cfg_{};
    std::vector<uint8_t> breaker_flags_;
};

// Mode-scoped output guard combining:
//   - enable_thinking=False token masking
//   - SUMMARY_BRIEF_500-only c_live [446, 488] period-EOS logit ramp
//   - SUMMARY_BRIEF_500-only <=6-stamp non-comma [mm:ss] timestamp FSM
//   - DRY repetition penalty with '[' and '|' sequence breakers
//   - TITLE clean stop on '\n' and <=35 token budget
class OutputGuard {
public:
    void reset(const GenerateConfig& cfg, const VocabTable& vt);

    // Apply mode-scoped logit modifications in-place to `logits[0..vocab)`.
    void apply_logits(float* logits, int vocab, const VocabTable& vt) const;

    // Record an emitted token. Returns true if mode-specific stopping triggers (e.g. '\n' in TITLE).
    bool on_token(int tok, const VocabTable& vt);

    // Diagnostics / state accessors.
    TaskMode mode() const { return cfg_.mode; }
    int c_live() const { return c_live_; }
    int generated_tokens() const { return static_cast<int>(history_.size()); }
    bool at_sentence_end() const { return ends_with_sentence_period(generated_text_); }
    float current_period_eos_boost() const;
    const TimestampFsm& timestamp_fsm() const { return fsm_; }
    const DryPenalty& dry_penalty() const { return dry_; }
    const std::string& generated_text() const { return generated_text_; }
    const std::vector<int>& history() const { return history_; }
    int effective_max_new() const;

    // Decoded text so far under the v3 text model (tokenizer.decode(skip_special_tokens=True)).
    std::u32string decoded_text(const VocabTable& vt) const;

private:
    GenerateConfig cfg_{};
    TimestampFsm fsm_{};
    DryPenalty dry_{};
    std::string generated_text_;
    std::vector<int> history_;
    int c_live_ = 0;
};

// -----------------------------------------------------------------------------
// dry_mfa_v3 / BriefStructGuardV3 helpers (exposed for unit tests and the parity harness).
// -----------------------------------------------------------------------------
bool py_isspace(char32_t c);   // str.isspace() (regex \s, str.strip())
bool py_isdigit(char32_t c);   // unicodedata.category == "Nd" (regex \d)
bool is_cjk_unified(char32_t c);  // [\u4e00-\u9fff]
std::u32string utf8_to_u32(const std::string& s);   // invalid bytes -> U+FFFD (1 per byte)
std::string u32_to_utf8(const std::u32string& s);

// len(strip_citations_and_format(text)) of eval/qa_score_v8.py (code points).
int strip_citations_len(const std::u32string& text);

// Rebuild tokenizer.decode(ids, skip_special_tokens=True) from VocabTable text pieces
// (HF ByteFallback semantics: a run of byte tokens that is not valid UTF-8 -> 1 U+FFFD per byte).
std::u32string decode_token_text(const std::vector<int>& ids, const VocabTable& vt);

// SUMMARY_BRIEF_500 v3 struct guard: heading cap, frame-clone EOS stop, stripped-char EOS ramp /
// hard stop, intra-sentence duplicate 5-CJK blocker. Mutates `logits[0..vocab)` in place.
// `eos_ids[0]` is the primary EOS; the others (if any) receive the same value.
void apply_brief_struct_v3(const BriefStructV3Config& cfg, const std::vector<int>& history,
                           const std::vector<int>& eos_ids, const VocabTable& vt, float* logits,
                           int vocab);

// Verified Prime8 SUMMARY_BRIEF_500 decoding config (dry_mfa_v3.py: DRY 0.8 / 1.75 / allowed 2 /
// last_n 128 with statutory breakers + BriefStructGuardV3 max_h2=3). Legacy c_live ramp and
// timestamp FSM are switched OFF (the Python reference has neither).
GenerateConfig make_brief500_v3_config(int eos_token_id = 1);

}  // namespace mfa
