// mfa_guards.cc - v8 Day 1 KV-cache rewind state, mode-scoped brief guards, and DRY breakers.
#include "mfa_guards.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <stdexcept>

namespace mfa {

const std::string VocabTable::kEmpty;

PromptFraming make_prompt_framing(TaskMode mode, bool enable_thinking,
                                  bool non_conversational_header) {
    PromptFraming pf;
    pf.mode = mode;
    pf.enable_thinking = enable_thinking;
    pf.non_conversational_header = non_conversational_header;
    switch (mode) {
        case TaskMode::SUMMARY_BRIEF_500:
            pf.mode_tag = "SUMMARY_BRIEF_500";
            break;
        case TaskMode::TITLE:
            pf.mode_tag = "TITLE";
            break;
        case TaskMode::RAG_QA:
            pf.mode_tag = "RAG_QA";
            break;
    }
    if (non_conversational_header) {
        pf.header_prefix = "<|task:" + pf.mode_tag + "|>";
    } else {
        pf.header_prefix = "Task: " + pf.mode_tag + "\n";
    }
    return pf;
}

int utf8_codepoint_count(const std::string& s) {
    int count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0u) != 0x80u) ++count;
    }
    return count;
}

bool ends_with_sentence_period(const std::string& s) {
    // Strip trailing ASCII whitespace and closing quotes/brackets that may follow a period.
    size_t end = s.size();
    while (end > 0) {
        unsigned char c = static_cast<unsigned char>(s[end - 1]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '"' || c == '\'' || c == ')') {
            --end;
            continue;
        }
        // UTF-8 closing quotes: 」(E3 80 8D), 』(E3 80 8F), ”(E2 80 9D), ）(EF BC 89)
        if (end >= 3) {
            const unsigned char b0 = static_cast<unsigned char>(s[end - 3]);
            const unsigned char b1 = static_cast<unsigned char>(s[end - 2]);
            const unsigned char b2 = static_cast<unsigned char>(s[end - 1]);
            if ((b0 == 0xE3 && b1 == 0x80 && (b2 == 0x8D || b2 == 0x8F)) ||
                (b0 == 0xE2 && b1 == 0x80 && b2 == 0x9D) ||
                (b0 == 0xEF && b1 == 0xBC && b2 == 0x89)) {
                end -= 3;
                continue;
            }
        }
        break;
    }
    if (end == 0) return false;

    // ASCII terminal punctuation.
    const char last = s[end - 1];
    if (last == '.' || last == '!' || last == '?') return true;

    // UTF-8 full-width terminal punctuation: 。(E3 80 82), ！(EF BC 81), ？(EF BC 9F)
    if (end >= 3) {
        const unsigned char b0 = static_cast<unsigned char>(s[end - 3]);
        const unsigned char b1 = static_cast<unsigned char>(s[end - 2]);
        const unsigned char b2 = static_cast<unsigned char>(s[end - 1]);
        if ((b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) ||
            (b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F))) {
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// KvCacheState
// -----------------------------------------------------------------------------

KvCacheState::KvCacheState(int context_len, int swa_window) {
    init(context_len, swa_window);
}

void KvCacheState::init(int context_len, int swa_window) {
    context_len_ = std::max(0, context_len);
    swa_window_ = std::max(0, swa_window);
    swa_slot_pos_.assign(static_cast<size_t>(swa_window_), -1);
    reset();
}

void KvCacheState::reset() {
    kv_pos_ = 0;
    swa_write_ptr_ = 0;
    swa_wrap_count_ = 0;
    high_water_pos_ = 0;
    invalidated_swa_slots_ = 0;
    std::fill(swa_slot_pos_.begin(), swa_slot_pos_.end(), -1);
}

void KvCacheState::record_write(int start, int count) {
    if (start < 0 || count < 0)
        throw std::invalid_argument("KvCacheState::record_write: negative start/count");
    if (swa_window_ > 0) {
        const int prev_touched = std::min(high_water_pos_, swa_window_);
        for (int i = 0; i < count; ++i) {
            const int p = start + i;
            const int slot = p % swa_window_;
            if (slot < prev_touched && swa_slot_pos_[slot] == -1 && invalidated_swa_slots_ > 0) {
                --invalidated_swa_slots_;
            }
            swa_slot_pos_[slot] = p;
        }
    }
    kv_pos_ = start + count;
    if (kv_pos_ > high_water_pos_) high_water_pos_ = kv_pos_;
    if (swa_window_ > 0) {
        swa_write_ptr_ = kv_pos_ % swa_window_;
        swa_wrap_count_ = kv_pos_ / swa_window_;
    } else {
        swa_write_ptr_ = 0;
        swa_wrap_count_ = 0;
    }
}

bool KvCacheState::rewind(int pos, std::string* err) {
    if (pos < 0) {
        if (err) *err = "rewind_kv_pos: target pos (" + std::to_string(pos) + ") < 0";
        return false;
    }
    if (pos > kv_pos_) {
        if (err) {
            *err = "rewind_kv_pos: target pos (" + std::to_string(pos) +
                   ") exceeds current kv_pos (" + std::to_string(kv_pos_) + ")";
        }
        return false;
    }
    const int delta = kv_pos_ - pos;
    if (swa_window_ > 0 && delta >= swa_window_) {
        if (err) {
            *err = "rewind_kv_pos: rewind delta (" + std::to_string(delta) +
                   ") >= swa_window (" + std::to_string(swa_window_) +
                   "); SWA ring buffer slots were overwritten";
        }
        return false;
    }

    // Invalidate every SWA ring slot currently holding a token at position >= pos.
    // Slots holding valid pre-`pos` tokens remain intact with 0 kB extra KV RAM.
    if (swa_window_ > 0) {
        for (int s = 0; s < swa_window_; ++s) {
            if (swa_slot_pos_[s] >= pos) {
                swa_slot_pos_[s] = -1;
            }
        }
        const int touched = std::min(high_water_pos_, swa_window_);
        int inv = 0;
        for (int s = 0; s < touched; ++s) {
            if (swa_slot_pos_[s] == -1) ++inv;
        }
        invalidated_swa_slots_ = inv;
        swa_write_ptr_ = pos % swa_window_;
        swa_wrap_count_ = pos / swa_window_;
    }

    kv_pos_ = pos;
    return true;
}

void KvCacheState::restore_snapshot(int pos) {
    if (pos < 0) pos = 0;
    kv_pos_ = pos;
    if (pos > high_water_pos_) high_water_pos_ = pos;
    invalidated_swa_slots_ = 0;
    if (swa_window_ > 0) {
        std::fill(swa_slot_pos_.begin(), swa_slot_pos_.end(), -1);
        const int start = std::max(0, pos - swa_window_);
        for (int p = start; p < pos; ++p) {
            swa_slot_pos_[static_cast<size_t>(p % swa_window_)] = p;
        }
        swa_write_ptr_ = pos % swa_window_;
        swa_wrap_count_ = pos / swa_window_;
    } else {
        swa_write_ptr_ = 0;
        swa_wrap_count_ = 0;
    }
}

int KvCacheState::swa_slot_owner(int slot) const {
    if (slot < 0 || slot >= swa_window_) return -1;
    return swa_slot_pos_[slot];
}

bool KvCacheState::is_local_slot_valid(int slot, int cur_pos) const {
    if (slot < 0 || slot >= swa_window_) return false;
    const int owner = swa_slot_pos_[slot];
    return owner >= 0 && owner < cur_pos;
}

void KvCacheState::sanitize_local_mask(float* mask_local, int T_rows, int C_local, int start_pos,
                                       float mask_val) const {
    if (!mask_local || T_rows <= 0 || C_local <= 0 || swa_window_ <= 0) return;
    const int stride = C_local + T_rows;
    const int check_cols = std::min(C_local, swa_window_);
    for (int j = 0; j < check_cols; ++j) {
        const int owner = swa_slot_pos_[j];
        if (owner < 0 || owner >= start_pos) {
            for (int t = 0; t < T_rows; ++t) {
                mask_local[static_cast<size_t>(t) * stride + j] = mask_val;
            }
        }
    }
}

void KvCacheState::sanitize_global_mask(float* mask_global, int T_rows, int C_global, int start_pos,
                                        float mask_val) const {
    if (!mask_global || T_rows <= 0 || C_global <= 0) return;
    const int stride = C_global + T_rows;
    const int stale_from = std::max(0, start_pos);
    if (stale_from >= C_global) return;
    for (int t = 0; t < T_rows; ++t) {
        float* row = mask_global + static_cast<size_t>(t) * stride;
        for (int j = stale_from; j < C_global; ++j) {
            row[j] = mask_val;
        }
    }
}

// -----------------------------------------------------------------------------
// VocabTable
// -----------------------------------------------------------------------------

VocabTable::VocabTable(std::vector<std::string> pieces) {
    set_pieces(std::move(pieces));
}

void VocabTable::set_pieces(std::vector<std::string> pieces) {
    pieces_ = std::move(pieces);
    brief_v3_.reset();
    open_bracket_tokens_.clear();
    bracket_body_tokens_.clear();
    newline_flags_.assign(pieces_.size(), 0);

    for (int id = 0; id < static_cast<int>(pieces_.size()); ++id) {
        const std::string& p = pieces_[id];
        if (p.find('[') != std::string::npos) {
            open_bracket_tokens_.push_back(id);
        }
        if (p.find('\n') != std::string::npos) {
            newline_flags_[id] = 1;
        }
        // Any token that could legally begin while inside '[' must start with a digit, ':', or ']'.
        if (!p.empty()) {
            const char c0 = p[0];
            if ((c0 >= '0' && c0 <= '9') || c0 == ':' || c0 == ']') {
                bracket_body_tokens_.push_back(id);
            }
        }
    }
}

const std::string& VocabTable::piece(int id) const {
    if (id < 0 || id >= static_cast<int>(pieces_.size())) return kEmpty;
    return pieces_[id];
}

bool VocabTable::has_newline(int id) const {
    if (id < 0 || id >= static_cast<int>(newline_flags_.size())) return false;
    return newline_flags_[id] != 0;
}

// -----------------------------------------------------------------------------
// TimestampFsm
// -----------------------------------------------------------------------------

void TimestampFsm::reset(int max_stamps, int max_min_digits) {
    state_ = State::OUTSIDE;
    min_digits_ = 0;
    sec_digits_ = 0;
    stamp_count_ = 0;
    max_stamps_ = std::max(0, max_stamps);
    max_min_digits_ = std::max(1, max_min_digits);
}

bool TimestampFsm::simulate(const std::string& piece, SimState& s) const {
    for (unsigned char ch : piece) {
        switch (s.state) {
            case State::OUTSIDE:
                if (ch == '[') {
                    if (s.stamp_count >= max_stamps_) return false;
                    s.state = State::IN_BRACKET_MIN;
                    s.min_digits = 0;
                    s.sec_digits = 0;
                }
                break;

            case State::IN_BRACKET_MIN:
                if (ch >= '0' && ch <= '9') {
                    ++s.min_digits;
                    if (s.min_digits > max_min_digits_) return false;
                } else if (ch == ':' && s.min_digits >= 1) {
                    s.state = State::IN_BRACKET_SEC;
                    s.sec_digits = 0;
                } else {
                    return false;
                }
                break;

            case State::IN_BRACKET_SEC:
                if (s.sec_digits == 0) {
                    if (ch >= '0' && ch <= '5') {
                        s.sec_digits = 1;
                    } else {
                        return false;
                    }
                } else if (s.sec_digits == 1) {
                    if (ch >= '0' && ch <= '9') {
                        s.sec_digits = 2;
                        s.state = State::IN_BRACKET_CLOSE;
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
                break;

            case State::IN_BRACKET_CLOSE:
                // Strictly require ']' immediately after [mm:ss]: forbids ',', ', ', ';', '|', etc.
                if (ch == ']') {
                    ++s.stamp_count;
                    s.state = State::OUTSIDE;
                    s.min_digits = 0;
                    s.sec_digits = 0;
                } else {
                    return false;
                }
                break;
        }
    }
    return true;
}

bool TimestampFsm::can_accept(const std::string& piece) const {
    SimState s{state_, min_digits_, sec_digits_, stamp_count_};
    return simulate(piece, s);
}

bool TimestampFsm::advance(const std::string& piece) {
    SimState s{state_, min_digits_, sec_digits_, stamp_count_};
    if (!simulate(piece, s)) return false;
    state_ = s.state;
    min_digits_ = s.min_digits;
    sec_digits_ = s.sec_digits;
    stamp_count_ = s.stamp_count;
    return true;
}

void TimestampFsm::apply_logit_mask(float* logits, int vocab, const VocabTable& vt,
                                    const std::vector<int>& exempt_eos_ids) const {
    if (!logits || vocab <= 0 || vt.empty()) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int n = std::min(vocab, vt.size());

    if (state_ == State::OUTSIDE) {
        // Only tokens containing '[' can violate the FSM from OUTSIDE.
        for (int id : vt.open_bracket_tokens()) {
            if (id < 0 || id >= n) continue;
            if (stamp_count_ >= max_stamps_ || !can_accept(vt.piece(id))) {
                logits[id] = neg_inf;
            }
        }
        return;
    }

    // Currently inside a '[mm:ss]' bracket: mask every token that cannot legally continue
    // from the current FSM state. Never allow empty-piece or EOS tokens mid-bracket unless
    // no valid token would remain finite.
    std::vector<uint8_t> allowed(static_cast<size_t>(n), 0);
    int finite_allowed = 0;
    for (int id : vt.bracket_body_tokens()) {
        if (id < 0 || id >= n) continue;
        const std::string& p = vt.piece(id);
        if (!p.empty() && can_accept(p)) {
            allowed[id] = 1;
            if (std::isfinite(logits[id])) ++finite_allowed;
        }
    }
    if (finite_allowed == 0) {
        // Safety fallback: do not collapse the entire distribution to -inf.
        for (int eos : exempt_eos_ids) {
            if (eos >= 0 && eos < n) allowed[eos] = 1;
        }
        return;
    }
    for (int id = 0; id < n; ++id) {
        if (!allowed[id]) logits[id] = neg_inf;
    }
}

// -----------------------------------------------------------------------------
// DryPenalty
// -----------------------------------------------------------------------------

void DryPenalty::configure(const DryConfig& cfg, const VocabTable& vt, TaskMode mode) {
    cfg_ = cfg;

    // Build effective sequence-breaker list.
    std::vector<std::string> breakers = cfg_.sequence_breakers;
    // v3 statutory-numeral breakers replace the list in SUMMARY_BRIEF_500 only (TITLE / RAG untouched).
    if (mode == TaskMode::SUMMARY_BRIEF_500 && cfg_.brief_v3_breakers) breakers = kBriefBreakersV3;
    if (mode == TaskMode::RAG_QA && cfg_.ensure_citation_breakers_in_rag) {
        if (std::find(breakers.begin(), breakers.end(), "[") == breakers.end()) {
            breakers.emplace_back("[");
        }
        if (std::find(breakers.begin(), breakers.end(), "|") == breakers.end()) {
            breakers.emplace_back("|");
        }
    }

    int max_id = vt.size();
    for (int id : cfg_.breaker_token_ids) {
        if (id >= max_id) max_id = id + 1;
    }
    breaker_flags_.assign(static_cast<size_t>(std::max(0, max_id)), 0);

    for (int id : cfg_.breaker_token_ids) {
        if (id >= 0 && id < static_cast<int>(breaker_flags_.size())) {
            breaker_flags_[id] = 1;
        }
    }

    for (int id = 0; id < vt.size(); ++id) {
        const std::string& p = vt.piece(id);
        if (p.empty()) continue;
        for (const std::string& b : breakers) {
            if (b.empty()) continue;
            const bool hit = cfg_.match_substring ? (p.find(b) != std::string::npos) : (p == b);
            if (hit) {
                breaker_flags_[id] = 1;
                break;
            }
        }
    }
}

bool DryPenalty::is_breaker(int tok) const {
    if (tok < 0 || tok >= static_cast<int>(breaker_flags_.size())) return false;
    return breaker_flags_[tok] != 0;
}

int DryPenalty::apply(float* logits, int vocab, const std::vector<int>& history) const {
    if (!logits || vocab <= 0 || !enabled()) return 0;
    const int total = static_cast<int>(history.size());
    if (total < 2) return 0;

    const int allowed_len = std::max(1, cfg_.allowed_length);
    const int start_idx =
        (cfg_.penalty_last_n > 0 && cfg_.penalty_last_n < total) ? (total - cfg_.penalty_last_n) : 0;
    const int len = total - start_idx;
    if (len < 2) return 0;

    const int* h = history.data() + start_idx;
    const int last_tok = h[len - 1];

    // If the most recent token is a sequence breaker (e.g. '[' or '|'), DRY sequence tracking
    // resets immediately — zero penalty across the breaker boundary.
    if (is_breaker(last_tok)) return 0;

    std::unordered_map<int, int> max_match;
    for (int i = 0; i < len - 1; ++i) {
        if (h[i] != last_tok) continue;
        const int next_tok = h[i + 1];
        if (next_tok < 0 || next_tok >= vocab) continue;
        // Sequence breaker tokens themselves are never penalized.
        if (is_breaker(next_tok)) continue;

        int match_len = 1;
        while (i - match_len >= 0 && (len - 1 - match_len) >= 0) {
            const int prev_a = h[i - match_len];
            const int prev_b = h[len - 1 - match_len];
            if (prev_a != prev_b) break;
            if (is_breaker(prev_a)) break;  // Do not extend n-gram across sequence breakers.
            ++match_len;
        }

        if (match_len >= allowed_len) {
            auto it = max_match.find(next_tok);
            if (it == max_match.end() || match_len > it->second) {
                max_match[next_tok] = match_len;
            }
        }
    }

    int penalized = 0;
    for (const auto& kv : max_match) {
        const int tok = kv.first;
        const int mlen = kv.second;
        // double math then a single float cast == torch float32 `scores -= py_float` (dry_mfa_v3.py).
        const double pen = cfg_.multiplier * std::pow(cfg_.base, static_cast<double>(mlen - allowed_len));
        logits[tok] -= static_cast<float>(pen);
        ++penalized;
    }
    return penalized;
}

// -----------------------------------------------------------------------------
// OutputGuard
// -----------------------------------------------------------------------------

void OutputGuard::reset(const GenerateConfig& cfg, const VocabTable& vt) {
    if (cfg.mode == TaskMode::SUMMARY_BRIEF_500 && cfg.brief_guard.v3.enabled &&
        (vt.empty() || !vt.has_text_pieces()))
        throw std::runtime_error("OutputGuard: SUMMARY_BRIEF_500 v3 guard requires non-empty VocabTable with text pieces (call set_pieces + set_text_pieces)");
    cfg_ = cfg;
    fsm_.reset(cfg_.brief_guard.max_stamps, cfg_.brief_guard.max_min_digits);
    dry_.configure(cfg_.dry, vt, cfg_.mode);
    generated_text_.clear();
    history_.clear();
    c_live_ = 0;
}

int OutputGuard::effective_max_new() const {
    if (cfg_.mode == TaskMode::TITLE && cfg_.title_max_tokens > 0) {
        return std::min(cfg_.max_new, cfg_.title_max_tokens);
    }
    return cfg_.max_new;
}

float OutputGuard::current_period_eos_boost() const {
    // STRICTLY active ONLY in TaskMode::SUMMARY_BRIEF_500.
    if (cfg_.mode != TaskMode::SUMMARY_BRIEF_500) return 0.0f;
    const BriefGuardConfig& bg = cfg_.brief_guard;
    if (!bg.enable_period_eos_ramp) return 0.0f;

    if (bg.hard_max_chars > 0 && c_live_ >= bg.hard_max_chars) {
        return bg.hard_cap_boost;
    }
    if (c_live_ < bg.ramp_start_chars) return 0.0f;
    if (!ends_with_sentence_period(generated_text_)) return 0.0f;

    const float denom = static_cast<float>(std::max(1, bg.ramp_end_chars - bg.ramp_start_chars));
    const float alpha = std::clamp(static_cast<float>(c_live_ - bg.ramp_start_chars) / denom, 0.0f, 1.0f);
    return bg.ramp_min_boost + alpha * (bg.ramp_max_boost - bg.ramp_min_boost);
}

void OutputGuard::apply_logits(float* logits, int vocab, const VocabTable& vt) const {
    if (!logits || vocab <= 0) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // 1. enable_thinking=False enforcement: mask thinking-start tokens if configured.
    if (!cfg_.enable_thinking) {
        for (int tid : cfg_.thought_token_ids) {
            if (tid >= 0 && tid < vocab) logits[tid] = neg_inf;
        }
    }

    // 2. Brief-500 guards: STRICTLY active when mode == TaskMode::SUMMARY_BRIEF_500.
    //    Completely OFF (0 logit delta, no forced cap) in TaskMode::TITLE and TaskMode::RAG_QA.
    if (cfg_.mode == TaskMode::SUMMARY_BRIEF_500) {
        // 2a. <= 6-stamp / non-comma [mm:ss] timestamp FSM.
        if (cfg_.brief_guard.enable_timestamp_fsm && !vt.empty()) {
            std::vector<int> eos_ids;
            if (cfg_.eos_token_id >= 0) eos_ids.push_back(cfg_.eos_token_id);
            for (int id : cfg_.eos_boost_token_ids) eos_ids.push_back(id);
            fsm_.apply_logit_mask(logits, vocab, vt, eos_ids);
        }

        // 2b. Character-budget c_live [446, 488] period-EOS logit ramp.
        const float boost = current_period_eos_boost();
        if (boost > 0.0f && !fsm_.in_bracket()) {
            if (cfg_.eos_token_id >= 0 && cfg_.eos_token_id < vocab) {
                logits[cfg_.eos_token_id] += boost;
            }
            for (int id : cfg_.eos_boost_token_ids) {
                if (id >= 0 && id < vocab && id != cfg_.eos_token_id) {
                    logits[id] += boost;
                }
            }
        }
    }

    // 3. DRY repetition penalty (with '[' and '|' sequence breakers).
    if (dry_.enabled()) {
        dry_.apply(logits, vocab, history_);
    }

    // 4. dry_mfa_v3 BriefStructGuard (after DRY, as LogitsProcessorList([dry, guard]) in the reference).
    //    STRICTLY SUMMARY_BRIEF_500; TITLE and RAG_QA never reach it.
    if (cfg_.mode == TaskMode::SUMMARY_BRIEF_500 && cfg_.brief_guard.v3.enabled && !history_.empty()) {
        std::vector<int> eos_ids;
        if (cfg_.eos_token_id >= 0) eos_ids.push_back(cfg_.eos_token_id);
        for (int id : cfg_.eos_boost_token_ids) {
            if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
        }
        apply_brief_struct_v3(cfg_.brief_guard.v3, history_, eos_ids, vt, logits, vocab);
    }
}

bool OutputGuard::on_token(int tok, const VocabTable& vt) {
    history_.push_back(tok);
    const std::string& piece = vt.piece(tok);
    if (!piece.empty()) {
        generated_text_ += piece;
        c_live_ += utf8_codepoint_count(piece);  // c_live_pieces: raw-piece codepoints, not stripped chars (see mfa_guards.h)
        if (cfg_.mode == TaskMode::SUMMARY_BRIEF_500 && cfg_.brief_guard.enable_timestamp_fsm) {
            fsm_.advance(piece);
        }
    }

    // Mode-specific clean stop for TITLE: stop cleanly on '\n' (token limit enforced by effective_max_new()).
    if (cfg_.mode == TaskMode::TITLE && cfg_.title_stop_on_newline) {
        if (vt.has_newline(tok) || piece.find('\n') != std::string::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace mfa
