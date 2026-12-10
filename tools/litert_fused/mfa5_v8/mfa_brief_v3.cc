// mfa_brief_v3.cc - C++ port of dry_mfa_v3.py (DryMfaLogitsProcessorV3 breakers + BriefStructGuardV3).
//
// Python reference: /media/big-disk-2/bolt/tmp/v8_brief_g2_stage4/dry_mfa_v3.py (AIW). Every
// function below mirrors one step of BriefStructGuardV3.__call__ so that the logits delta per
// decode step is bit-identical (verified by parity/guard_v3_parity.py). Python semantics that
// matter and are reproduced on purpose:
//   * str.strip()/isspace(), regex \s and \d are Unicode-aware (tables in mfa_unicode_tables.h);
//   * the text is tokenizer.decode(ids, skip_special_tokens=True) (HF ByteFallback runs);
//   * "CJK" = [一-鿿] only; non-CJK chars are *deleted* (not treated as separators)
//     before the 5-gram windows are built.
#include <algorithm>
#include <set>
#include <unordered_set>

#include "mfa_guards.h"
#include "mfa_unicode_tables.h"

namespace mfa {

const std::vector<std::string> kBriefBreakersV3 = {
    "##", "[", "]", "第", "條", "之", "項", "款", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千",
};

namespace {

constexpr float kNegBig = -1e9f;  // Python: scores[...] = -1e9

template <size_t N>
bool in_ranges(const CpRange (&r)[N], char32_t c) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c < r[mid].lo) hi = mid;
        else if (c > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_boundary(char32_t c) { return c == U'。' || c == U'！' || c == U'？' || c == U'\n'; }

// str.splitlines() line breaks.
bool is_linebreak(char32_t c) {
    return c == U'\n' || c == U'\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D ||
           c == 0x1E || c == 0x85 || c == 0x2028 || c == 0x2029;
}

std::u32string py_strip(const std::u32string& s) {
    size_t a = 0, b = s.size();
    while (a < b && py_isspace(s[a])) ++a;
    while (b > a && py_isspace(s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::u32string cjk_only(const std::u32string& s) {
    std::u32string out;
    for (char32_t c : s) if (is_cjk_unified(c)) out.push_back(c);
    return out;
}

// [零一二三四五六七八九十百千兩] (+ ASCII digits, which never survive cjk_only()).
bool is_statute_num(char32_t c, bool with_liang) {
    switch (c) {
        case U'零': case U'一': case U'二': case U'三': case U'四': case U'五': case U'六':
        case U'七': case U'八': case U'九': case U'十': case U'百': case U'千':
            return true;
        case U'兩':
            return with_liang;
        default:
            return (c >= U'0' && c <= U'9');
    }
}

// ---- regex ANY_TS_BRACKET_RE: [\[［]\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，、]\s*<time>)*[\]］] -------------
// Deterministic (no ambiguity needing backtracking, see commentary in the port notes).
bool match_time(const std::u32string& t, size_t& p) {
    size_t q = p;
    int d = 0;
    while (q < t.size() && d < 2 && py_isdigit(t[q])) { ++q; ++d; }
    if (d == 0 || q >= t.size() || t[q] != U':') return false;
    ++q;
    if (q + 2 > t.size() || !py_isdigit(t[q]) || !py_isdigit(t[q + 1])) return false;
    q += 2;
    if (q + 2 < t.size() && t[q] == U':' && py_isdigit(t[q + 1]) && py_isdigit(t[q + 2])) q += 3;
    p = q;
    return true;
}

// Returns end index (exclusive) of a citation bracket starting at i, or npos.
size_t match_ts_bracket(const std::u32string& t, size_t i) {
    if (t[i] != U'[' && t[i] != U'［') return std::u32string::npos;
    size_t p = i + 1;
    if (!match_time(t, p)) return std::u32string::npos;
    for (;;) {
        size_t q = p;
        while (q < t.size() && py_isspace(t[q])) ++q;
        if (q >= t.size() || !(t[q] == U',' || t[q] == U'，' || t[q] == U'、')) break;
        ++q;
        while (q < t.size() && py_isspace(t[q])) ++q;
        if (!match_time(t, q)) break;
        p = q;
    }
    if (p < t.size() && (t[p] == U']' || t[p] == U'］')) return p + 1;
    return std::u32string::npos;
}

}  // namespace

// -----------------------------------------------------------------------------
// Unicode helpers
// -----------------------------------------------------------------------------
bool py_isspace(char32_t c) { return in_ranges(kSpaceRanges, c); }
bool py_isdigit(char32_t c) { return in_ranges(kNdRanges, c); }
bool is_cjk_unified(char32_t c) { return c >= 0x4E00 && c <= 0x9FFF; }

namespace {
// Strict UTF-8 decode of one code point at s[i]; returns length consumed (>0) and sets cp, or 0.
size_t decode_one_strict(const std::string& s, size_t i, char32_t& cp) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    auto cont = [&](size_t k) -> int {
        if (i + k >= s.size()) return -1;
        const unsigned char c = static_cast<unsigned char>(s[i + k]);
        return (c & 0xC0u) == 0x80u ? (c & 0x3F) : -1;
    };
    if (c0 < 0x80) { cp = c0; return 1; }
    if (c0 >= 0xC2 && c0 <= 0xDF) {
        const int a = cont(1);
        if (a < 0) return 0;
        cp = ((c0 & 0x1Fu) << 6) | static_cast<unsigned>(a);
        return 2;
    }
    if (c0 >= 0xE0 && c0 <= 0xEF) {
        const int a = cont(1), b = cont(2);
        if (a < 0 || b < 0) return 0;
        cp = ((c0 & 0x0Fu) << 12) | (static_cast<unsigned>(a) << 6) | static_cast<unsigned>(b);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
        return 3;
    }
    if (c0 >= 0xF0 && c0 <= 0xF4) {
        const int a = cont(1), b = cont(2), c = cont(3);
        if (a < 0 || b < 0 || c < 0) return 0;
        cp = ((c0 & 0x07u) << 18) | (static_cast<unsigned>(a) << 12) | (static_cast<unsigned>(b) << 6) |
             static_cast<unsigned>(c);
        if (cp < 0x10000 || cp > 0x10FFFF) return 0;
        return 4;
    }
    return 0;
}
}  // namespace

std::u32string utf8_to_u32(const std::string& s) {
    std::u32string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        char32_t cp = 0;
        const size_t n = decode_one_strict(s, i, cp);
        if (n == 0) { out.push_back(0xFFFD); ++i; }
        else { out.push_back(cp); i += n; }
    }
    return out;
}

std::string u32_to_utf8(const std::u32string& s) {
    std::string out;
    for (char32_t c : s) {
        if (c < 0x80) out.push_back(static_cast<char>(c));
        else if (c < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (c >> 6)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (c >> 12)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (c >> 18)));
            out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// len(strip_citations_and_format(text))
// -----------------------------------------------------------------------------
int strip_citations_len(const std::u32string& text) {
    // 1. ANY_TS_BRACKET_RE.sub("", text)
    std::u32string no_cit;
    no_cit.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const size_t e = match_ts_bracket(text, i);
        if (e != std::u32string::npos) { i = e; continue; }
        no_cit.push_back(text[i]);
        ++i;
    }
    // 2. splitlines -> strip -> drop empty -> H2_LINE_RE group(1).strip()
    int total = 0;
    size_t i = 0;
    while (i < no_cit.size()) {
        size_t j = i;
        while (j < no_cit.size() && !is_linebreak(no_cit[j])) ++j;
        std::u32string line = py_strip(no_cit.substr(i, j - i));
        if (j < no_cit.size()) {
            if (no_cit[j] == U'\r' && j + 1 < no_cit.size() && no_cit[j + 1] == U'\n') ++j;
            ++j;
        }
        i = j;
        if (line.empty()) continue;
        size_t from = 0;
        if (line.size() >= 3 && line[0] == U'#' && line[1] == U'#' && (line[2] == U' ' || line[2] == U'\t')) {
            size_t k = 2;
            while (k < line.size() && (line[k] == U' ' || line[k] == U'\t')) ++k;
            if (k < line.size()) from = k;  // H2 line: heading marker + blanks are dropped
        }
        // 3. "".join + re.sub(r"\s+", "", ...) == count non-whitespace code points
        for (size_t k = from; k < line.size(); ++k) if (!py_isspace(line[k])) ++total;
    }
    return total;
}

// -----------------------------------------------------------------------------
// VocabTable text pieces + brief index
// -----------------------------------------------------------------------------
void VocabTable::set_text_pieces(std::vector<std::string> text, std::vector<uint8_t> flags) {
    brief_v3_.reset();
    text_pieces_ = std::move(text);
    text_flags_ = std::move(flags);
    text_flags_.resize(text_pieces_.size(), 0);
}

const std::string& VocabTable::text_piece(int id) const {
    if (!text_pieces_.empty()) {
        if (id < 0 || id >= static_cast<int>(text_pieces_.size())) return kEmpty;
        return text_pieces_[id];
    }
    return piece(id);
}

bool VocabTable::is_special_text(int id) const {
    if (id < 0 || id >= static_cast<int>(text_flags_.size())) return false;
    return (text_flags_[id] & 1u) != 0;
}

bool VocabTable::is_byte_token(int id) const {
    if (id < 0 || id >= static_cast<int>(text_flags_.size())) return false;
    return (text_flags_[id] & 2u) != 0;
}

const VocabTable::BriefV3Index& VocabTable::brief_v3_index() const {
    if (brief_v3_) return *brief_v3_;
    auto idx = std::make_unique<BriefV3Index>();
    for (int id = 0; id < size(); ++id) {
        const std::string& p = pieces_[id];
        if (p.empty()) continue;
        if (p.find("##") != std::string::npos || p.find("\n#") != std::string::npos) {
            idx->uncond_h2.push_back(id);
        } else {
            const std::u32string u = utf8_to_u32(p);
            size_t a = 0;
            while (a < u.size() && py_isspace(u[a])) ++a;
            if (a < u.size() && u[a] == U'#') idx->linestart_h2.push_back(id);
        }
        const std::u32string u = utf8_to_u32(p);
        bool any_cjk = false;
        for (char32_t c : u) if (is_cjk_unified(c)) { any_cjk = true; break; }
        if (!any_cjk) continue;
        size_t cut = 0;
        while (cut < u.size() && !is_boundary(u[cut])) ++cut;  // re.split(r"[。！？\n]", s, 1)[0]
        std::u32string cjk_pre = cjk_only(u.substr(0, cut));
        if (cjk_pre.empty()) continue;
        const bool is_long = cjk_pre.size() >= 2;  // indexed for any dup_ngram>=2; lookup filters by N
        const char32_t ch0 = cjk_pre[0];
        idx->by_first_cjk[ch0].push_back({id, cjk_pre});
        if (is_long) idx->long_cjk.push_back({id, std::move(cjk_pre)});
    }
    brief_v3_ = std::move(idx);
    return *brief_v3_;
}

// -----------------------------------------------------------------------------
// tokenizer.decode(ids, skip_special_tokens=True)
// -----------------------------------------------------------------------------
std::u32string decode_token_text(const std::vector<int>& ids, const VocabTable& vt) {
    std::u32string out;
    std::string bytes;  // current run of byte-fallback tokens
    auto flush = [&]() {
        if (bytes.empty()) return;
        bool ok = true;
        std::u32string dec;
        for (size_t i = 0; i < bytes.size();) {
            char32_t cp = 0;
            const size_t n = decode_one_strict(bytes, i, cp);
            if (n == 0) { ok = false; break; }
            dec.push_back(cp);
            i += n;
        }
        if (ok) out += dec;
        else out.append(bytes.size(), static_cast<char32_t>(0xFFFD));  // 1 U+FFFD per byte token
        bytes.clear();
    };
    for (int id : ids) {
        if (id < 0 || id >= vt.size()) continue;
        if (vt.is_special_text(id)) continue;  // dropped before the decoder chain: runs are not split
        const std::string& tp = vt.text_piece(id);
        if (vt.is_byte_token(id)) {
            if (!tp.empty()) bytes.push_back(tp[0]);
            continue;
        }
        flush();
        out += utf8_to_u32(tp);
    }
    flush();
    return out;
}

std::u32string OutputGuard::decoded_text(const VocabTable& vt) const {
    return decode_token_text(history_, vt);
}

// -----------------------------------------------------------------------------
// BriefStructGuardV3.__call__ (single batch row)
// -----------------------------------------------------------------------------
void apply_brief_struct_v3(const BriefStructV3Config& cfg, const std::vector<int>& history,
                           const std::vector<int>& eos_ids, const VocabTable& vt, float* logits,
                           int vocab) {
    if (!cfg.enabled || history.empty() || !logits || vocab <= 0 || eos_ids.empty()) return;
    { bool any_eos=false; for(int e:eos_ids) if(e>=0 && e<vocab) any_eos=true; if(!any_eos) return; }

    const std::u32string txt = decode_token_text(history, vt);
    const bool ends_nl = !txt.empty() && txt.back() == U'\n';

    // lines = txt.split("\n")
    std::vector<std::u32string> lines;
    {
        size_t a = 0;
        for (size_t i = 0; i <= txt.size(); ++i) {
            if (i == txt.size() || txt[i] == U'\n') {
                lines.emplace_back(txt.substr(a, i - a));
                a = i + 1;
            }
        }
    }
    auto starts_with_h2 = [](const std::u32string& s) {
        return s.size() >= 3 && s[0] == U'#' && s[1] == U'#' && s[2] == U' ';
    };

    // 1. max_h2 heading cap
    int h2_count = 0;
    for (const auto& ln : lines) if (starts_with_h2(py_strip(ln))) ++h2_count;
    const VocabTable::BriefV3Index& idx = vt.brief_v3_index();
    if (h2_count >= cfg.max_h2) {
        for (int tid : idx.uncond_h2) if (tid < vocab) logits[tid] = kNegBig;
        if (ends_nl) for (int tid : idx.linestart_h2) if (tid < vocab) logits[tid] = kNegBig;
    }

    auto force_eos = [&](float eos_value) {
        std::fill(logits, logits + vocab, kNegBig);
        for (int e : eos_ids) if (e >= 0 && e < vocab) logits[e] = eos_value;
    };

    // 2. frame-clone EOS stop
    if (cfg.frame_clone_stop && ends_nl && lines.size() >= 3) {
        std::vector<std::u32string> cur;
        for (size_t k = lines.size() - 1; k-- > 0;) {  // reversed(lines[:-1])
            const std::u32string s = py_strip(lines[k]);
            if (starts_with_h2(s)) break;
            if (!s.empty()) cur.push_back(s);
        }
        if (cur.size() >= 3) {
            auto stem = [](const std::u32string& s) {
                const std::u32string c = cjk_only(s);
                return std::make_pair(c.substr(0, 4), c.size() > 6 ? c.substr(c.size() - 6) : c);
            };
            const auto s0 = stem(cur[0]), s1 = stem(cur[1]), s2 = stem(cur[2]);
            if (s0 == s1 && s1 == s2 && !s0.first.empty()) {
                force_eos(0.0f);
                return;
            }
        }
    }

    // 3. [446, 488] stripped-char EOS ramp + hard stop
    const int stripped = strip_citations_len(txt);
    if (stripped >= cfg.hard_stop) {
        force_eos(cfg.hard_stop_logit);
        return;
    }
    const bool at_boundary = !txt.empty() && is_boundary(txt.back());
    if (at_boundary) {
        float delta = 0.0f;
        bool apply = false;
        if (stripped >= cfg.ramp_start && stripped <= cfg.ramp_end) {
            delta = static_cast<float>(cfg.ramp_gain * (stripped - cfg.ramp_start) /
                                       static_cast<double>(std::max(1, cfg.ramp_end - cfg.ramp_start)));
            apply = true;
        } else if (stripped > cfg.ramp_end && stripped < cfg.hard_stop) {
            delta = static_cast<float>(cfg.ramp_tail);
            apply = true;
        }
        if (apply) for (int e : eos_ids) if (e >= 0 && e < vocab) logits[e] += delta;
    }

    // 4. intra-sentence non-statutory duplicate N-CJK blocker
    const size_t N = static_cast<size_t>(std::max(2, cfg.dup_ngram));
    size_t last_boundary = txt.size();  // index after the last boundary char
    for (size_t i = txt.size(); i-- > 0;) {
        if (is_boundary(txt[i])) { last_boundary = i + 1; break; }
        if (i == 0) last_boundary = 0;
    }
    if (txt.empty()) last_boundary = 0;
    const std::u32string cjk = cjk_only(txt.substr(std::min(last_boundary, txt.size())));
    if (cjk.size() < N) return;

    std::vector<uint8_t> exempt(cjk.size(), 0);
    // STATUTE_CJK_PREFIX_RE.finditer: 第<num>+(條(之<num>+)?)?
    for (size_t i = 0; i < cjk.size();) {
        if (cjk[i] != U'第') { ++i; continue; }
        size_t j = i + 1;
        while (j < cjk.size() && is_statute_num(cjk[j], true)) ++j;
        if (j == i + 1) { ++i; continue; }
        size_t end = j;
        if (j < cjk.size() && cjk[j] == U'條') {
            end = j + 1;
            if (end < cjk.size() && cjk[end] == U'之') {
                size_t m = end + 1;
                while (m < cjk.size() && is_statute_num(cjk[m], true)) ++m;
                if (m > end + 1) end = m;
            }
        }
        for (size_t p = i; p < end; ++p) exempt[p] = 1;
        i = end;
    }
    // trailing partial statute: 第<num>+$
    for (size_t i = cjk.size(); i-- > 0;) {
        if (cjk[i] == U'第') {
            bool tail_ok = i + 1 < cjk.size();
            for (size_t p = i + 1; p < cjk.size() && tail_ok; ++p) tail_ok = is_statute_num(cjk[p], true);
            if (tail_ok) for (size_t p = i; p < cjk.size(); ++p) exempt[p] = 1;
            break;
        }
    }

    std::set<std::u32string> seen;
    for (size_t i = 0; i + N <= cjk.size(); ++i) {
        bool ex = false;
        for (size_t p = i; p < i + N; ++p) ex = ex || exempt[p];
        if (ex) continue;
        std::u32string g = cjk.substr(i, N);
        // re.match(r"^第[零一二三四五六七八九十百千0-9]+條", g)
        if (g[0] == U'第') {
            size_t k = 1;
            while (k < g.size() && is_statute_num(g[k], false)) ++k;
            if (k > 1 && k < g.size() && g[k] == U'條') continue;
        }
        seen.insert(std::move(g));
    }
    if (seen.empty()) return;

    std::unordered_set<int> penalized;
    for (size_t m_len = 1; m_len < N; ++m_len) {
        const size_t prefix_need = N - m_len;
        if (cjk.size() < prefix_need) continue;
        bool ex = false;
        for (size_t p = cjk.size() - prefix_need; p < cjk.size(); ++p) ex = ex || exempt[p];
        if (ex) continue;
        const std::u32string tail = cjk.substr(cjk.size() - prefix_need);
        for (const std::u32string& g : seen) {
            if (g.compare(0, prefix_need, tail) != 0) continue;
            const char32_t next_ch = g[prefix_need];
            const std::u32string rest = g.substr(prefix_need);
            auto it = idx.by_first_cjk.find(next_ch);
            if (it == idx.by_first_cjk.end()) continue;
            for (const auto& ct : it->second) {
                if (ct.cjk.size() >= m_len && ct.cjk.compare(0, m_len, rest) == 0) penalized.insert(ct.id);
            }
        }
    }
    for (const auto& ct : idx.long_cjk) {
        for (size_t i = 0; i + N <= ct.cjk.size(); ++i) {
            if (seen.count(ct.cjk.substr(i, N))) { penalized.insert(ct.id); break; }
        }
    }
    for (int tid : penalized) if (tid >= 0 && tid < vocab) logits[tid] -= cfg.dup_penalty;
}

GenerateConfig make_brief500_v3_config(int eos_token_id) {
    GenerateConfig c;
    c.mode = TaskMode::SUMMARY_BRIEF_500;
    c.max_new = 512;
    c.temp = 0.0f;
    c.top_k = 1;
    c.enable_thinking = false;
    c.eos_token_id = eos_token_id;
    if (eos_token_id >= 0) c.stop_token_ids = {eos_token_id};  // effective stops also unions eos in Engine::generate
    c.brief_guard.enable_period_eos_ramp = false;
    c.brief_guard.enable_timestamp_fsm = false;
    c.brief_guard.v3.enabled = true;
    c.dry.multiplier = 0.8;
    c.dry.base = 1.75;
    c.dry.allowed_length = 2;
    c.dry.penalty_last_n = 128;
    c.dry.brief_v3_breakers = true;
    return c;
}

}  // namespace mfa
