// guard_v3_cli.cc - deterministic C++ side of the dry_mfa_v3.py parity harness (guard_v3_parity.py).
//
// Reads a binary vocab (per-token piece / text piece / flags) and a binary list of generation
// traces, replays every trace step by step through mfa::OutputGuard (DRY with statutory breakers +
// BriefStructGuard v3, via make_brief500_v3_config) on a deterministic synthetic base-logit vector,
// and writes for each step: stripped length, decoded-text hash and every logit that changed
// (index, float32 bits). The Python harness computes the same quantities with the real
// DryMfaLogitsProcessorV3 + BriefStructGuardV3 and compares them bit for bit.
//
// Binary little-endian layouts:
//   vocab : u32 V, then V x { u8 flags, u32 plen, piece[plen], u32 tlen, text[tlen] }
//   cases : u32 eos_id, u32 n_cases, then n_cases x { u32 salt, u32 n, n x i32 id }
//   out   : per case, per step t=1..n: i32 stripped, u64 text_fnv, u32 n_changed, n_changed x {u32 idx, u32 bits}
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "../mfa_guards.h"

namespace {

struct Reader {
    std::vector<unsigned char> buf;
    size_t pos = 0;
    uint32_t u32() {
        uint32_t v;
        std::memcpy(&v, buf.data() + pos, 4);
        pos += 4;
        return v;
    }
    uint8_t u8() { return buf[pos++]; }
    std::string str(size_t n) {
        std::string s(reinterpret_cast<const char*>(buf.data() + pos), n);
        pos += n;
        return s;
    }
};

bool slurp(const char* path, Reader& r) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    r.buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

// Must stay identical to base_logits() in guard_v3_parity.py. Dyadic values => exact in float32.
float base_logit(uint32_t i, uint32_t t, uint32_t salt) {
    uint32_t h = i * 2654435761u + t * 40503u + salt * 97u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    const int32_t v = static_cast<int32_t>(h >> 8) - 8388608;
    return static_cast<float>(v) / 1048576.0f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: guard_v3_cli vocab.bin cases.bin out.bin\n";
        return 2;
    }
    Reader vr, cr;
    if (!slurp(argv[1], vr) || !slurp(argv[2], cr)) {
        std::cerr << "cannot read inputs\n";
        return 2;
    }
    const uint32_t V = vr.u32();
    std::vector<std::string> pieces(V), texts(V);
    std::vector<uint8_t> flags(V);
    for (uint32_t i = 0; i < V; ++i) {
        flags[i] = vr.u8();
        const uint32_t pl = vr.u32();
        pieces[i] = vr.str(pl);
        const uint32_t tl = vr.u32();
        texts[i] = vr.str(tl);
    }
    mfa::VocabTable vt;
    vt.set_pieces(pieces);
    vt.set_text_pieces(texts, flags);

    const int eos = static_cast<int>(cr.u32());
    const uint32_t n_cases = cr.u32();
    std::ofstream out(argv[3], std::ios::binary);
    auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };

    std::vector<float> base(V), logits(V);
    for (uint32_t c = 0; c < n_cases; ++c) {
        const uint32_t salt = cr.u32();
        const uint32_t n = cr.u32();
        std::vector<int> ids(n);
        for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(cr.u32());

        mfa::GenerateConfig cfg = mfa::make_brief500_v3_config(eos);
        mfa::OutputGuard guard;
        guard.reset(cfg, vt);
        for (uint32_t t = 1; t <= n; ++t) {
            guard.on_token(ids[t - 1], vt);
            for (uint32_t i = 0; i < V; ++i) base[i] = logits[i] = base_logit(i, t, salt);
            guard.apply_logits(logits.data(), static_cast<int>(V), vt);

            const std::u32string txt = guard.decoded_text(vt);
            uint64_t h = 0xcbf29ce484222325ull;
            for (char32_t ch : txt) h = (h ^ static_cast<uint64_t>(ch)) * 0x100000001b3ull;
            w32(static_cast<uint32_t>(mfa::strip_citations_len(txt)));
            w64(h);
            std::vector<uint32_t> idx;
            for (uint32_t i = 0; i < V; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &base[i], 4);
                std::memcpy(&b, &logits[i], 4);
                if (a != b) idx.push_back(i);
            }
            w32(static_cast<uint32_t>(idx.size()));
            for (uint32_t i : idx) {
                uint32_t b;
                std::memcpy(&b, &logits[i], 4);
                w32(i);
                w32(b);
            }
        }
    }
    return out.good() ? 0 : 1;
}
