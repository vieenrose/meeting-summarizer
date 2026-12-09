# dry_mfa_v3 ↔ `mfa::OutputGuard` parity (Prime8 `SUMMARY_BRIEF_500`)

Bit-exact C++ port of the Python reference `dry_mfa_v3.py` (AIW `v8_brief_g2_stage4`,
sha256 `0f3bf817a0802ede43ad38fb0ec741deec62c3a36d46663e7be81ff7f429782a`):

| Behaviour (Python)                                   | C++                                                     |
|------------------------------------------------------|---------------------------------------------------------|
| `BRIEF_BREAKERS_V3` (statutory numerals, `##`, `[ ]`) | `kBriefBreakersV3`, `DryConfig::brief_v3_breakers`      |
| `BriefStructGuardV3` heading cap `max_h2=3`          | `apply_brief_struct_v3` (`mfa_brief_v3.cc`)             |
| frame-clone EOS stop                                 | idem                                                    |
| `[446, 488]` stripped-char EOS ramp (+18 tail, hard stop ≥ 496) | idem (`strip_citations_len`)                 |
| intra-sentence duplicate 5-CJK blocker (−15.0, statute exemption) | idem                                       |

Everything is **opt-in** (`BriefGuardConfig::v3.enabled`, `DryConfig::brief_v3_breakers`; one call:
`make_brief500_v3_config()`) and active **only** in `TaskMode::SUMMARY_BRIEF_500`. TITLE / RAG_QA are
unaffected (unit tests `test_brief_v3_guards`, section 6). DRY now computes in `double` and casts once to
`float`, which is what `scores -= py_float` does in torch float32.

The engine needs the text model of the tokenizer: after `set_vocab_pieces()` call
`set_vocab_text_pieces(text, flags)` (flags bit0 = special token, bit1 = byte-fallback token whose text is
the raw byte) — see `export_vocab()` in `guard_v3_parity.py` for the exact derivation from a HF tokenizer.

## Run

```bash
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release <repo>/tools/litert_fused/mfa5_v8 && ninja -j4
./test_v8_guards                                  # unit tests
python3 parity/guard_v3_parity.py --cli ./guard_v3_cli   # CPU only, ~15 s
```

Needs `torch`, `transformers`, `opencc`, the reference file (`--ref`) with its `eval.qa_score_v8` import,
and a Gemma-4 tokenizer dir (`--tokenizer`, default `/dev/shm/g0m_rco` or `~/models/v5g0m/hf`).
For each decode step of each trace it feeds identical dyadic float32 base logits to both sides and compares
stripped length, decoded-text hash and the float32 bit pattern of every changed logit.
It fails (exit 1) if any step differs **or** if a behaviour (DRY, ramp, +18 tail, hard stop, frame clone,
heading block, 5-CJK block) never fired, so a green run cannot be vacuous.
`parity_log.txt` is the committed output.

Traces: the 3 requested real generations of `eval_v3s40_guardv3.json` (`ivod_11483__p0/p1`,
`moneyshow_20260709__p0`, re-tokenized), synthetic ones (`fixtures/traces.json`: frame clone, duplicate
5-gram + statutes, citations + Unicode digits, heading flood), long dense-ramp cases and token-level
cases (random ids, byte-fallback runs, specials interleaved with bytes, emoji).
The 3 real traces end at 323/191/194 stripped chars and so never reach the ramp or hard stop on their own;
`ramp_hardstop*` / `ramp_dense*` concatenate/extend them to cross [446, 496].

## Regenerating `mfa_unicode_tables.h`

```python
import sys, unicodedata
def ranges(pred):
    out, s = [], None
    for c in range(sys.maxunicode + 1):
        if pred(chr(c)):
            s = c if s is None else s
        elif s is not None:
            out.append((s, c - 1)); s = None
    return out
nd = ranges(lambda ch: unicodedata.category(ch) == "Nd")   # regex \d
sp = ranges(lambda ch: ch.isspace())                       # regex \s, str.strip()
```
