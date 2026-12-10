#!/usr/bin/env python3
"""Bit-exact parity: dry_mfa_v3.py (Python reference) vs mfa::OutputGuard (C++ guard v3).

For every trace and every decode step t = 1..n the harness
  * builds the same deterministic float32 base logits on both sides (dyadic values, see base_logits),
  * runs the *real* Python processors  DryMfaLogitsProcessorV3 -> BriefStructGuardV3  on them
    (real SentencePiece tokenizer, no model, CPU only),
  * runs guard_v3_cli (C++ OutputGuard, make_brief500_v3_config) on the same token prefix,
and compares: stripped length, decoded-text hash, and the exact set of changed logits with their
float32 bit patterns. Any difference => exit code 1.

Usage:
  guard_v3_parity.py --cli <build>/guard_v3_cli [--tokenizer DIR] [--ref dry_mfa_v3.py]
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF = os.path.join(HERE, "reference", "dry_mfa_v3.py")
PINNED_REF_SHA256 = "0f3bf817a0802ede43ad38fb0ec741deec62c3a36d46663e7be81ff7f429782a"
DEFAULT_TOKS = ["/dev/shm/g0m_rco", os.path.expanduser("~/models/v5g0m/hf")]
FNV_OFF, FNV_PRIME, M64 = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1


def base_logits(V, t, salt):
    """Identical to base_logit() in guard_v3_cli.cc (uint32 wrap-around hash -> dyadic float32)."""
    i = np.arange(V, dtype=np.uint32)
    h = i * np.uint32(2654435761) + np.uint32((t * 40503) & 0xFFFFFFFF) + np.uint32((salt * 97) & 0xFFFFFFFF)
    h ^= h >> np.uint32(15)
    h *= np.uint32(2246822519)
    h ^= h >> np.uint32(13)
    v = (h >> np.uint32(8)).astype(np.int64) - 8388608
    return (v.astype(np.float32) / np.float32(1048576.0)).astype(np.float32)


def text_hash(s):
    h = FNV_OFF
    for ch in s:
        h = ((h ^ ord(ch)) * FNV_PRIME) & M64
    return h


def load_ref(path):
    import importlib.util
    # Pre-import eval.qa_score_v8 from this checkout so dry_mfa_v3.py's hardcoded
    # developer path cannot shadow it / fail on clean hosts. dry_mfa_v3.py stays untouched (PINNED_REF_SHA256).
    try:
        _root = os.path.abspath(os.path.join(HERE, "../../../.."))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        import eval.qa_score_v8  # noqa: F401
    except Exception:
        pass

    spec = importlib.util.spec_from_file_location("dry_mfa_v3_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_vocab(tok, path):
    V = len(tok)
    added = getattr(tok, "added_tokens_decoder", {}) or {}
    with open(path, "wb") as f:
        f.write(struct.pack("<I", V))
        for tid in range(V):
            piece = tok.decode([tid], skip_special_tokens=False)
            tstr = tok.convert_ids_to_tokens(tid)
            flags, text = 0, tstr.replace("▁", " ")
            at = added.get(tid)
            if at is not None and getattr(at, "special", False):
                flags |= 1
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", tstr)
            if m and not flags:
                flags |= 2
                text_b = bytes([int(m.group(1), 16)])
            else:
                text_b = text.encode("utf-8", "surrogatepass")
            pb = piece.encode("utf-8", "surrogatepass")
            f.write(struct.pack("<BI", flags, len(pb)) + pb + struct.pack("<I", len(text_b)) + text_b)
    return V


def build_cases(tok, fixtures):
    rng = np.random.default_rng(20261209)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    cases = []
    for k, v in fixtures["real"].items():
        cases.append((k, enc(v)))
    for k, v in fixtures["synthetic"].items():
        cases.append((k, enc(v)))
    real = list(fixtures["real"].values())
    # >496 stripped chars with sentence boundaries inside [446, 496): EOS ramp + hard stop + heading cap
    cases.append(("ramp_hardstop", enc(real[0] + "\n" + real[1])))
    cases.append(("ramp_hardstop_tw", enc(real[2] + "\n" + real[2].replace("盤", "市"))))
    # Dense 4-char sentences: many boundaries inside [446, 488] (ramp), one at 492 (+18 tail), then >= 496.
    pool = "會議討論預算審查計畫補助教育交通環境產業勞動衛生金融稅制地方法規決議報告"
    sents = ["".join(pool[int(x)] for x in rng.integers(0, len(pool), 4)) + "。" for _ in range(135)]
    cases.append(("ramp_dense", enc("".join(sents))))
    cases.append(("ramp_dense_nl", enc("\n".join(sents))))
    # Token-level decode model: random ids (specials, byte-fallback, anything) and pure byte runs.
    V = len(tok)
    cases.append(("random_ids", [int(x) for x in rng.integers(0, V, 160)]))
    byte_ids = [tid for tid, t in enumerate(tok.convert_ids_to_tokens(list(range(min(V, 1024)))))
                if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t)]
    if byte_ids:
        cases.append(("random_bytes", [int(x) for x in rng.choice(byte_ids, 120)]))
        # lone special token inside a byte run: specials are dropped *before* byte fusion (HF decode)
        b = byte_ids[:3] + byte_ids[3:4]
        cases.append(("byte_special_interleave", [b[0], 0, b[1], 1, b[2], b[3], 0, b[0]]))
        e = tok.encode("公司法\U0001F600第二十二條之一\U0001F680" * 3, add_special_tokens=False)
        cases.append(("emoji_bytes", [int(x) for x in e]))
    return cases


def read_out(path, cases):
    data = open(path, "rb").read()
    pos, res = 0, []
    for _, ids in cases:
        steps = []
        for _t in ids:
            stripped, h, n = struct.unpack_from("<iQI", data, pos)
            pos += 16
            arr = np.frombuffer(data, dtype="<u4", count=2 * n, offset=pos).reshape(n, 2)
            pos += 8 * n
            steps.append((stripped, h, arr))
        res.append(steps)
    assert pos == len(data), "trailing bytes in C++ output"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--allow-unpinned-ref", action="store_true", help="skip pinned sha256 check for the reference")
    ap.add_argument("--fixtures", default=os.path.join(HERE, "fixtures", "traces.json"))
    ap.add_argument("--only", default=None, help="comma separated case names")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tdir = a.tokenizer or next((p for p in DEFAULT_TOKS if os.path.isdir(p)), None)
    if not tdir or not os.path.isdir(tdir):
        raise SystemExit(f"tokenizer not found: {a.tokenizer or DEFAULT_TOKS} (pass --tokenizer DIR)")
    if not os.path.isfile(a.ref):
        raise SystemExit(f"reference not found: {a.ref}")
    tok = AutoTokenizer.from_pretrained(tdir)
    ref_sha = hashlib.sha256(open(a.ref, "rb").read()).hexdigest()
    if ref_sha != PINNED_REF_SHA256 and not a.allow_unpinned_ref:
        raise SystemExit(f"dry_mfa_v3.py sha256 mismatch: got {ref_sha} pinned {PINNED_REF_SHA256} (pass --allow-unpinned-ref to override)")
    print(f"reference : {a.ref}\n  sha256  : {ref_sha}\ntokenizer : {tdir}  (len={len(tok)}, eos={tok.eos_token_id})")
    ref = load_ref(a.ref)
    fixtures = json.load(open(a.fixtures, encoding="utf-8"))
    cases = build_cases(tok, fixtures)
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c[0] in keep]

    t0 = time.time()
    flags = ref.DryMfaLogitsProcessorV3(tok, prompt_len=0, multiplier=0.8, base=1.75, allowed_length=2).breaker_flags
    print(f"python breaker flags: {sum(flags)} breaker tokens ({time.time() - t0:.0f}s)")
    V = len(tok)
    with tempfile.TemporaryDirectory(prefix="guard_v3_parity_") as td:
        vp, cp, op = (os.path.join(td, n) for n in ("vocab.bin", "cases.bin", "out.bin"))
        export_vocab(tok, vp)
        with open(cp, "wb") as f:
            f.write(struct.pack("<II", tok.eos_token_id, len(cases)))
            for ci, (_, ids) in enumerate(cases):
                f.write(struct.pack("<II", ci + 1, len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
        t0 = time.time()
        subprocess.run([a.cli, vp, cp, op], check=True)
        print(f"C++ replay: {time.time() - t0:.1f}s")
        cpp = read_out(op, cases)

    eos = tok.eos_token_id
    cov = dict(steps=0, dry=0, ramp=0, hard_stop=0, tail18=0, frame_clone=0, h2_block=0, cjk_block=0, stripped_cmp=0)
    bad = []
    t0 = time.time()
    guard_cache = None
    for ci, ((name, ids), steps) in enumerate(zip(cases, cpp)):
        n_ok = 0
        for t in range(1, len(ids) + 1):
            base = base_logits(V, t, ci + 1)
            sc = torch.from_numpy(base.copy()).unsqueeze(0)
            inp = torch.tensor([ids[:t]], dtype=torch.long)
            proc = ref.DryMfaLogitsProcessorV3(tok, prompt_len=0, multiplier=0.8, base=1.75,
                                               allowed_length=2, cached_flags=flags)
            guard = ref.BriefStructGuardV3(tok, 0, max_h2=3)
            sc = proc(inp, sc)
            dry_only = sc.clone().numpy()[0]
            sc = guard(inp, sc)
            out = sc.numpy()[0]
            txt = tok.decode(ids[:t], skip_special_tokens=True)
            py_stripped = len(ref.strip_citations_and_format(txt))
            py_hash = text_hash(txt)
            bits_b, bits_o = base.view(np.uint32), out.view(np.uint32)
            ch = np.nonzero(bits_b != bits_o)[0]
            py_pairs = np.stack([ch.astype(np.uint32), bits_o[ch]], axis=1) if len(ch) else np.zeros((0, 2), np.uint32)
            c_stripped, c_hash, c_pairs = steps[t - 1]
            ok = (c_stripped == py_stripped and c_hash == py_hash and c_pairs.shape == py_pairs.shape
                  and bool((c_pairs == py_pairs).all()))
            cov["steps"] += 1
            cov["stripped_cmp"] += int(c_stripped == py_stripped)
            cov["dry"] += int(bool((dry_only.view(np.uint32) != bits_b).any()))
            hard = out[eos] == np.float32(1e4) and (out == np.float32(-1e9)).sum() == V - 1
            clone = out[eos] == np.float32(0.0) and (out == np.float32(-1e9)).sum() == V - 1
            cov["hard_stop"] += int(hard)
            cov["frame_clone"] += int(clone)
            if not hard and not clone:
                cov["ramp"] += int(out[eos] > dry_only[eos] + 1e-6)
                cov["tail18"] += int(out[eos] - dry_only[eos] == np.float32(18.0))
                cov["h2_block"] += int(bool((out == np.float32(-1e9)).any()))
                cov["cjk_block"] += int(bool(((out - dry_only) == np.float32(-15.0)).any()))
            if ok:
                n_ok += 1
            elif len(bad) < 10:
                d = None
                if c_pairs.shape != py_pairs.shape:
                    d = f"n_changed py={len(py_pairs)} cpp={len(c_pairs)}"
                    sp = {int(i) for i in py_pairs[:, 0]}
                    sc_ = {int(i) for i in c_pairs[:, 0]}
                    d += f" only_py={sorted(sp - sc_)[:6]} only_cpp={sorted(sc_ - sp)[:6]}"
                elif not (c_pairs == py_pairs).all():
                    j = int(np.nonzero((c_pairs != py_pairs).any(axis=1))[0][0])
                    d = f"first diff idx={int(py_pairs[j,0])} py_bits={py_pairs[j,1]:#x} cpp_bits={c_pairs[j,1]:#x}"
                bad.append(f"{name} step {t}: stripped py={py_stripped} cpp={c_stripped} "
                           f"hash_eq={c_hash == py_hash} {d}")
        print(f"  {name:28s} steps={len(ids):4d} identical={n_ok:4d}/{len(ids)}")
    print(f"python replay: {time.time() - t0:.0f}s")
    print("coverage (steps where the behaviour fired in the reference):")
    print("  " + "  ".join(f"{k}={v}" for k, v in cov.items()))
    missing = [k for k in ("dry", "ramp", "tail18", "hard_stop", "frame_clone", "h2_block", "cjk_block") if cov[k] == 0]
    for b in bad:
        print("MISMATCH", b)
    total = cov["steps"]
    if bad or missing:
        print(f"PARITY FAIL: {len(bad)}+ mismatching steps; behaviours never exercised: {missing}")
        return 1
    print(f"PARITY OK: {total}/{total} steps bit-identical (stripped length, decoded text, every logit's float32 bits) "
          f"across {len(cases)} traces")
    return 0


if __name__ == "__main__":
    sys.exit(main())
