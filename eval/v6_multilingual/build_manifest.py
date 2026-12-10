#!/usr/bin/env python3
"""Issue #11: disjoint-dataset audit + reference manifest for the EN / zh-CN paired quality gate (CPU only, read-only).

Reads transcripts of the AIW corpora under --data-root (default $PRIME_DATA_ROOT or /home/luigi/meeting-summarizer/data),
never opens anything inside the frozen test directories (v6test, v8test: file NAMES only, to build the exclusion set),
never writes into --data-root. Writes manifest_multilingual_ref.json (ids, sha256, counts: no transcript text).

  python3 build_manifest.py --data-root DATA [--out manifest_multilingual_ref.json]      # (re)build
  python3 build_manifest.py --data-root DATA --check                                      # rebuild in memory and compare
  python3 build_manifest.py --materialize OUT_DIR --data-root DATA                        # write the reference transcripts

Selection (deterministic, seed in the manifest): zh-CN candidates = alimeeting + aishell4 transcripts (stored in the
corpus as Traditional script, converted from the Mandarin originals) that are in no frozen / eval split; the zh-CN
reference is the OpenCC t2s conversion of the stored transcript, its zh-TW twin is the stored transcript itself, so every
zh-CN reference has a paired zh-TW control of the same meeting. English: local transcripts classified `en` by lang_router
plus AMI adapter entries (ami_adapter.py), because only one English meeting exists locally.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lang_router as LR  # noqa: E402

DEFAULT_ROOT = os.environ.get("PRIME_DATA_ROOT", "/home/luigi/meeting-summarizer/data")
SEED = "issue11-2026-12-10"
FROZEN_DIRS = ("v6test", "v8test")          # names only; contents are never opened
# split files that are evaluation / dev / frozen sets: their meetings are excluded from the zh-CN pool
EVAL_SPLIT_RE = re.compile(r"v5test|ali20|a4test|msdev|q12|heldout38|v5long|judgecheck|rt_dev|rt_quick|degrade|bakeoff|synthdev|ivod_q")
CORPORA = {  # audit: corpus -> transcript dir (relative to data root)
    "alimeeting": "alimeeting/transcripts", "aishell4": "aishell4/transcripts", "coscup": "coscup/transcripts_nxd",
    "moneyshow": "moneyshow/transcripts", "ivod": "transcripts",
}
SIZE_RANGE = (8000, 24000)                   # characters: one 32k-token part, a real meeting
N_ZHCN = {"alimeeting": 3, "aishell4": 3}
AMI_REFS = ["IS1009c", "ES2008c", "TS3003c", "EN2002c"]
EN_LOCAL_MIN_WORDS = 3000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def write(p, text):
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def ids_in(o, out):
    """Collect strings that look like meeting ids from a split / manifest JSON."""
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(k, str):
                out.add(_norm(k))
            ids_in(v, out)
    elif isinstance(o, list):
        for v in o:
            ids_in(v, out)
    elif isinstance(o, str):
        out.add(_norm(o))


def _norm(s):
    s = s.rsplit("/", 1)[-1]
    s = re.sub(r"\.(txt|json)$", "", s)
    return re.sub(r"__.*$", "", s)


def frozen_ids(root):
    """Names only. v6test/v8test: every file name below them (any depth), reduced to its meeting id."""
    ids = set()
    for d in FROZEN_DIRS:
        base = os.path.join(root, d)
        if os.path.isdir(base):
            for _dp, _dn, fns in os.walk(base):
                for fn in fns:
                    if re.match(r"^(ivod|alimeeting|aishell4|moneyshow|coscup|ami)[_-]", fn):
                        ids.add(_norm(fn))
    return ids


def split_usage(root, universe):
    """id -> sorted list of split / manifest files (relative to root) that mention it."""
    use = defaultdict(set)
    files = glob.glob(os.path.join(root, "split*.json")) + glob.glob(os.path.join(root, "v5test", "*.json")) + \
        glob.glob(os.path.join(root, "v5long", "*.json"))
    for f in files:
        got = set()
        try:
            ids_in(json.loads(read(f)), got)
        except Exception:  # noqa: BLE001  unreadable json is skipped, not fatal
            continue
        for i in got & universe:
            use[i].add(os.path.relpath(f, root))
    return use


def t2s(text):
    try:
        from opencc import OpenCC
    except ImportError as e:
        raise SystemExit("opencc (opencc-python-reimplemented) is needed to materialize/verify zh-CN references") from e
    return OpenCC("t2s").convert(text)


def duration_s(text):
    last = 0
    for m in re.finditer(r"^\[(?:(\d+):)?(\d{1,3}):(\d{2})\]", text, re.M):
        last = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return last


def audit(root):
    out = {}
    for c, rel in CORPORA.items():
        d = os.path.join(root, rel)
        fs = sorted(f for f in os.listdir(d) if f.endswith(".txt") and not f.startswith(".")) if os.path.isdir(d) else []
        langs = Counter(LR.classify(read(os.path.join(d, f))) for f in fs)
        out[c] = {"dir": f"data/{rel}", "transcripts": len(fs), "router_langs": dict(sorted(langs.items()))}
    return out


def build(root):
    frozen = frozen_ids(root)
    universe = {f[:-4] for c in ("alimeeting", "aishell4") for f in os.listdir(os.path.join(root, CORPORA[c]))
                if f.endswith(".txt") and not f.startswith(".")}
    coscup_dir = os.path.join(root, CORPORA["coscup"])
    coscup_ids = {f[:-4] for f in os.listdir(coscup_dir) if f.endswith(".txt") and not f.startswith(".")} if os.path.isdir(coscup_dir) else set()
    usage = split_usage(root, universe | coscup_ids)
    evalset = {i for i, fs in usage.items() if any(EVAL_SPLIT_RE.search(f) for f in fs)}
    excluded = frozen | evalset | {i for i in coscup_ids if i in usage and any(EVAL_SPLIT_RE.search(f) for f in usage[i])}
    audit_counts = audit(root)

    meetings = []
    pool_counts = {}
    for corpus in ("alimeeting", "aishell4"):
        d = os.path.join(root, CORPORA[corpus])
        cands = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".txt") or f.startswith("."):
                continue
            i = f[:-4]
            if i in excluded:
                continue
            raw = read_bytes(os.path.join(d, f))
            n = len(raw.decode("utf-8"))
            if SIZE_RANGE[0] <= n <= SIZE_RANGE[1]:
                cands.append((sha(f"{SEED}:{i}".encode()), i, f, raw))
        cands.sort()
        pool_counts[corpus] = {"transcripts": audit_counts[corpus]["transcripts"],
                               "excluded_frozen_or_eval": sum(1 for f in os.listdir(d) if f[:-4] in excluded),
                               "eligible_size_ok": len(cands)}
        for _h, i, f, raw in cands[:N_ZHCN[corpus]]:
            text = raw.decode("utf-8")
            simp = t2s(text)
            tw_id, cn_id = f"zhtw_{i}", f"zhcn_{i}"
            common = {"source_id": i, "corpus": corpus, "source_path": f"data/{CORPORA[corpus]}/{f}", "source_sha256": sha(raw),
                      "chars": len(text), "lines": text.count("\n"), "duration_s": duration_s(text),
                      "training_splits": sorted(usage.get(i, []))}
            meetings.append({"ref_id": cn_id, "lang": "zh-CN", "role": "target", "twin": tw_id, **common,
                             "derive": {"op": "opencc_t2s", "tool": "opencc-python-reimplemented", "derived_sha256": sha(simp.encode())},
                             "router_lang": LR.classify(simp)})
            meetings.append({"ref_id": tw_id, "lang": "zh-TW", "role": "control", "twin": cn_id, **common, "derive": None,
                             "router_lang": LR.classify(text)})
    # English: local transcripts the router calls `en` (heavy ASR-loop transcripts are not references)
    d = coscup_dir
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".txt") or f.startswith("."):
            continue
        raw = read_bytes(os.path.join(d, f))
        text = raw.decode("utf-8")
        r = LR.detect(text)
        if r.lang == LR.EN and r.en_words >= EN_LOCAL_MIN_WORDS and f[:-4] not in excluded:
            i = f[:-4]
            meetings.append({"ref_id": f"en_{i}", "lang": "en", "role": "target", "twin": None, "source_id": i, "corpus": "coscup",
                             "source_path": f"data/{CORPORA['coscup']}/{f}", "source_sha256": sha(raw), "chars": len(text),
                             "lines": text.count("\n"), "duration_s": duration_s(text), "training_splits": sorted(usage.get(i, [])),
                             "derive": None, "router_lang": r.lang,
                             "note": "English panel (COSCUP 2022 open design, ASR); dev split " + ", ".join(sorted(re.sub(r"^split_|\.json$", "", u) for u in usage.get(i, []))) + ", no v6test/v8test overlap"})
    for a in AMI_REFS:
        meetings.append({"ref_id": f"en_ami_{a.lower()}", "lang": "en", "role": "target", "twin": None, "source_id": f"ami_{a.lower()}",
                         "corpus": "ami", "adapter": "ami_adapter.py", "ami_meeting_id": a, "source_path": None, "source_sha256": None,
                         "derive": {"op": "ami_adapter", "license": "CC BY 4.0 (AMI Meeting Corpus), not redistributed here"},
                         "status": "adapter_required",
                         "note": "public AMI corpus; transcript is generated on demand by ami_adapter.py, never committed"})
    ids = [m["ref_id"] for m in meetings]
    assert len(ids) == len(set(ids)), "duplicate ref_id"
    en_total = sum(m["lang"] == "en" for m in meetings)
    zhcn_total = sum(m["lang"] == "zh-CN" for m in meetings)
    manifest = {
        "issue": "vieenrose/PrimeMinutes#11", "purpose": "EN and zh-CN paired quality-gate reference meetings (eval only, CPU)",
        "seed": SEED, "size_range_chars": list(SIZE_RANGE),
        "counts": {"en": en_total, "en_local": sum(m["lang"] == "en" and m["corpus"] != "ami" for m in meetings), "en_ami_adapter": len(AMI_REFS),
                   "zh-CN": zhcn_total, "zh-TW_control": sum(m["lang"] == "zh-TW" for m in meetings), "meetings_total": len(meetings)},
        "exclusion": {
            "frozen_dirs_names_only": list(FROZEN_DIRS),
            "frozen_ids_count": len(frozen), "frozen_ids_sha256": sha("\n".join(sorted(frozen)).encode()),
            "eval_split_regex": EVAL_SPLIT_RE.pattern, "eval_split_ids_in_zh_pool": len(evalset & universe),
            "excluded_ids_total_sha256": sha("\n".join(sorted(excluded)).encode()),
            "note": "v6test holds 106 ivod meetings and v8test is not materialized on AIW as of 2026-12-10; the builder excludes "
                    "whatever file names exist below them. Re-run with --check after v8test is archived."},
        "pools": pool_counts, "audit": audit_counts, "meetings": meetings,
        "caveats": ["Every local alimeeting/aishell4 transcript appears in at least one training split; the gate is a PAIRED "
                    "comparison (zh-CN vs its zh-TW twin, new vs current model on the same meeting), not a generalization test.",
                    "zh-CN references are OpenCC t2s conversions of the Traditional-script corpus transcripts (the corpora store "
                    "the Mandarin originals converted to Traditional).",
                    "Only one English meeting exists locally; the remaining English references come from the public AMI corpus through ami_adapter.py."],
    }
    return manifest, excluded


def verify_disjoint(manifest, excluded):
    bad = [m["ref_id"] for m in manifest["meetings"] if m.get("source_id") in excluded]
    bad += [m["ref_id"] for m in manifest["meetings"] if re.match(r"^ivod_", m.get("source_id") or "")]
    bad += [m["ref_id"] for m in manifest["meetings"] if any(EVAL_SPLIT_RE.search(f) for f in m.get("training_splits", []))]
    return list(dict.fromkeys(bad))


def materialize(manifest, root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for m in manifest["meetings"]:
        if not m.get("source_path"):
            continue
        text = read(os.path.join(root, m["source_path"][len("data/"):]))
        if m["derive"] and m["derive"]["op"] == "opencc_t2s":
            text = t2s(text)
        write(os.path.join(out_dir, m["ref_id"] + ".txt"), text)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=os.path.join(HERE, "manifest_multilingual_ref.json"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--materialize", metavar="OUT_DIR")
    a = ap.parse_args()
    manifest, excluded = build(a.data_root)
    bad = verify_disjoint(manifest, excluded)
    if bad:
        raise SystemExit(f"OVERLAP with frozen/eval sets: {bad}")
    if a.materialize:
        print(f"materialized {materialize(manifest, a.data_root, a.materialize)} transcripts into {a.materialize}")
        return
    text = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    if a.check:
        old = read(a.out)
        print("manifest up to date" if old == text else "manifest DIFFERS from a fresh build")
        sys.exit(0 if old == text else 1)
    write(a.out, text)
    c = manifest["counts"]
    print(f"wrote {a.out}: en={c['en']} (local {c['en_local']}, ami adapter {c['en_ami_adapter']}) zh-CN={c['zh-CN']} zh-TW control={c['zh-TW_control']}; frozen ids {len(excluded)}, overlap 0")


if __name__ == "__main__":
    main()
