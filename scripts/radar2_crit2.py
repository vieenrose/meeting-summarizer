"""Radar 2 axis 2 (crit 2): share of units whose summary is <= 2000 characters per 32k part.

Exact formula (reproduced bit-for-bit on the 2026-12-06 run directories):
  clen(prose) = len(re.sub(r"\\[[\\d:]+\\]", "", prose))   # strips [mm:ss] / [h:mm:ss] anchors only
  meeting-level arms (Bolt 4GB, Prime6-3.5GB, e4b mobile, e4b mobile ft v2):
      unit passes if clen(prose) <= 2000 * n_parts, n_parts = count of <meeting>__p*.txt
      in data/v5/n32k/{ds}/transcripts/ (unit = meeting)
  Prime6-2GB (per-part outputs in runs/v5parts/ltP62GBML07G-n32k-{ds}-s1):
      unit passes if clen(part output) <= 2000 (unit = one 32k part)
Mean over the 3 sets (msdev, q12, ali20) is printed as percent.

Usage: python3 scripts/radar2_crit2.py --root /path/containing/runs_and_data
(runs/ and data/ are not tracked in git; default root = repository root.)
"""
import argparse, glob, json, os, re

DS = ("msdev", "q12", "ali20")
ARMS = {
    "e4b mobile ft v2": ("runs/student/s5-{ds}-e4bOPD", "meeting"),
    "e4b mobile": ("runs/student/s5-{ds}-e4bStock", "meeting"),
    "Bolt 4GB": ("runs/student/boltBaseQ4ML07Gm6NL-n32k-{ds}-s1", "meeting"),
    "Prime6-3.5GB": ("runs/student/ltD2S12K8ML07Gm6NL-n32k-{ds}-s1", "meeting"),
    "Prime6-2GB": ("runs/v5parts/ltP62GBML07G-n32k-{ds}-s1", "part"),
}


def clen(prose):
    return len(re.sub(r"\[[\d:]+\]", "", prose))


def n_parts(root, ds, meeting):
    pat = os.path.join(root, "data/v5/n32k", ds, "transcripts", f"{meeting}__p*.txt")
    return len(glob.glob(pat))


def arm_counts(root, arm, ds):
    tmpl, unit = ARMS[arm]
    d = os.path.join(root, tmpl.format(ds=ds))
    ok = tot = 0
    files = sorted(glob.glob(os.path.join(d, "*.json")))
    if not files:
        raise FileNotFoundError(f"no units for {arm!r} in {d}: check --root / RADAR_DATA_ROOT (runs/ is not in git)")
    for f in files:
        name = os.path.basename(f)[:-5]
        prose = json.load(open(f, encoding="utf-8"))["prose"]
        if unit == "part":
            tot += 1
            ok += clen(prose) <= 2000
        else:
            k = n_parts(root, ds, name)
            tot += 1
            ok += clen(prose) <= 2000 * k
    return ok, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()
    for arm in ARMS:
        pcts, parts, pooled = [], [], [0, 0]
        for ds in DS:
            ok, tot = arm_counts(a.root, arm, ds)
            if tot == 0:
                raise ValueError(f"{arm!r} {ds}: 0 units, check --root / RADAR_DATA_ROOT")
            parts.append(f"{ds} {ok}/{tot}")
            pcts.append(100.0 * ok / tot)
            pooled[0] += ok; pooled[1] += tot
        extra = f" (pooled {pooled[0]}/{pooled[1]} = {100.0*pooled[0]/pooled[1]:.2f} %)" if ARMS[arm][1] == "part" else ""
        print(f"{arm}: " + ", ".join(parts) + f" → mean3 {sum(pcts)/3:.2f} %" + extra)


if __name__ == "__main__":
    main()
