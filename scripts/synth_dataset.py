"""Build the public Hugging Face dataset folder from fully synthetic meetings only (2026-11-05). Nothing is uploaded here.
Input: pairs of synth dir (transcripts/, gold/) and generator name; optional --summaries DIR of <id>.json {"prose"} and its model.
Output: <out>/data/train.jsonl, LICENSE, stats.json. A fact keeps ts = null when the generator did not place it: never guessed.
Usage: synth_dataset.py --out data/synth_hf --source data/synth2h=Qwen3.8-27B [--summaries DIR --summary-model NAME]"""
import argparse, glob, json, os, re, shutil, sys

ANCHOR = re.compile(r"\[(\d+(?::\d{2}){1,2})\]")
LINE = re.compile(r"^\[(\d+(?::\d{2}){1,2})\] (S\d+): (.+)$")
LICENSE = os.path.expanduser("~/models/Qwen3.8-27B-nvfp4-NInfer/LICENSE")


def secs(s):
    v = 0
    for x in s.split(":"):
        v = v * 60 + int(x)
    return v


def stamp(t):
    t = int(t); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def row(sid, tx, g, generator, sdir, smodel):
    assert sid.startswith("synth_"), sid
    assert "{F" not in tx, f"{sid}: fact tag left in transcript"
    bad = [l for l in tx.splitlines() if l.strip() and not LINE.match(l)]
    assert not bad, f"{sid}: bad line {bad[0][:60]}"
    facts = [dict(id=f["id"], type=f["type"], speaker=f["speaker"], statement=f["statement"], value=f.get("value") or None, topic=f.get("topic"),
                  ts_seconds=None if f.get("ts") is None else int(f["ts"]), ts=None if f.get("ts") is None else stamp(f["ts"]),
                  value_verbatim_in_transcript=f.get("value_in_tx")) for f in g["facts"]]
    pick = lambda t: [f for f in facts if f["type"] == t]
    r = dict(id=sid, language="zh-TW+en", title=g["title"], domain=g["domain"], code_switch_level=g["mix"], latin_share=g["latin_share"],
             duration_seconds=g["seconds"], num_speakers=len(g["participants"]), participants=g["participants"],
             agenda=list(dict.fromkeys(f["topic"] for f in facts if f["topic"])), transcript=tx, facts=facts, decisions=pick("decision"), actions=pick("action"),
             generator=generator, summary=None, summary_anchors=None, summary_model=None)
    f = f"{sdir}/{sid}.json" if sdir else None
    if f and os.path.exists(f):
        p = json.load(open(f, encoding="utf-8"))["prose"]
        r.update(summary=p, summary_anchors=ANCHOR.findall(p), summary_model=smodel)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--source", nargs="+", required=True, help="DIR=GENERATOR")
    ap.add_argument("--summaries"); ap.add_argument("--summary-model"); a = ap.parse_args()
    os.makedirs(f"{a.out}/data", exist_ok=True); rows = []
    for spec in a.source:
        d, gen = spec.split("=", 1)
        for tf in sorted(glob.glob(f"{d}/transcripts/*.txt")):
            sid = os.path.basename(tf)[:-4]; gf = f"{d}/gold/{sid}.json"
            if os.path.exists(gf):
                rows.append(row(sid, open(tf, encoding="utf-8").read(), json.load(open(gf, encoding="utf-8")), gen, a.summaries, a.summary_model))
    assert len({r["id"] for r in rows}) == len(rows), "duplicate id"
    with open(f"{a.out}/data/train.jsonl", "w", encoding="utf-8") as o:
        for r in rows:
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(LICENSE, f"{a.out}/LICENSE")
    n = sum(len(r["facts"]) for r in rows); un = sum(f["ts"] is None for r in rows for f in r["facts"])
    st = dict(meetings=len(rows), hours=round(sum(r["duration_seconds"] for r in rows) / 3600, 1), mean_minutes=round(sum(r["duration_seconds"] for r in rows) / 60 / max(1, len(rows))),
              mean_latin_share=round(sum(r["latin_share"] for r in rows) / max(1, len(rows)), 3), facts=n, facts_without_timestamp=un, with_summary=sum(r["summary"] is not None for r in rows))
    json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1); print(st)
