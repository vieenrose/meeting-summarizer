#!/usr/bin/env python3
"""Issue #11: build `[m:ss] S1: text` transcripts of public AMI meetings (e.g. ami_is1009c) on demand.

Nothing from AMI is committed to this repository (CC BY 4.0 corpus; the manifest only lists meeting ids). Two inputs:

  --ami-words DIR   AMI manual annotations ("ami_public_manual_1.6.2/words"): files {MEETING}.{A-D}.words.xml with
                    <w starttime=".." endtime=".." punc="true|false">text</w> elements (punctuation tokens have punc="true").
  --segments FILE   jsonl rows {"meeting_id","speaker_id","begin_time","end_time","text"}, e.g. exported from the
                    Hugging Face dataset `edinburghcstr/ami` (config ihm, columns meeting_id/speaker_id/begin_time/end_time/text).

Usage: ami_adapter.py MEETING_ID [MEETING_ID ...] (--ami-words DIR | --segments FILE) --out-dir DIR
Turns are merged per speaker while the pause between two words is <= --gap seconds (default 1.0); one output line per
turn, sorted by start time, speakers renamed S1, S2, ... in order of first appearance, text lower-cased AMI style kept as is.
"""
import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET


def fmt_ts(sec):
    s = int(sec)
    return f"[{s // 60}:{s % 60:02d}]"


def _words_from_xml(words_dir, meeting):
    want = meeting.lower() + "."          # AMI ids are mixed case (IS1009c); accept any case on the command line and on disk
    paths = sorted(os.path.join(words_dir, fn) for fn in os.listdir(words_dir)
                   if fn.lower().startswith(want) and fn.lower().endswith(".words.xml") and len(fn.split(".")) == 4)
    if not paths:
        raise FileNotFoundError(f"no {meeting}.*.words.xml under {words_dir}: is {meeting} a valid AMI meeting id?")
    rows = []
    for p in paths:
        spk = os.path.basename(p).split(".")[1]
        for el in ET.parse(p).getroot().iter():
            if el.tag.endswith("w") and el.get("starttime") and not el.get("punc") == "true" and (el.text or "").strip():
                rows.append((float(el.get("starttime")), float(el.get("endtime") or el.get("starttime")), spk, el.text.strip()))
    return rows


def _words_from_segments(path, meeting):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["meeting_id"].lower() == meeting.lower() and (d.get("text") or "").strip():
                rows.append((float(d["begin_time"]), float(d["end_time"]), d["speaker_id"], d["text"].strip()))
    if not rows:
        raise FileNotFoundError(f"no segments of {meeting} in {path}")
    return rows


def turns(rows, gap=1.0):
    """rows: (start, end, speaker, token-or-segment) -> merged [(start, speaker, text)]."""
    by_spk = {}
    for st, en, spk, tok in sorted(rows, key=lambda r: r[0]):      # stable: equal start times keep the source (word index) order
        t = by_spk.setdefault(spk, [])
        if t and st - t[-1][1] <= gap:
            t[-1][1] = max(en, t[-1][1]); t[-1][2].append(tok)
        else:
            t.append([st, en, [tok]])
    out = [(t[0], spk, " ".join(t[2])) for spk, ts in by_spk.items() for t in ts]
    out.sort()
    return out


def render(rows, gap=1.0):
    names, lines = {}, []
    for st, spk, text in turns(rows, gap):
        names.setdefault(spk, f"S{len(names) + 1}")
        lines.append(fmt_ts(st) + " " + names[spk] + ": " + " ".join(text.split()))
    return "\n".join(lines) + "\n"


def build(meeting, words_dir=None, segments=None, gap=1.0):
    rows = _words_from_xml(words_dir, meeting) if words_dir else _words_from_segments(segments, meeting)
    return render(rows, gap)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("meetings", nargs="+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ami-words"); g.add_argument("--segments")
    ap.add_argument("--out-dir", required=True); ap.add_argument("--gap", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for m in a.meetings:
        text = build(m, a.ami_words, a.segments, a.gap)
        p = os.path.join(a.out_dir, f"en_ami_{m.lower()}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{p}: {text.count(chr(10))} turns", file=sys.stderr)


if __name__ == "__main__":
    main()
