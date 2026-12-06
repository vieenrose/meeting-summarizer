"""Build a live status site for corpus v2: every session's place in the pipeline.

Unlike v1's build_site.py (a finished, fully-reviewed 39-session dataset), v2 is generated and
reviewed continuously while this runs. This script is meant to be re-run periodically (or on a
timer) to refresh the same output directory as new transcripts, generations and QA rounds land.

Output: site/dist/v2/index.html (status table) + site/dist/v2/{session}.html (detail page, once
a session has been generated).
"""
import argparse
import glob
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from summarizer.ingest import extract_citations, parse_line  # noqa: E402

CSS = """
:root { --bg:#fbfaf8; --fg:#1a1a1a; --muted:#6b6b6b; --line:#e3e0da; --accent:#7a3b2e;
        --ok:#2f6b4f; --warn:#8a6d1f; --bad:#a33; --dead:#888; --cite:#f3ede3; --card:#fff; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.65 "Iowan Old Style",
       "Source Serif Pro", Georgia, "Noto Serif CJK TC", "PingFang TC", serif; }
header { border-bottom:1px solid var(--line); padding:26px 32px 20px; background:var(--card); }
h1 { margin:0 0 3px; font-size:22px; letter-spacing:-.01em; }
h2 { font-size:17px; margin:26px 0 12px; }
.sub { color:var(--muted); font-size:14px; }
main { max-width:1280px; margin:0 auto; padding:26px 32px 80px; }
table { border-collapse:collapse; width:100%; font-size:13.5px; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-weight:600; color:var(--muted); font-size:11.5px; text-transform:uppercase;
     letter-spacing:.06em; position:sticky; top:0; background:var(--bg); }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
tr:hover td { background:#f5f2ec; }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
.pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11.5px;
        white-space:nowrap; }
.pass { background:#e6f0ea; color:var(--ok); }
.warn { background:#f6efda; color:var(--warn); }
.fail { background:#f6e6e6; color:var(--bad); }
.wait { background:#eef1f5; color:var(--muted); }
.dead { background:#eee; color:var(--dead); }
.stats { display:flex; flex-wrap:wrap; gap:26px; margin:14px 0 4px; }
.stat b { display:block; font-size:21px; font-weight:600; letter-spacing:-.01em; }
.stat span { color:var(--muted); font-size:12.5px; text-transform:uppercase;
             letter-spacing:.05em; }
.point { border:1px solid var(--line); border-radius:6px; margin:0 0 18px; background:var(--card); }
.point > .txt { padding:14px 16px; }
.point > .ev { border-top:1px dashed var(--line); background:var(--cite); padding:10px 16px;
               font-size:13.5px; color:#333; }
.ev .ln { margin:2px 0; }
.ev .hit { font-weight:600; }
.ts { color:var(--accent); font-variant-numeric:tabular-nums; }
.meta { color:var(--muted); font-size:13px; margin:0 0 20px; }
.notes { font-size:13.5px; columns:2; column-gap:28px; }
.notes div { break-inside:avoid; margin:0 0 7px; }
.tag { font-size:11px; color:var(--warn); }
details { margin:18px 0; }
.prose { background:#fff; border:1px solid var(--line); border-radius:6px; padding:4px 18px; line-height:1.9; }
.prose p { margin:14px 0; }
summary { cursor:pointer; color:var(--accent); font-size:14px; }
pre { white-space:pre-wrap; font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
      background:var(--card); border:1px solid var(--line); padding:14px; border-radius:6px;
      max-height:460px; overflow:auto; }
.banner { border-radius:6px; padding:11px 15px; font-size:14px; margin:0 0 16px; }
.banner.qa { background:#eef1f5; border:1px solid #d5dbe4; }
.banner ul { margin:6px 0 0; padding-left:20px; }
nav { font-size:14px; }
nav a { margin-right:16px; }
.refresh { color:var(--muted); font-size:12px; }
"""


def esc(s):
    return html.escape(str(s) if s is not None else "")


def page(title, body):
    return (f"<!doctype html><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<meta http-equiv='refresh' content='120'>"
            f"<title>{esc(title)}</title><style>{CSS}</style>"
            f"<header><h1>{esc(title)}</h1>"
            f"<nav class='sub'><a href='index.html'>sessions</a> · "
            f"<a href='../alimeeting/index.html'>AliMeeting (enrichment candidate)</a>"
            f" <span class='refresh'>auto-refreshes every 2 min</span></nav></header>"
            f"<main>{body}</main>")


def body_len(p):
    return len(re.sub(r"[\[［][^\]］]*[\]］]|\s", "", p))


def render_detail(sid, run, lines):
    by_ts = {}
    for i, l in enumerate(lines):
        by_ts.setdefault(l.render().split("]")[0].lstrip("["), i)

    out = [f"<p class='meta'>{run.get('teacher', '')} · {run.get('windows', 0)} windows · "
           f"{len(run.get('notes') or [])} notes · {len(run.get('summary') or [])} points · "
           f"{len(lines)} transcript lines · {run.get('elapsed_s', 0) / 60:.0f} min to generate</p>"]

    qa = run.get("qa_review")
    if qa is not None:
        rounds = qa if isinstance(qa, list) else [qa]
        latest = rounds[-1]
        defects = latest.get("defects") or []
        if defects:
            items = "".join(
                f"<li>{esc(d.get('kind', ''))}: {esc(d.get('detail', ''))}"
                f"{' (fixed)' if d.get('fixed') else ' (left open)'}</li>" for d in defects)
            out.append(f"<div class='banner qa'><b>QA round {latest.get('round')}: "
                       f"{len(defects)} defect{'s' if len(defects) != 1 else ''} found.</b>"
                       f"<ul>{items}</ul></div>")
        else:
            out.append(f"<div class='banner qa'><b>QA round {latest.get('round')}: clean.</b> "
                       f"No defects found against the transcript"
                       f"{f' ({len(rounds)} rounds total)' if len(rounds) > 1 else ''}.</div>")
    else:
        out.append("<div class='banner qa'><b>Not yet QA-reviewed.</b> "
                    "This is the teacher's raw output.</div>")

    gates = run.get("gates") or []
    if gates:
        items = "".join(f"<li>{esc(g.get('kind', ''))}: {esc(g.get('detail', ''))}</li>" for g in gates)
        out.append(f"<div class='banner'><b>Mechanical gates still open:</b><ul>{items}</ul></div>")

    if run.get("prose"):
        paras = "".join(f"<p>{esc(x)}</p>" for x in run["prose"].split("\n\n") if x.strip())
        out.append(f"<h2>Meeting note</h2><div class='prose'>{paras}</div>")

    out.append("<h2>Summary points, with cited transcript lines</h2>")
    for point in run.get("summary") or []:
        ev = []
        for c in extract_citations(point):
            idx = by_ts.get(c)
            if idx is None:
                ev.append(f"<div class='ln'><span class='ts'>[{esc(c)}]</span> "
                          f"<i>no such line in the transcript</i></div>")
                continue
            for j in range(max(0, idx - 1), min(len(lines), idx + 3)):
                cls = "ln hit" if j == idx else "ln"
                ev.append(f"<div class='{cls}'>{esc(lines[j].render())}</div>")
        out.append(f"<div class='point'><div class='txt'>{esc(point)} "
                   f"<span class='sub'>({body_len(point)} chars)</span></div>"
                   f"<div class='ev'>{''.join(ev) or '<i>no citation</i>'}</div></div>")

    notes = "".join(
        f"<div><span class='ts'>[{esc(n['ts'])}]</span> "
        f"{('<span class=tag>(' + esc(n['tag']) + ')</span> ') if n.get('tag') else ''}"
        f"{esc(n['text'])}</div>" for n in (run.get("notes") or []))
    out.append(f"<details><summary>All {len(run.get('notes') or [])} intermediate notes</summary>"
               f"<div class='notes'>{notes}</div></details>")
    out.append(f"<details><summary>Full transcript ({len(lines)} lines)</summary>"
               f"<pre>{esc(chr(10).join(l.render() for l in lines))}</pre></details>")
    return page(sid, "".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/ivod_v2_manifest.json")
    ap.add_argument("--transcripts", default="data/v2/transcripts")
    ap.add_argument("--audio", default="data/v2/audio")
    ap.add_argument("--run-dir", default="runs/v2/w4000")
    ap.add_argument("--rejected", default="runs/v2/asr_rejected.json")
    ap.add_argument("--dead", default="data/v2/dead_sessions.json")
    ap.add_argument("--out", default="site/dist/v2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifest = {f"ivod_{s['ivod_id']}": s
                for s in json.load(open(args.manifest, encoding="utf-8"))["sessions"]}
    rejected = json.load(open(args.rejected, encoding="utf-8")) if os.path.exists(args.rejected) else {}
    dead = json.load(open(args.dead, encoding="utf-8")) if os.path.exists(args.dead) else {}

    rows = []
    for sid, m in sorted(manifest.items()):
        gen_path = os.path.join(args.run_dir, f"{sid}.json")
        tr_path = os.path.join(args.transcripts, f"{sid}.txt")
        au_path = os.path.join(args.audio, f"{sid}.m4a")
        row = {"session": sid, "committee": m.get("committee", ""),
               "minutes": m.get("duration_s", 0) // 60, "date": m.get("date", "")}

        if sid in dead:
            row.update(status="dead", detail=dead[sid])
        elif sid in rejected:
            row.update(status="rejected", detail="; ".join(rejected[sid].get("reasons") or []))
        elif os.path.exists(gen_path):
            run = json.load(open(gen_path, encoding="utf-8"))
            qa = run.get("qa_review")
            gates = run.get("gates") or []
            row.update(notes=len(run.get("notes") or []), points=len(run.get("summary") or []),
                       gates=len(gates))
            if qa is not None:
                rounds = qa if isinstance(qa, list) else [qa]
                latest = rounds[-1]
                latest_defects = latest.get("defects") or []
                n_open = sum(1 for d in latest_defects if not d.get("fixed"))
                row.update(status="qa_clean" if not latest_defects else
                           ("qa_open" if n_open else "qa_fixed"),
                           qa_round=latest.get("round", len(rounds)), qa_defects=len(latest_defects))
            else:
                row.update(status="generated")
            # render detail page
            lines = ([parse_line(l) for l in open(tr_path, encoding="utf-8").read().splitlines()
                      if l.strip()] if os.path.exists(tr_path) else [])
            open(os.path.join(args.out, f"{sid}.html"), "w", encoding="utf-8").write(
                render_detail(sid, run, lines))
        elif os.path.exists(tr_path):
            row.update(status="transcribed")
        elif os.path.exists(au_path):
            row.update(status="queued_transcribe")
        else:
            row.update(status="awaiting_audio")
        rows.append(row)

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    STATUS_LABEL = {
        "dead": ("dead", "source unavailable"),
        "rejected": ("fail", "ASR-rejected"),
        "qa_clean": ("pass", "QA clean"),
        "qa_fixed": ("pass", "QA fixed"),
        "qa_open": ("warn", "QA: open issue"),
        "generated": ("warn", "generated, QA pending"),
        "transcribed": ("wait", "queued for teacher"),
        "queued_transcribe": ("wait", "queued for transcription"),
        "awaiting_audio": ("wait", "awaiting audio"),
    }

    stats = [
        (len(rows), "sessions in manifest"),
        (counts.get("qa_clean", 0) + counts.get("qa_fixed", 0), "QA-reviewed"),
        (counts.get("generated", 0) + counts.get("qa_open", 0), "generated, QA pending"),
        (counts.get("transcribed", 0), "transcribed, awaiting teacher"),
        (counts.get("queued_transcribe", 0), "audio ready, awaiting transcription"),
        (counts.get("awaiting_audio", 0), "awaiting audio"),
        (counts.get("rejected", 0) + counts.get("dead", 0), "dropped (ASR-rejected / source unavailable)"),
    ]
    head = ["<div class='stats'>"]
    for v, label in stats:
        head.append(f"<div class='stat'><b>{esc(v)}</b><span>{esc(label)}</span></div>")
    head.append("</div>")
    head.append("<p class='meta'>Pipeline: audio fetch &rarr; VibeVoice-ASR transcription &rarr; "
                "ASR gate &rarr; Gemma-4-31B-IT-FP8 teacher (notes + summary + prose) &rarr; "
                "mechanical gates &rarr; Sonnet-5 semantic QA (review &rarr; fix &rarr; re-review "
                "until a round is clean). This page refreshes every 2 minutes.</p>")

    body = head + ["<table><tr><th>session</th><th>committee</th><th class='n'>min</th>"
                   "<th class='n'>notes</th><th class='n'>pts</th><th class='n'>gates</th>"
                   "<th>status</th><th>detail</th></tr>"]
    order = {"qa_open": 0, "generated": 1, "transcribed": 2, "queued_transcribe": 3,
             "awaiting_audio": 4, "rejected": 5, "dead": 6, "qa_fixed": 7, "qa_clean": 8}
    for r in sorted(rows, key=lambda r: (order.get(r["status"], 9), r["session"])):
        cls, label = STATUS_LABEL[r["status"]]
        status = f"<span class='pill {cls}'>{esc(label)}</span>"
        if r.get("qa_round"):
            status += f" <span class='pill wait'>round {r['qa_round']}</span>"
        name = (f"<a href='{r['session']}.html'>{r['session']}</a>"
                if r["status"] not in ("rejected", "transcribed", "queued_transcribe", "awaiting_audio", "dead")
                else r["session"])
        body.append(
            f"<tr><td>{name}</td><td>{esc(r['committee'])}</td>"
            f"<td class='n'>{r['minutes']}</td><td class='n'>{r.get('notes', '')}</td>"
            f"<td class='n'>{r.get('points', '')}</td><td class='n'>{r.get('gates', '')}</td>"
            f"<td>{status}</td><td class='sub'>{esc(r.get('detail', ''))}</td></tr>")
    body.append("</table>")

    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(
        page("Corpus v2 — pipeline status", "".join(body)))
    print(f"{len(rows)} sessions -> {args.out}/index.html; " +
          ", ".join(f"{v} {k}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
