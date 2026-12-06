"""Live status/explore site for the AliMeeting prose-summary enrichment set.

Mirrors site/build_v2_status.py's design and detail-page layout, simplified: this corpus has no
transcription/ASR-gate stage of its own (transcripts are pre-supplied, already converted from
TextGrid by scripts/alimeeting_prepare.py), so a session is either pending generation or done.

Output: site/dist/alimeeting/index.html + site/dist/alimeeting/{session}.html.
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
:root { --bg:#fbfaf8; --fg:#1a1a1a; --muted:#6b6b6b; --line:#e3e0da; --accent:#2e5a7a;
        --ok:#2f6b4f; --warn:#8a6d1f; --bad:#a33; --cite:#eef3f6; --card:#fff; }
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
tr:hover td { background:#f2f5f7; }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
.pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11.5px;
        white-space:nowrap; }
.pass { background:#e6f0ea; color:var(--ok); }
.warn { background:#f6efda; color:var(--warn); }
.wait { background:#eef1f5; color:var(--muted); }
.stats { display:flex; flex-wrap:wrap; gap:26px; margin:14px 0 4px; }
.stat b { display:block; font-size:21px; font-weight:600; letter-spacing:-.01em; }
.stat span { color:var(--muted); font-size:12.5px; text-transform:uppercase; letter-spacing:.05em; }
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
details { margin:18px 0; }
.prose { background:#fff; border:1px solid var(--line); border-radius:6px; padding:4px 18px; line-height:1.9; }
.prose p { margin:14px 0; }
summary { cursor:pointer; color:var(--accent); font-size:14px; }
pre { white-space:pre-wrap; font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
      background:var(--card); border:1px solid var(--line); padding:14px; border-radius:6px;
      max-height:460px; overflow:auto; }
.banner { border-radius:6px; padding:11px 15px; font-size:14px; margin:0 0 16px; background:#eef3f6;
          border:1px solid #cfe0e8; }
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
            f"<a href='../v2/index.html'>corpus v2 (Legislative Yuan)</a>"
            f" <span class='refresh'>auto-refreshes every 2 min</span></nav></header>"
            f"<main>{body}</main>")


def body_len(p):
    return len(re.sub(r"[\[［][^\]］]*[\]］]|\s", "", p))


def render_detail(sid, run, lines):
    by_ts = {}
    for i, l in enumerate(lines):
        by_ts.setdefault(l.render().split("]")[0].lstrip("["), i)

    out = [f"<div class='banner'><b>Source:</b> {esc(run.get('source', 'AliMeeting'))} — a real "
           f"mainland-China business meeting, Simplified→Traditional converted, not Legislative "
           f"Yuan content. Kept out of the corpus-v2 training set; enrichment candidate only.</div>"]
    out.append(f"<p class='meta'>{run.get('teacher', '')} · {run.get('windows', 0)} windows · "
               f"{len(run.get('notes') or [])} notes · {len(run.get('summary') or [])} points · "
               f"{len(lines)} transcript lines · {run.get('elapsed_s', 0) / 60:.0f} min to generate</p>")

    gates = run.get("gates") or []
    if gates:
        items = "".join(f"<li>{esc(g.get('kind', ''))}: {esc(g.get('detail', ''))}</li>" for g in gates)
        out.append(f"<div class='banner'><b>Open mechanical gates:</b><ul>{items}</ul></div>")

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
        f"{esc(n['text'])}</div>" for n in (run.get("notes") or []))
    out.append(f"<details><summary>All {len(run.get('notes') or [])} intermediate notes</summary>"
               f"<div class='notes'>{notes}</div></details>")
    out.append(f"<details><summary>Full transcript ({len(lines)} lines)</summary>"
               f"<pre>{esc(chr(10).join(l.render() for l in lines))}</pre></details>")
    return page(sid, "".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/alimeeting/manifest.json")
    ap.add_argument("--transcripts", default="data/alimeeting/transcripts")
    ap.add_argument("--run-dir", default="runs/alimeeting/w4000")
    ap.add_argument("--out", default="site/dist/alimeeting")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifest = {s["session_id"]: s
                for s in json.load(open(args.manifest, encoding="utf-8"))["sessions"]}

    rows = []
    for sid, m in sorted(manifest.items()):
        gen_path = os.path.join(args.run_dir, f"{sid}.json")
        tr_path = os.path.join(args.transcripts, f"{sid}.txt")
        row = {"session": sid, "part": m.get("source_part", ""),
               "minutes": round(m.get("duration_s", 0) / 60)}
        if os.path.exists(gen_path):
            run = json.load(open(gen_path, encoding="utf-8"))
            gates = run.get("gates") or []
            row.update(status="open" if gates else "done",
                       notes=len(run.get("notes") or []), points=len(run.get("summary") or []),
                       gates=len(gates))
            lines = ([parse_line(l) for l in open(tr_path, encoding="utf-8").read().splitlines()
                      if l.strip()] if os.path.exists(tr_path) else [])
            open(os.path.join(args.out, f"{sid}.html"), "w", encoding="utf-8").write(
                render_detail(sid, run, lines))
        else:
            row.update(status="pending")
        rows.append(row)

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    STATUS_LABEL = {"done": ("pass", "generated"), "open": ("warn", "open gate"),
                    "pending": ("wait", "pending")}

    stats = [
        (len(rows), "sessions (Eval + Test)"),
        (counts.get("done", 0), "generated, clean"),
        (counts.get("open", 0), "generated, open gate"),
        (counts.get("pending", 0), "pending generation"),
        (sum(r.get("notes", 0) for r in rows), "notes"),
        (sum(r.get("points", 0) for r in rows), "summary points"),
    ]
    head = ["<div class='banner'><b>What this is:</b> AliMeeting (OpenSLR-119, CC BY-SA 4.0) — real "
            "mainland-China business-meeting recordings, human transcripts converted Simplified→"
            "Traditional and run through the same teacher+gates pipeline as corpus v2, to test "
            "whether the pipeline generalizes and to explore enrichment. <b>Not merged into the "
            "VoxSumDroid training corpus</b> — different domain (business meetings, not Legislative "
            "Yuan), no semantic-QA pass has been run on it (unlike corpus v2's review→fix→re-review "
            "rounds). Treat everything here as raw teacher output.</div>", "<div class='stats'>"]
    for v, label in stats:
        head.append(f"<div class='stat'><b>{esc(v)}</b><span>{esc(label)}</span></div>")
    head.append("</div>")

    body = head + ["<table><tr><th>session</th><th>part</th><th class='n'>min</th>"
                   "<th class='n'>notes</th><th class='n'>pts</th><th class='n'>gates</th>"
                   "<th>status</th></tr>"]
    order = {"open": 0, "pending": 1, "done": 2}
    for r in sorted(rows, key=lambda r: (order.get(r["status"], 9), r["session"])):
        cls, label = STATUS_LABEL[r["status"]]
        name = (f"<a href='{r['session']}.html'>{r['session']}</a>"
                if r["status"] != "pending" else r["session"])
        body.append(
            f"<tr><td>{name}</td><td>{esc(r['part'])}</td><td class='n'>{r['minutes']}</td>"
            f"<td class='n'>{r.get('notes', '')}</td><td class='n'>{r.get('points', '')}</td>"
            f"<td class='n'>{r.get('gates', '')}</td>"
            f"<td><span class='pill {cls}'>{esc(label)}</span></td></tr>")
    body.append("</table>")

    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(
        page("AliMeeting — enrichment candidate", "".join(body)))
    print(f"{len(rows)} sessions -> {args.out}/index.html; " +
          ", ".join(f"{v} {k}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
