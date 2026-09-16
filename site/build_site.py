"""Build a static site for reviewing the dataset in a browser.

The point is judgement, not decoration: every summary point is shown next to the transcript lines
it cites, so a reviewer can check a claim without searching, and every validation failure is stated
rather than hidden. Output is plain files under site/dist, openable with no server.
"""
import argparse
import glob
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.validate_teacher import check  # noqa: E402
from summarizer.ingest import parse_line  # noqa: E402

CSS = """
:root { --bg:#fbfaf8; --fg:#1a1a1a; --muted:#6b6b6b; --line:#e3e0da; --accent:#7a3b2e;
        --ok:#2f6b4f; --bad:#a33; --cite:#f3ede3; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.65 "Iowan Old Style",
       "Source Serif Pro", Georgia, "Noto Serif CJK TC", serif; }
header { border-bottom:1px solid var(--line); padding:28px 32px; }
h1 { margin:0 0 4px; font-size:22px; letter-spacing:-.01em; }
.sub { color:var(--muted); font-size:14px; }
main { max-width:1180px; margin:0 auto; padding:28px 32px 80px; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th,td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-weight:600; color:var(--muted); font-size:12px; text-transform:uppercase;
     letter-spacing:.06em; }
tr:hover td { background:#f5f2ec; }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
.pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; }
.pass { background:#e6f0ea; color:var(--ok); }
.fail { background:#f6e6e6; color:var(--bad); }
.point { border:1px solid var(--line); border-radius:6px; margin:0 0 18px; background:#fff; }
.point > .txt { padding:14px 16px; }
.point > .ev { border-top:1px dashed var(--line); background:var(--cite); padding:10px 16px;
               font-size:13.5px; color:#333; }
.ev .ln { margin:2px 0; }
.ts { color:var(--accent); font-variant-numeric:tabular-nums; }
.meta { color:var(--muted); font-size:13px; margin:0 0 22px; }
.notes { font-size:13.5px; columns:2; column-gap:28px; }
.notes div { break-inside:avoid; margin:0 0 7px; }
details { margin:18px 0; }
summary { cursor:pointer; color:var(--accent); font-size:14px; }
pre { white-space:pre-wrap; font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
      background:#fff; border:1px solid var(--line); padding:14px; border-radius:6px;
      max-height:460px; overflow:auto; }
.warn { background:#f6e6e6; border:1px solid #e3c9c9; padding:10px 14px; border-radius:6px;
        font-size:14px; margin:0 0 18px; }
"""

TS_RE = re.compile(r"[\[［](\d{1,2}(?::\d{2}){1,2})[\]］]")


def esc(s):
    return html.escape(s or "")


def page(title, body, back=True):
    nav = '<div class="sub"><a href="index.html">← all sessions</a></div>' if back else ""
    return (f"<!doctype html><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc(title)}</title><style>{CSS}</style>"
            f"<header><h1>{esc(title)}</h1>{nav}</header><main>{body}</main>")


def render_session(session, run, lines, manifest, problems):
    by_ts = {}
    for i, l in enumerate(lines):
        by_ts.setdefault(l.render().split("]")[0].lstrip("["), i)

    parts = []
    m = manifest.get(session, {})
    parts.append(f"<p class='meta'>{esc(m.get('meeting_name', '')[:160])}<br>"
                 f"{esc(m.get('committee', ''))} · {esc(m.get('date', ''))} · "
                 f"{m.get('duration_s', 0)//60} min · {len(lines)} transcript lines · "
                 f"{run['windows']} windows · {len(run['notes'])} notes · "
                 f"<a href='{esc(m.get('ivod_url', '#'))}'>IVOD source</a></p>")
    if problems:
        parts.append(f"<div class='warn'><b>Validation failed:</b> {esc('; '.join(problems))}</div>")

    parts.append("<h2 style='font-size:17px'>Summary, with the lines each point cites</h2>")
    for point in run["summary"]:
        cites = TS_RE.findall(point)
        ev = []
        for c in cites:
            idx = by_ts.get(c)
            if idx is None:
                ev.append(f"<div class='ln'><span class='ts'>[{esc(c)}]</span> "
                          f"<i>no such line in the transcript</i></div>")
                continue
            for j in range(max(0, idx - 1), min(len(lines), idx + 3)):
                l = lines[j]
                mark = " style='font-weight:600'" if j == idx else ""
                ev.append(f"<div class='ln'{mark}>{esc(l.render())}</div>")
        parts.append(f"<div class='point'><div class='txt'>{esc(point)}</div>"
                     f"<div class='ev'>{''.join(ev) or '<i>no citation</i>'}</div></div>")

    notes = "".join(f"<div><span class='ts'>[{esc(n['ts'])}]</span> {esc(n['text'])}</div>"
                    for n in run["notes"])
    parts.append(f"<details><summary>All {len(run['notes'])} intermediate notes "
                 f"(the training targets)</summary><div class='notes'>{notes}</div></details>")
    transcript = "\n".join(l.render() for l in lines)
    parts.append(f"<details><summary>Full transcript ({len(lines)} lines)</summary>"
                 f"<pre>{esc(transcript)}</pre></details>")
    return page(f"{session}", "".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/gold/w4000")
    ap.add_argument("--transcripts", default="data/transcripts")
    ap.add_argument("--manifest", default="data/ivod_eval_manifest.json")
    ap.add_argument("--teacher", default="minimax-m3")
    ap.add_argument("--out", default="site/dist")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifest = {f"ivod_{s['ivod_id']}": s
                for s in json.load(open(args.manifest, encoding="utf-8"))["sessions"]}
    rows = []
    for path in sorted(glob.glob(os.path.join(args.run_dir, "*.json"))):
        if path.endswith(".score.json"):
            continue
        session = os.path.splitext(os.path.basename(path))[0]
        tpath = os.path.join(args.transcripts, f"{session}.txt")
        if not os.path.exists(tpath):
            continue
        run = json.load(open(path, encoding="utf-8"))
        lines = [parse_line(l) for l in open(tpath, encoding="utf-8").read().splitlines() if l.strip()]
        problems = check(run, lines, 0, 650, 0)
        chars = len(re.sub(r"\[[^\]]*\]|\s", "", "".join(run["summary"])))
        cited = sum(1 for p in run["summary"] for _ in TS_RE.findall(p))
        open(os.path.join(args.out, f"{session}.html"), "w", encoding="utf-8").write(
            render_session(session, run, lines, manifest, problems))
        rows.append({"session": session, "problems": problems, "lines": len(lines),
                     "windows": run["windows"], "notes": len(run["notes"]),
                     "points": len(run["summary"]), "chars": chars, "cites": cited,
                     "minutes": manifest.get(session, {}).get("duration_s", 0) // 60,
                     "committee": manifest.get(session, {}).get("committee", "")})

    passed = sum(1 for r in rows if not r["problems"])
    head = (f"<p class='meta'>{len(rows)} sessions · teacher <b>{esc(args.teacher)}</b> · "
            f"map-reduce over 4k-token windows · "
            f"<b>{passed}/{len(rows)}</b> pass validation. "
            f"Click a session to check every summary point against the transcript lines it cites."
            f"</p>")
    body = [head, "<table><tr><th>session</th><th>committee</th><th>min</th><th>lines</th>"
                  "<th>windows</th><th>notes</th><th>points</th><th>chars</th><th>cites</th>"
                  "<th>validation</th></tr>"]
    for r in sorted(rows, key=lambda r: (bool(r["problems"]), r["session"])):
        status = ("<span class='pill pass'>pass</span>" if not r["problems"]
                  else f"<span class='pill fail'>{esc('; '.join(r['problems'])[:60])}</span>")
        body.append(f"<tr><td><a href='{r['session']}.html'>{r['session']}</a></td>"
                    f"<td>{esc(r['committee'])}</td><td>{r['minutes']}</td><td>{r['lines']}</td>"
                    f"<td>{r['windows']}</td><td>{r['notes']}</td><td>{r['points']}</td>"
                    f"<td>{r['chars']}</td><td>{r['cites']}</td><td>{status}</td></tr>")
    body.append("</table>")
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(
        page("Meeting summarizer — dataset review", "".join(body), back=False))
    print(f"{len(rows)} sessions -> {args.out}/index.html  ({passed} pass, {len(rows)-passed} fail)")


if __name__ == "__main__":
    main()
