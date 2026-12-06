"""Convert outputs -> judge_prose candidate dir ({"prose": cleaned prose}) + truncation and citation-by-quarter stats.
usage: prose_dir.py <convert dir> <journal run dir> <out candidate dir> <tag>"""
import glob, json, os, re, sys, collections
sys.path.insert(0, ".")
from eval.conversion_prompts import CITE, clean_prose, _sec
cdir, jdir, out, tag = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
q = collections.Counter(); trunc = n = chars = 0
for f in sorted(glob.glob(f"{cdir}/*.json")):
    sid = os.path.basename(f)[:-5]; r = json.load(open(f, encoding="utf-8"))
    T = json.load(open(f"{jdir}/{sid}.json", encoding="utf-8"))["timing"]["meeting_s"]
    raw = r["prose_raw"].split("<turn|>")[0].rstrip()
    trunc += not re.search(r"[。！？」）)\]]\s*$", raw); n += 1
    prose = clean_prose(raw, r["notes"]); chars += len(prose)
    json.dump({"prose": prose}, open(f"{out}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if T >= 9000:
        for c in CITE.findall(prose): q[min(3, int(4 * _sec(c) / T))] += 1
t = sum(q.values()) or 1
print(f"{tag}: n={n} truncated {trunc}/{n}, mean chars {chars // max(n, 1)}, citations by quarter (>=150 min) "
      + " / ".join(f"{q[k] / t:.2f}" for k in range(4)))
