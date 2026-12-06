"""2026-11-09 Flatten a sectioned summary (## headers, - bullets) into plain sentences for the sentence judges and coverage.
Headers and '- 無' bullets are dropped; a line ending with an anchor gets a '。'. Usage: flatten_sections.py IN OUT"""
import glob, json, os, re, sys
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
for f in glob.glob(src + "/*.json"):
    d = json.load(open(f, encoding="utf-8")); out = []
    for l in d["prose"].splitlines():
        l = l.strip()
        if not l or l.startswith("#") or re.fullmatch(r"[-*]\s*無[。.]?", l):
            continue
        l = re.sub(r"^[-*]\s*", "", l)
        if re.search(r"\]\s*$", l):
            l += "。"
        out.append(l)
    d["prose_sectioned"] = d["prose"]; d["prose"] = "".join(out)
    json.dump(d, open(os.path.join(dst, os.path.basename(f)), "w", encoding="utf-8"), ensure_ascii=False)
