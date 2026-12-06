"""2026-11-10 Shape gates of RD-format outputs (plans/spark_dpo5.md B1): cap hits, format validity (3-6 topic headers, then
one 「## 決定」 and one 「## 待辦」, in this order), length / rd target, duplicate sentence share. Usage: rd_shape.py TRANSCRIPTS TAG..."""
import json, os, re, statistics as S, sys
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def valid(p):
    h = [l.strip() for l in p.splitlines() if l.strip().startswith("## ")]
    return len(h) >= 5 and h[-2:] == ["## 決定", "## 待辦"] and 3 <= len(h) - 2 <= 6 and not {"## 決定", "## 待辦"} & set(h[:-2])


def shape(p, tx):
    ts = [sec(t) for t in CTS.findall(tx)]; tgt = min(2200, 400 + round(6 * (max(ts) - min(ts)) / 3600) * 100)
    b = [CAN.sub("", x).strip() for l in p.splitlines() if not l.strip().startswith("#") for x in re.split(r"(?<=[。！？])", l)]
    b = [x for x in b if len(x) > 4]
    return dict(valid=valid(p), ratio=len(p) / tgt, dup=1 - len(set(b)) / max(1, len(b)), none=bool(re.search(r"^[-*]\s*無", p, re.M)))


if __name__ == "__main__":
    tr = sys.argv[1]
    for tag in sys.argv[2:]:
        d = "runs/student/" + tag
        if not os.path.isdir(d):
            continue
        rs = []; cap = 0
        for f in os.listdir(d):
            j = json.load(open(d + "/" + f, encoding="utf-8")); p = j.get("prose_sectioned") or j.get("prose") or ""
            cap += (j.get("usage") or {}).get("completion_tokens", 0) >= 2990
            rs.append(shape(p, open(f"{tr}/{f[:-5]}.txt", encoding="utf-8").read()))
        if rs:
            r = sorted(x["ratio"] for x in rs)
            print(f"shape {tag}: n={len(rs)} capped {cap} valid {sum(x['valid'] for x in rs)}/{len(rs)} len/target median {S.median(r):.2f} "
                  f"[{r[0]:.2f}..{r[-1]:.2f}] in 0.7-1.3 {sum(0.7 <= x <= 1.3 for x in r)}/{len(r)} dup>10% {sum(x['dup'] > 0.1 for x in rs)} with '- 無' {sum(x['none'] for x in rs)}")
