"""Code-only compression pass: strip filler phrases and drop near-duplicate items within a time window.
No model involved. Input/output: runs/student/<arm>/<sid>.json {"prose"}; [m:ss] anchors are copied untouched.
Used to measure how much of a list is redundant before any further training."""
import argparse, glob, json, os, re

ITEM = re.compile(r"^\s*\[(\d+):(\d{2})(?::(\d{2}))?\]\s*")
FILLER = [  # reporting verbs and hedges that carry no fact; removed only when followed by more text
    (re.compile(r"(發言者|講者|主持人)?(分析|表示|指出|認為|提到|強調|說明|談到)[，,：:]?(?=.)"), ""),
    (re.compile(r"(基本上|其實|這個部分|那麼|就是說|所謂的?)"), ""),
    (re.compile(r"[，,]\s*(因此|所以)?(值得|需要)?(關注|注意)[。.]?$"), "。"),
    (re.compile(r"\s+"), " "),
]


def secs(m):
    a, b, c = m.group(1), m.group(2), m.group(3)
    return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)


def grams(s):
    s = re.sub(r"[\s，。、：:,.;；!?！？「」『』()（）]", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def compress(prose, window, thr, filler):
    out, kept = [], []  # kept: (t, grams, index in out)
    for line in prose.splitlines():
        m = ITEM.match(line.replace("**", ""))
        if not m:
            out.append(line)
            continue
        line = line.replace("**", "")
        head, body = line[:m.end()], line[m.end():]
        if filler:
            for rx, rep in FILLER:
                body = rx.sub(rep, body).strip()
        t, g = secs(m), grams(body)
        dup = None
        for kt, kg, ki in kept:
            if abs(t - kt) <= window and g and kg and len(g & kg) / min(len(g), len(kg)) >= thr:
                dup = ki
                break
        if dup is not None:  # keep the longer wording of the two at the earlier anchor
            ph, pb = out[dup]
            if len(body) > len(pb):
                out[dup] = (ph, body)
            continue
        kept.append((t, g, len(out)))
        out.append((head, body))
    lines = [x if isinstance(x, str) else x[0] + x[1] for x in out]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=180)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--no-filler", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n0 = n1 = 0
    for f in sorted(glob.glob(a.src + "/*.json")):
        p = json.load(open(f))["prose"]
        q = compress(p, a.window, a.thr, not a.no_filler)
        n0, n1 = n0 + len(p), n1 + len(q)
        json.dump({"prose": q}, open(os.path.join(a.out, os.path.basename(f)), "w"), ensure_ascii=False)
    print(f"{a.src} -> {a.out}: chars {n0} -> {n1} ({1 - n1 / n0:.1%} shorter)")
