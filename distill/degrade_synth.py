"""2026-11-06: test whether transcript cleanliness explains the synthetic/real contradiction gap. Degrades synthetic transcripts with one factor or all.
Usage: degrade_synth.py <src_dir> <split.json> <out_root> -> <out_root>/{asr,frag,diar,all}/<id>.txt. Rates are rough guesses from reading ali/ivod, not calibrated."""
import json, os, random, re, sys, zlib, collections as C
from pypinyin import lazy_pinyin
src, split, root = sys.argv[1:4]
ids = json.load(open(split))["heldout"]
HAN = re.compile(r"[一-鿿]")
LINE = re.compile(r"\[((?:\d+:)?\d+:\d+)\]\s*(S\d+):\s*(.*)")
FILL = ["嗯", "對", "嗯嗯", "對對", "啊", "好", "就是", "那個", "呃"]
sec = lambda t: sum(int(x) * 60 ** k for k, x in enumerate(reversed(t.split(":"))))
fmt = lambda s: f"{s//3600}:{s%3600//60:02d}:{s%60:02d}" if s >= 3600 else f"{s//60}:{s%60:02d}"
homo = C.defaultdict(list)
for i in ids:
    for ch in set(HAN.findall(open(f"{src}/{i}.txt", encoding="utf-8").read())):
        homo[lazy_pinyin(ch)[0]].append(ch)
def asr(L, r):  # homophone substitutions; digits read as Han numerals as the real ASR often does
    def ch(c):
        o = [x for x in homo[lazy_pinyin(c)[0]] if x != c]
        return r.choice(o) if o and r.random() < .06 else c
    return [(t, s, re.sub(r"\d", lambda m: "零一二三四五六七八九"[int(m[0])] if r.random() < .3 else m[0], HAN.sub(lambda m: ch(m[0]), x))) for t, s, x in L]
def frag(L, r):  # break turns at punctuation, interleave short pieces, drop some punctuation
    out = []
    for k, (t, s, x) in enumerate(L):
        p = [q for q in re.split(r"[，。？！,.?!]", x) if q.strip()] or [x]
        nxt = L[k + 1][0] if k + 1 < len(L) else t + 3
        out += [(t + (nxt - t) * j // len(p), s, q.strip()) for j, q in enumerate(p)]
    return out
def diar(L, r):  # speaker label errors, swapped neighbours, backchannel filler
    spk = sorted({s for _, s, _ in L}); out = []
    for t, s, x in L:
        out.append((t, r.choice(spk) if r.random() < .08 else s, x))
        if r.random() < .2: out.append((t, r.choice(spk), r.choice(FILL)))
    for k in range(len(out) - 1):
        if r.random() < .05: out[k], out[k + 1] = (out[k][0], *out[k + 1][1:]), (out[k + 1][0], *out[k][1:])
    return out
ARMS = {"asr": [asr], "frag": [frag], "diar": [diar], "all": [frag, diar, asr]}
for arm, fs in ARMS.items():
    os.makedirs(f"{root}/{arm}", exist_ok=True)
    for i in ids:
        L = [(sec(m[1]), m[2], m[3]) for l in open(f"{src}/{i}.txt", encoding="utf-8") if (m := LINE.match(l.strip()))]
        r = random.Random(zlib.crc32(f"{arm}{i}".encode()))
        for f in fs: L = f(L, r)
        open(f"{root}/{arm}/{i}.txt", "w", encoding="utf-8").write("".join(f"[{fmt(t)}] {s}: {x}\n" for t, s, x in L))
print(len(ids), "sessions", list(ARMS))
