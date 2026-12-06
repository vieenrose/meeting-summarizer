"""2026-11-06 SFT rows from Qwen3.8-27B 500F targets (k=1) on the 2000 synthetic meetings, judged by local 27B without thinking.
Same shape filter as build_onepass_rows_p500 (drops targets cut at the token cap), contradicted share <= --maxbad. Usage: build_rows_synth.py OUT.jsonl [--maxbad 0.20] [--ctx 98304]"""
import argparse, collections, glob, json, os, re
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--maxbad", type=float, default=0.20); ap.add_argument("--ctx", type=int, default=98304); a = ap.parse_args()
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/media/big-disk-2/lfm3/LFM3-1.7B/tokenizer.json")
n_tok = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""', open("eval/onepass_summary.py", encoding="utf-8").read(), re.S).group(1)
LIST = re.compile(r"^\s*(?:[-*•·▪]|\d+[.)、．]|[（(][一二三四五六七八九十\d]+[)）]|[一二三四五六七八九十]+[、.．]|#{1,6}\s|\*\*)", re.M)
verd = collections.defaultdict(list)
for f in glob.glob("reports/synth_train_judge/tx_chunk_*.json"):
    for r in json.load(open(f, encoding="utf-8"))["rows"]: verd[r["id"]].append(r["verdict"])
st = collections.Counter(); bad_kept = []
with open(a.out, "w", encoding="utf-8") as out:
    for p in sorted(glob.glob("runs/teacher/q38-p500f-synth-s1/*.json")):
        sid = os.path.basename(p)[:-5]; prose = json.load(open(p, encoding="utf-8"))["prose"].strip(); v = verd.get(sid)
        n = n_tok(prose)
        if not v: st["no_verdict"] += 1; continue
        if len(re.findall(r"\[\d+:\d\d\]", prose)) < 4 or not 300 <= n <= 700 or LIST.search(prose): st["bad_shape"] += 1; continue
        bad = v.count("contradicted") / len(v)
        if bad > a.maxbad: st["too_contradicted"] += 1; continue
        user = PROMPT.format(tx=open(f"data/synth_train/tx_all/{sid}.txt", encoding="utf-8").read())
        if n_tok(user) + n > a.ctx: st["over_ctx"] += 1; continue
        out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": prose}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
        st["rows"] += 1; st["m" if sid.startswith("synth_1") else "g"] += 1; bad_kept.append(bad)
print(dict(st), "mean contradicted share kept %.3f" % (sum(bad_kept) / max(1, len(bad_kept))))
