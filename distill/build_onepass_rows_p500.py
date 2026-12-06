"""2026-11-03 LFM3 one-pass SFT rows, prose ~500 tokens, rejection sampling over 3 Qwen3.8-27B samples per transcript.
Per session: shape filter (anchors, token band, list/heading detector), then the Haiku judge_prose_tx verdicts
(reports/p500sel/tx_<dom><suffix>.json) rank the survivors: fewest contradicted, then unsupported, then uncited share.
Sessions whose best sample still has > MAXBAD contradicted share are dropped. Rows {"session","messages","loss_turns"}.
Usage: build_onepass_rows_p500.py OUT.jsonl [--max-tokens-ctx 32768] [--exclude split.json ...]"""
import argparse, json, os, re
from collections import defaultdict
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--ctx", type=int, default=65536, help="drop rows whose prompt+reply exceed this many tokens")
ap.add_argument("--exclude", nargs="*", default=[], help="split json files (heldout list) kept out of SFT")
ap.add_argument("--src", default="p500", help="p500: q38-p500-train-* + reports/p500sel; p500b: q38-p500b-train-*-s{0,1,2} + reports/p500b_train; p500f: -s{1,2,3}, prompt PROMPT_PROSE_500F")
ap.add_argument("--maxbad", type=float, default=0.15, help="drop a session if best sample contradicted share exceeds this")
a = ap.parse_args()
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/media/big-disk-2/lfm3/LFM3-1.7B/tokenizer.json")   # AutoTokenizer fails on the LFM3 rope config
src = open(os.path.join(root, "eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""' if a.src == "p500f" else r'PROMPT_PROSE_500 = """(.*?)"""', src, re.S).group(1)
excl = {s for f in a.exclude for s in json.load(open(f))["heldout"]}
LIST = re.compile(r"^\s*(?:[-*•·▪]|\d+[.)、．]|[（(][一二三四五六七八九十\d]+[)）]|[一二三四五六七八九十]+[、.．]|#{1,6}\s|\*\*)", re.M)

def shape_ok(p):
    n = len(tok.encode(p, add_special_tokens=False).ids)
    return len(re.findall(r"\[\d+:\d\d\]", p)) >= 4 and 300 <= n <= 700 and not LIST.search(p)

out = open(a.out, "w", encoding="utf-8"); stats = defaultdict(int); picks = defaultdict(int)
for tag, tr in [("ms", "data/moneyshow/transcripts"), ("ali", "data/alimeeting/transcripts"), ("ivod", "data/v2/transcripts"),
                 ("a4a", "data/aishell4/transcripts"), ("a4b", "data/aishell4/transcripts")]:
    verd = {}
    SUF = {"p500": ["", "-s1", "-s2"], "p500b": ["-s0", "-s1", "-s2"], "p500f": ["-s1", "-s2", "-s3"]}[a.src]
    RUN = f"q38-{a.src}-train-"
    TX = (lambda suf: f"reports/p500sel/tx_{tag}{suf}.json") if a.src == "p500" else (lambda suf: f"reports/{a.src}_train/tx_{tag}{suf}.json")
    if not any(os.path.exists(os.path.join(root, TX(suf))) for suf in SUF):
        continue
    for k, suf in enumerate(SUF):
        if not os.path.exists(os.path.join(root, TX(suf))):
            continue
        for r in json.load(open(os.path.join(root, TX(suf))))["rows"]:
            verd.setdefault((r["id"], k), []).append(r["verdict"])
    for f in sorted(os.listdir(os.path.join(root, f"runs/teacher/{RUN}{tag}{SUF[0] if a.src == 'p500f' else SUF[1]}"))):
        sid = f[:-5]
        if sid in excl:
            stats["excluded"] += 1; continue
        cands = []
        for k, suf in enumerate(SUF):
            p = os.path.join(root, f"runs/teacher/{RUN}{tag}{suf}", f)
            if not os.path.exists(p):
                continue
            prose = json.load(open(p, encoding="utf-8"))["prose"].strip()
            v = verd.get((sid, k), [])
            if not shape_ok(prose) or not v:
                continue
            n = len(v); bad = v.count("contradicted"); uns = v.count("unsupported"); unc = v.count("uncited")
            cands.append(((bad, uns, unc / n, k), bad / n, prose, k))
        if not cands:
            stats["no_valid_sample"] += 1; continue
        key, badshare, prose, k = min(cands)
        if badshare > a.maxbad:
            stats["too_contradicted"] += 1; continue
        tx = open(os.path.join(root, tr, sid + ".txt"), encoding="utf-8").read()
        user = PROMPT.format(tx=tx)
        if len(tok.encode(user, add_special_tokens=False).ids) + len(tok.encode(prose, add_special_tokens=False).ids) > a.ctx:
            stats["over_ctx"] += 1; continue
        out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": user},
                  {"role": "assistant", "content": prose}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
        stats["rows"] += 1; picks[k] += 1; stats["bad_sum_x100"] += int(100 * badshare)
print(dict(stats), "picked sample idx", dict(picks), "mean contradicted share of kept %.3f" % (stats["bad_sum_x100"] / 100 / max(1, stats["rows"])))
