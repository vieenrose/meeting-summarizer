"""2026-11-14 round 4 (psent2-L): stop pairs for sentence-localised DPO.
The stop probe (reports/v5_pstop_probe.json) showed sentence DPO lowers log P(<turn|>) at the answer end by 0.12-0.21 nats:
no pair ever contained the stop decision. Two pair kinds, from Bolt's own pool32 outputs (4 seeds) of the sessions in
data/v5/pairs_repair32.jsonl:
  end : prefix = whole output, chosen = "<turn|>",  rejected = Bolt's forced continuation with <turn|> banned (one sentence)
  sec : prefix = output up to a section-final 。 (before "\\n\\n## "), chosen = the real "\\n\\n## <title>" line,
        rejected = forced continuation with "\\n\\n"/"\\n" banned (one more sentence in the section)
Rows match dpo_long.py sentence mode (prefix/chosen/rejected, no end token appended).
Usage: v5_stop_pairs.py OUT.jsonl [--bolt http://127.0.0.1:8796] [--sec-per-output 1]
"""
import argparse, json, random
import requests

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--bolt", default="http://127.0.0.1:8796")
ap.add_argument("--sec-per-output", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); random.seed(a.seed)
EOS, NL2 = 106, 108


def nl_ids():
    ids = set([NL2])
    for s in ("\n", "\n\n\n"):
        ids.update(requests.post(f"{a.bolt}/tokenize", json={"content": s}).json()["tokens"])
    return sorted(ids)


def cont(tpl, prefix, ban, seed, loose=False):
    o = requests.post(f"{a.bolt}/completion", json={"prompt": tpl + prefix, "n_predict": 120, "temperature": 1.0, "seed": seed,
                                                     "stop": ["。"] if not loose else ["。", "\n\n- "], "logit_bias": [[t, False] for t in ban], "cache_prompt": True}).json()
    t = o["content"]
    if o.get("stopping_word") == "。":
        t += "。"
    return t if len(t.strip()) >= 6 and (loose or t.endswith("。")) else None


NLS = nl_ids()
rows = [json.loads(l) for l in open("data/v5/pairs_repair32.jsonl")]
n = {"end": 0, "sec": 0}
with open(a.out, "w", encoding="utf-8") as f:
    for r in rows:
        tpl = requests.post(f"{a.bolt}/apply-template", json={"messages": r["prompt"]}).json()["prompt"]
        for s in (1, 2, 3, 4):
            try:
                o = json.load(open(f"runs/v5parts/pool32-{r['dom']}-s{s}/{r['session']}.json"))
            except FileNotFoundError:
                continue
            text = o["plan"] + "\n\n" + o["prose"]
            base = dict(session=r["session"], dom=r["dom"], prompt=r["prompt"], weight=1.0)
            c = cont(tpl, text, [EOS], 100 + s, loose=True)  # past the end any continuation is wrong; may be cut at 120 tokens
            if c:
                f.write(json.dumps(dict(base, kind="end", prefix=text, chosen="<turn|>", rejected=c), ensure_ascii=False) + "\n"); n["end"] += 1
            cut = [i + 1 for i in range(len(text)) if text.startswith("。\n\n## ", i)]
            for i in random.sample(cut, min(a.sec_per_output, len(cut))):
                line_end = text.find("\n", i + 2)
                chosen = text[i:line_end if line_end > 0 else len(text)]
                c = cont(tpl, text[:i], NLS + [EOS], 200 + s)
                if c:
                    f.write(json.dumps(dict(base, kind="sec", prefix=text[:i], chosen=chosen, rejected=c), ensure_ascii=False) + "\n"); n["sec"] += 1
            f.flush()
print(n)
