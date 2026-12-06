"""On-policy distillation data: the student's own reading calls, scored token by token by a teacher on vLLM.

Input: reading traces of the student on TRAIN sessions, written by eval/realtime_agent.py --dump-prompts (each
reading call stores the exact prompt messages it was sent). Each call becomes one row
    {"session", "messages": prompt + [student reply], "loss_turns": [last]}
and the teacher (a vLLM server with the same tokenizer, e.g. Gemma-4-31B) returns its top-k next-token
distribution at every reply position (prompt_logprobs). distill/sft_mobile_qat.py --kd <out-kd> --kd-weight 1.0
then trains the student towards the teacher on the student's own states (GKD with forward KL, arXiv 2306.13649).

Held-out sessions are refused (asserted).
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import requests
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.haiku_list_targets import heldout  # noqa: E402
from distill.sft_agent import encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8700/v1")
    ap.add_argument("--model", default="judge")
    ap.add_argument("--tokenizer", default="unsloth/gemma-4-E2B-it-qat-mobile")
    ap.add_argument("--k", type=int, default=20, help="vLLM caps prompt_logprobs at --max-logprobs (default 20)")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--out-rows", required=True)
    ap.add_argument("--out-kd", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    bad = heldout()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = []
    for d in a.traces:
        for f in sorted(glob.glob(f"{d}/*.json")):
            sid = os.path.basename(f)[:-5]
            assert sid not in bad, sid
            for t in json.load(open(f, encoding="utf-8"))["trace"]:
                # a reply that hit max_tokens without NEXT would get an end token the student never emitted
                if "prompt" in t and "reply" in t and t["reply"].rstrip().endswith("NEXT"):
                    rows.append({"session": sid, "messages": t["prompt"] + [{"role": "assistant", "content": t["reply"]}],
                                 "loss_turns": [len(t["prompt"])]})
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} reading calls from {len({r['session'] for r in rows})} sessions", flush=True)

    def one(r):
        ids, labels = encode(tok, r)
        pos = (labels[1:] != -100).nonzero().squeeze(-1)
        for _ in range(3):
            try:
                j = requests.post(a.url + "/completions", timeout=900, json={
                    "model": a.model, "prompt": ids.tolist(), "max_tokens": 1, "temperature": 0,
                    "prompt_logprobs": a.k}).json()
                plp = j["choices"][0]["prompt_logprobs"]
                break
            except (KeyError, requests.RequestException, ValueError):
                plp = None
        if plp is None or len(plp) != len(ids):
            return None
        tid, tlp, nll = [], [], 0.0
        for p in pos.tolist():
            d = plp[p + 1]                          # distribution over token p+1 given tokens <= p
            top = sorted(((v["rank"], int(k), v["logprob"]) for k, v in d.items() if v.get("rank") and v["rank"] <= a.k))
            top = (top + [(0, top[-1][1], -1e4)] * a.k)[:a.k]   # pad (rare) with zero-mass entries
            tid.append([x[1] for x in top])
            tlp.append([x[2] for x in top])
            nll -= d[str(int(ids[p + 1]))]["logprob"]
        return {"pos": pos.to(torch.int32), "ids": torch.tensor(tid, dtype=torch.int32),
                "lp": torch.tensor(tlp, dtype=torch.float16), "teacher_nll": nll / max(1, len(pos))}

    items = list(ThreadPoolExecutor(a.parallel).map(one, rows))
    keep = [i for i, x in enumerate(items) if x is not None]
    print(f"scored {len(keep)}/{len(rows)}; mean teacher NLL of student tokens "
          f"{sum(items[i]['teacher_nll'] for i in keep) / max(1, len(keep)):.3f}", flush=True)
    with open(a.out_rows, "w", encoding="utf-8") as fo:
        for i in keep:
            fo.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    os.makedirs(os.path.dirname(a.out_kd) or ".", exist_ok=True)
    torch.save({"rows": a.out_rows, "teacher": a.model, "k": a.k, "items": [items[i] for i in keep]}, a.out_kd)
    print("wrote", a.out_rows, a.out_kd)


if __name__ == "__main__":
    main()
