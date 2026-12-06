"""DPO gate after quantization: implicit-reward margin of a merged model against a reference model on
the held-out pairs (same split as sft_mobile_qat.py --dpo). Positive margin and accuracy > 0.5 mean the
preference survived; one model per GPU."""
import argparse, json, os, random, sys
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.sft_agent import encode, loss_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/train/agent_dpo_pairs_onp.jsonl")
ap.add_argument("--model", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--val-sessions", type=int, default=4)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.pairs, encoding="utf-8")]
sessions = sorted({r["session"] for r in rows})
val_s = set(random.Random(0).sample(sessions, min(a.val_sessions, max(1, len(sessions) // 4))))
rows = [r for r in rows if r["session"] in val_s]
tok = AutoTokenizer.from_pretrained(a.model)


def enc(r, reply):
    return encode(tok, {"messages": r["prompt"] + [{"role": "assistant", "content": reply}], "loss_turns": [len(r["prompt"])]})


def score(path, dev):
    torch.cuda.set_device(dev)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda(dev).eval()
    out = []
    with torch.no_grad():
        for r in rows:
            out.append(-loss_of(m, *enc(r, r["chosen"]))[0].item() + loss_of(m, *enc(r, r["rejected"]))[0].item())
    return out


with ThreadPoolExecutor(2) as ex:
    pm, pr = ex.submit(score, a.model, 0), ex.submit(score, a.ref, 1)
    d = [x - y for x, y in zip(pm.result(), pr.result())]
print(f"pairs {len(d)} margin {sum(d) / len(d):.3f} acc {sum(x > 0 for x in d) / len(d):.3f}")
