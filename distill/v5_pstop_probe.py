"""2026-11-14 round-4 gate (independent review): do sentence-level DPO adapters lower the probability of STOPPING a paragraph / the answer?
Teacher-forced on N base outputs (rejected = Bolt's own pool32 summary in data/v5/pairs_repair32.jsonl):
  stop    = mean log P("\n\n" | text up to a sentence-final 。) at real paragraph ends of the base output (base stopped there)
  cont    = same at mid-paragraph 。 (base continued there) -> stop-vs-continue discrimination
  eos     = log P(<turn|> | whole output)
for base and each LoRA adapter. Confirms the mechanism if stop / eos fall base > psent2 > psent3.
Usage: v5_pstop_probe.py --n 50 --adapters sent2=/home/luigi/models/v5-dpo-sent2/step722 ...
"""
import argparse, json, random, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ap = argparse.ArgumentParser(); ap.add_argument("--base", default="/home/luigi/models/bolt-bf16"); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--adapters", nargs="*", default=[]); ap.add_argument("--max-tok", type=int, default=34000); ap.add_argument("--out", default="reports/v5_pstop_probe.json")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.base); NL = tok.convert_tokens_to_ids(tok.tokenize("\n\n"))[0] if len(tok.tokenize("\n\n")) == 1 else None; EOS = tok.convert_tokens_to_ids("<turn|>")
assert NL is not None
rows = [json.loads(l) for l in open("data/v5/pairs_repair32.jsonl")]
random.Random(0).shuffle(rows)
items = []
for r in rows:
    txt = r["rejected"]
    p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
    e = tok(txt, add_special_tokens=False, return_offsets_mapping=True); ids, off = e["input_ids"], e["offset_mapping"]
    if len(p) + len(ids) + 1 > a.max_tok:
        continue
    stop, cont = [], []
    for j in range(1, len(ids)):
        if not txt[off[j - 1][0]:off[j - 1][1]].endswith("。"):
            continue
        pos = len(p) + j - 1  # logits at this index predict token j
        (stop if ids[j] == NL else cont).append(pos)
    if not stop:
        continue
    items.append(dict(ids=p + ids + [EOS], stop=stop, cont=cont, eos=len(p) + len(ids) - 1))
    if len(items) >= a.n:
        break
print(f"{len(items)} outputs, stop pos {sum(len(x['stop']) for x in items)}, cont pos {sum(len(x['cont']) for x in items)}", flush=True)

model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
names = ["base"]
if a.adapters:
    n0, p0 = a.adapters[0].split("=")
    model = PeftModel.from_pretrained(model, p0, adapter_name=n0); names.append(n0)
    for s in a.adapters[1:]:
        n, p = s.split("="); model.load_adapter(p, adapter_name=n); names.append(n)
model.eval()
lm = model.get_output_embeddings(); cap = 30.0
bm = model.get_base_model() if a.adapters else model
inner = bm.model  # decoder stack incl. final norm; LoRA layers are injected in place


@torch.no_grad()
def lp(x):
    ids = torch.tensor([x["ids"]], device="cuda:0")
    h = inner(input_ids=ids, use_cache=False).last_hidden_state[0]
    def at(pos, t):
        lg = lm(h[pos]).float(); lg = cap * torch.tanh(lg / cap)
        return torch.log_softmax(lg, -1)[:, t]
    s = at(x["stop"], NL); c = at(x["cont"], NL) if x["cont"] else torch.tensor([])
    e = at([x["eos"]], EOS)
    return s.mean().item(), (c.mean().item() if len(c) else float("nan")), e.item(), s.exp().mean().item(), (c.exp().mean().item() if len(c) else float("nan"))


res = {}
for n in names:
    if n == "base":
        ctx = model.disable_adapter() if a.adapters else torch.no_grad()
    else:
        model.set_adapter(n); ctx = torch.no_grad()
    with ctx:
        v = [lp(x) for x in items]
    m = lambda k: sum(t[k] for t in v if t[k] == t[k]) / max(1, sum(1 for t in v if t[k] == t[k]))
    res[n] = dict(stop_logp=m(0), cont_logp=m(1), eos_logp=m(2), p_stop=m(3), p_nl_midpara=m(4), per_item=v)
    print(f"{n:8s} logP(stop@para end) {m(0):.3f}  P {m(3):.3f} | logP(\\n\\n@mid-para) {m(1):.3f} P {m(4):.4f} | logP(EOS@end) {m(2):.3f}", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
