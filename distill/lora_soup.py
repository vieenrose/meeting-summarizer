"""Combine LoRA adapters exactly as a weighted sum of their deltas: ΔW = Σ w_i B_i A_i.

The ranks are concatenated (A stacked, B scaled by w_i), so the result is exact, with rank Σ r_i and the
same alpha/rank scale. Example (task arithmetic: v1 plus half of what DPO changed from its init):
    lora_soup.py --out soup.safetensors v1.safetensors:1 dpo1.safetensors:0.5 v8s.safetensors:-0.5
"""
import argparse

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("parts", nargs="+")
a = ap.parse_args()
parts = [(p.rsplit(":", 1)[0], float(p.rsplit(":", 1)[1])) for p in a.parts]
metas = [safe_open(p, "pt").metadata() for p, _ in parts]
scale = {float(m["alpha"]) / int(m["rank"]) for m in metas}
assert len(scale) == 1, "adapters must share alpha/rank"
loras = [load_file(p) for p, _ in parts]
out = {}
for k in loras[0]:
    if k.endswith("lora_A"):
        out[k] = torch.cat([lo[k] for lo in loras], 0)
    else:
        out[k] = torch.cat([w * lo[k] for lo, (_, w) in zip(loras, parts)], 1)
rank = sum(int(m["rank"]) for m in metas)
save_file(out, a.out, metadata={"rank": str(rank), "alpha": str(scale.pop() * rank)})
print(a.out, "rank", rank)
