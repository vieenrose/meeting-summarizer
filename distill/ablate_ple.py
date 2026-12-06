"""PLE ablation for a Gemma-4 GGUF: rows of per_layer_token_embd become the same row.

--tokens all (default): every row; the per-layer embedding then carries no token identity.
--tokens numbers / control: ids from --ids (numeral tokens seen in the transcripts, and frequency-matched
CJK tokens without numerals as a control).
The context part, per_layer_model_proj, is kept. gguf-py cannot quantize Q6_K, so the constant row is the
existing row closest to the mean row.
"""
import argparse
import shutil

import numpy as np
import gguf
from gguf.quants import dequantize

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--tokens", default="all", choices=["all", "numbers", "control"])
ap.add_argument("--ids", default="runs/ablate/ple_ids.json")
a = ap.parse_args()
shutil.copyfile(a.src, a.dst)
r = gguf.GGUFReader(a.dst, "r+")
t = next(x for x in r.tensors if x.name == "per_layer_token_embd.weight")
raw = t.data
rows = raw.shape[0]
mean = np.zeros(int(t.shape[0]), np.float64)
for i in range(0, rows, 8192):
    mean += dequantize(np.asarray(raw[i:i + 8192]), t.tensor_type).sum(0)
mean /= rows
best, bd = 0, np.inf
for i in range(0, rows, 8192):
    d = ((dequantize(np.asarray(raw[i:i + 8192]), t.tensor_type) - mean) ** 2).sum(1)
    k = int(d.argmin())
    if d[k] < bd:
        best, bd = i + k, d[k]
row = np.array(raw[best])
if a.tokens == "all":
    ids = np.arange(rows)
else:
    import json
    ids = np.array(json.load(open(a.ids))[a.tokens])
raw[ids] = row
print(f"{a.tokens}: {len(ids)} rows set to token {best} (dist {bd:.3f})")
