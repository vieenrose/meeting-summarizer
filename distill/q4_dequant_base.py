"""2026-11-15 HF bf16 checkpoint whose language-model matrices = the dequantized shipped NVIDIA imatrix Q4_K_M
(the model we deploy; it scores 12/16/16 % contr. vs 16/22/19 % for bolt-bf16). LoRA trained on it matches deployment.
Unmapped tensors (audio/vision towers, layer_scalar; F32 ones are bit-identical) are copied from bolt-bf16.
Usage: q4_dequant_base.py OUT_DIR"""
import json, os, shutil, sys, gguf, numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file
B = "/home/luigi/models/bolt-bf16"; Q = "/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"; O = sys.argv[1]
r = gguf.GGUFReader(Q); G = {t.name: t for t in r.tensors}
tc = json.load(open(f"{B}/config.json")); tc = tc.get("text_config", tc)
tm = gguf.get_tensor_name_map(next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == "gemma4"), tc["num_hidden_layers"])
f = safe_open(f"{B}/model-00001-of-00001.safetensors", "pt"); out = {}; n = 0
for k in f.keys():
    w = f.get_tensor(k)
    g = tm.get_name(k.replace("model.language_model.", "model."), try_suffixes=(".weight", ".bias"))
    if g in G and G[g].tensor_type.name not in ("F32", "F16", "BF16"):
        w = torch.from_numpy(gguf.quants.dequantize(G[g].data, G[g].tensor_type).reshape(tuple(w.shape)).astype(np.float32)).to(w.dtype); n += 1
    out[k] = w.contiguous()
os.makedirs(O, exist_ok=True); save_file(out, f"{O}/model-00001-of-00001.safetensors", metadata={"format": "pt"})
for x in os.listdir(B):
    if not x.endswith(".safetensors") and os.path.isfile(f"{B}/{x}"):
        shutil.copy(f"{B}/{x}", O)
print("replaced", n, "tensors")
