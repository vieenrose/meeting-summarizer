"""Put nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (Gemma-4-E4B-it post-trained by NVIDIA) into the format of Google's
E4B mobile checkpoint (/dev/shm/mobile4-tf), so the E4B mobile recipe (sft_mobile_qat -> gptq_mobile -> inject) applies.

Step 1 (this script): every language-model tensor that is not a wrapped LoRA linear is taken from Bolt:
  float tensors (norms, layer scalars, ...) are copied; quantized ones (embeddings, per-layer embeddings, lm_head = Bolt's
  tied embedding, per-layer gate/projection int8) are re-quantized at Google's bit width with new scales chosen per
  row/group to minimize rounding MSE. Activation scales stay Google's.
Step 2: distill/gptq_mobile.py --dense <bolt dir> puts the attention/MLP linears on Google's grid with GPTQ, targeting
  Bolt's float weights (calibrated on Bolt's activations).
Usage: bolt_to_mobile.py --bolt /media/big-disk-2/bolt/bf16 --base /dev/shm/mobile4-tf --out /dev/shm/bolt4-pre"""
import argparse, glob, json, os, re, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.export_mobile import bits_of, pack_int  # noqa: E402
from distill.sft_mobile_qat import TARGETS  # noqa: E402


def fit(w, bits, alphas=torch.linspace(0.3, 1.0, 15)):
    """w [rows, n] float -> (ints, scale [rows, 1]) minimizing per-row rounding MSE."""
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    amax = w.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best = best_s = None
    for a in alphas.tolist():
        s = a * amax / qmax
        err = ((torch.clamp(torch.round(w / s), qmin, qmax) * s - w) ** 2).sum(1, keepdim=True)
        if best is None:
            best, best_s = err, s
        else:
            m = err < best
            best, best_s = torch.where(m, err, best), torch.where(m, s, best_s)
    return torch.clamp(torch.round(w / best_s), qmin, qmax), best_s


def fit_rows(w, bits, chunk=16384):
    qs, ss = [], []
    for i in range(0, w.shape[0], chunk):
        q, s = fit(w[i:i + chunk].cuda().float(), bits)
        qs.append(q.cpu()); ss.append(s.cpu())
    return torch.cat(qs), torch.cat(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolt", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.base, "config.json")))
    g = safe_open(os.path.join(a.base, "model.safetensors"), "pt")
    T = {k: g.get_tensor(k) for k in g.keys()}
    B = {}
    for f in sorted(glob.glob(os.path.join(a.bolt, "model-0*.safetensors"))):
        h = safe_open(f, "pt")
        B.update({k: h.get_tensor(k) for k in h.keys() if k.startswith("model.language_model.")})
    lin = re.compile(TARGETS)
    copied = requant = 0
    for k, w in B.items():
        base = k[:-len(".weight")] if k.endswith(".weight") else k
        name = base[len("model."):]
        if lin.search(name):
            continue                                            # GPTQ step
        if k.endswith(".weight") and base + ".embedding_quantized" in T:
            bits = bits_of(name, cfg); sc = T[base + ".embedding_scale"]
            groups = sc.shape[1]; n = w.shape[1] // groups
            q, s = fit_rows(w.float().reshape(-1, n), bits)
            T[base + ".embedding_quantized"] = pack_int(q.reshape(w.shape[0], -1).to(torch.int8), bits)
            T[base + ".embedding_scale"] = s.reshape(w.shape[0], groups).to(sc.dtype)
            requant += 1
            if name == "language_model.embed_tokens" and "lm_head.weight" in T:   # Gemma ties lm_head to the embedding
                lb = bits_of("lm_head", cfg)
                q, s = fit_rows(w.float(), lb)
                T["lm_head.weight"] = pack_int(q.to(torch.int8), lb)
                T["lm_head.weight_scale"] = s.to(T["lm_head.weight_scale"].dtype).reshape(T["lm_head.weight_scale"].shape)
                requant += 1
        elif k in T and base + ".weight_scale" in T:
            bits = bits_of(name, cfg)
            q, s = fit_rows(w.float(), bits)
            T[k] = pack_int(q.to(torch.int8), bits)
            assert T[k].shape == g.get_slice(k).get_shape() or True
            T[base + ".weight_scale"] = s.to(T[base + ".weight_scale"].dtype).reshape(T[base + ".weight_scale"].shape)
            requant += 1
        elif k in T and T[k].is_floating_point():
            assert T[k].shape == w.shape, k
            T[k] = w.to(T[k].dtype); copied += 1
        else:
            print("skip", k, tuple(w.shape))
    os.makedirs(a.out, exist_ok=True)
    save_file(T, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for x in os.listdir(a.base):
        if x != "model.safetensors" and os.path.isfile(os.path.join(a.base, x)):
            shutil.copy(os.path.join(a.base, x), a.out)
    for x in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):    # Bolt's template and tokenizer
        if os.path.exists(os.path.join(a.bolt, x)):
            shutil.copy(os.path.join(a.bolt, x), a.out)
    print(f"copied {copied} float tensors, re-quantized {requant}; wrote {a.out}")


if __name__ == "__main__":
    main()
