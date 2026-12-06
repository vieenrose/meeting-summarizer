"""requant_embed_int4.py — "mix int4" mobile grid: lm_head, embed_tokens and embed_tokens_per_layer go from int2 to int4.

Starts from a mobile-grid checkpoint (e.g. /dev/shm/g0m_mobile4r: MLP/attention int4, embeddings int2) and requantises
the three tables from the float teacher, round-to-nearest int4 with a per-row (per row x layer-block for the PLE)
scale chosen on an alpha grid to minimise squared error. Everything else is copied unchanged; the config is updated.

usage: requant_embed_int4.py --base DIR --float DIR --out DIR [--device cuda:1]
"""
import argparse, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ALPHAS = torch.linspace(0.5, 1.0, 26)


def quant_rows(w, blocks, dev):
    """w [R, C] float -> (packed uint8 [R, C/2], scale [R, blocks] f32), int4 symmetric [-8, 7]."""
    R, C = w.shape
    wb = w.to(dev, torch.float32).view(R, blocks, C // blocks)
    amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full((R, blocks, 1), float("inf"), device=dev)
    best_s = amax / 7
    for a in ALPHAS:
        s = a * amax / 7
        q = torch.clamp(torch.round(wb / s), -8, 7)
        err = ((q * s - wb) ** 2).sum(-1, keepdim=True)
        m = err < best_err
        best_err = torch.where(m, err, best_err); best_s = torch.where(m, s, best_s)
    q = torch.clamp(torch.round(wb / best_s), -8, 7).view(R, C).to(torch.int16) + 8
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)
    rel = (best_err.sum() / (wb ** 2).sum()).item()
    return packed.cpu(), best_s.view(R, blocks).cpu(), rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--float", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1"); ap.add_argument("--chunk", type=int, default=16384)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.base):
        if f not in ("model.safetensors", "config.json"):
            shutil.copy2(os.path.join(a.base, f), a.out)
    g = safe_open(os.path.join(a.base, "model.safetensors"), "pt")
    fl = safe_open(os.path.join(a.float, "model.safetensors"), "pt")
    fk = set(fl.keys())
    L = "model.language_model."
    plan = {  # out prefix -> (float key, blocks, quantized-key name, scale-key name)
        "lm_head": (f"{L}embed_tokens.weight" if "lm_head.weight" not in fk else "lm_head.weight", 1, "weight", "weight_scale"),
        f"{L}embed_tokens": (f"{L}embed_tokens.weight", 1, "embedding_quantized", "embedding_scale"),
        f"{L}embed_tokens_per_layer": (f"{L}embed_tokens_per_layer.weight", None, "embedding_quantized", "embedding_scale"),
    }
    out = {k: g.get_tensor(k) for k in g.keys()}
    for pre, (fkey, blocks, qn, sn) in plan.items():
        if blocks is None:
            blocks = out[f"{pre}.{sn}"].shape[1]
        W = fl.get_tensor(fkey)
        P, S, errs = [], [], []
        for i in range(0, W.shape[0], a.chunk):
            p, s, e = quant_rows(W[i:i + a.chunk], blocks, a.device); P.append(p); S.append(s); errs.append(e)
        out[f"{pre}.{qn}"] = torch.cat(P); out[f"{pre}.{sn}"] = torch.cat(S).contiguous()
        print(f"{pre}: float {fkey} {tuple(W.shape)} -> int4 {tuple(out[pre + '.' + qn].shape)}, scale {tuple(out[pre + '.' + sn].shape)}, rel sq err {sum(errs) / len(errs):.4f}", flush=True)
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    c = json.load(open(os.path.join(a.base, "config.json")))
    mq = c["quantization_config"]["module_quant_configs"]
    for k in ("^lm_head$", "language_model\\.embed_tokens$", "language_model\\.embed_tokens_per_layer$"):
        mq[k] = {"num_bits": 4}
    json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print("done", a.out)


if __name__ == "__main__":
    main()
