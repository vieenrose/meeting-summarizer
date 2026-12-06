"""smooth_grid.py — SmoothQuant on the MLP down_proj inputs of a mobile grid, folded into up_proj (no runtime change).

The down_proj input is act(gate) * up, so dividing up_proj's output row j by s_j and multiplying down_proj's column j by s_j
leaves the float model unchanged while flattening the activation outlier channels that dynamic per-token int8 clips.
s_j = amax_j^alpha / max|W_down[:, j]|^(1 - alpha), amax_j measured on the float model (CPU) over calibration prompts.
Both linears are then re-quantized per row (MSE-optimal RTN, fit_rows) at the bit width the base grid gives them; every other
tensor of the base grid is kept byte for byte.

usage: smooth_grid.py --base /dev/shm/g0m_rco --float ~/models/v5g0m/hf --rows /dev/shm/qat/rows.jsonl --out DIR
                      [--alpha 0.5] [--n 12] [--ctx 2048] [--stats stats.pt]
"""
import argparse, json, os, re, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.bolt_to_mobile import fit_rows  # noqa: E402
from distill.export_mobile import bits_of, pack_int  # noqa: E402

L = "model.language_model."


def stats(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.float)
    m = AutoModelForCausalLM.from_pretrained(a.float, dtype=torch.bfloat16, device_map={"": "cpu"}).eval()
    amax = {}
    def hook(name):
        def f(mod, inp):
            v = inp[0].detach().abs().float().amax(dim=tuple(range(inp[0].dim() - 1)))
            amax[name] = torch.maximum(amax[name], v) if name in amax else v
        return f
    for n, mod in m.named_modules():
        if re.search(r"language_model\.layers\.\d+\.mlp\.down_proj$", n): mod.register_forward_pre_hook(hook(n))
    rows = [json.loads(l) for l in open(a.rows)][:: max(1, 592 // a.n)][: a.n]
    torch.set_num_threads(24)
    for i, r in enumerate(rows):
        ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, return_tensors="pt")
        ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        with torch.no_grad(): m(input_ids=ids[:, : a.ctx])
        print(f"calib {i + 1}/{len(rows)} {min(ids.shape[1], a.ctx)} tokens", flush=True)
    return amax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--float", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--ctx", type=int, default=2048); ap.add_argument("--stats", default="")
    ap.add_argument("--no-smooth", action="store_true", help="control: s = 1 (same RTN re-quantization, no smoothing)")
    a = ap.parse_args()
    if a.stats and os.path.exists(a.stats): amax = torch.load(a.stats)
    else:
        amax = stats(a)
        if a.stats: torch.save(amax, a.stats)
    cfg = json.load(open(os.path.join(a.base, "config.json")))
    g = safe_open(os.path.join(a.base, "model.safetensors"), "pt"); T = {k: g.get_tensor(k) for k in g.keys()}
    fl = safe_open(os.path.join(a.float, "model.safetensors"), "pt")
    for n, am in sorted(amax.items(), key=lambda kv: int(re.search(r"layers\.(\d+)", kv[0]).group(1))):
        up = n.replace("down_proj", "up_proj")
        wd = fl.get_tensor(n + ".weight").float(); wu = fl.get_tensor(up + ".weight").float()
        s = (am.clamp_min(1e-5) ** a.alpha / wd.abs().amax(0).clamp_min(1e-5) ** (1 - a.alpha)).clamp(1e-2, 1e2)
        if a.no_smooth: s = torch.ones_like(s)
        new = {n: wd * s[None, :], up: wu / s[:, None]}
        for mod, w in new.items():
            bits = bits_of(mod[len("model."):], cfg)
            q, sc = fit_rows(w, bits)
            T[mod + ".weight"] = pack_int(q.to(torch.int8), bits) if bits != 8 else q.to(torch.int8)
            T[mod + ".weight_scale"] = sc.to(T[mod + ".weight_scale"].dtype).reshape(T[mod + ".weight_scale"].shape)
        print(f"{n}: s in [{s.min():.3g}, {s.max():.3g}], act amax max {am.max():.1f} -> {(am / s).max():.1f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    save_file(T, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for x in os.listdir(a.base):
        if x != "model.safetensors" and os.path.isfile(os.path.join(a.base, x)): shutil.copy(os.path.join(a.base, x), a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
