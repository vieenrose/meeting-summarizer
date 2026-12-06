"""rco_grid.py — build the mixed-precision mobile grid from an RCO bit assignment (control C of the QAT r2 plan).

Starts from a mobile-grid checkpoint (e.g. /dev/shm/g0m_mobile4r). Every linear whose RCO bit width equals the base's keeps
the base integers (GPTQ'd); every linear whose width changes is re-quantized from the float model, per-row MSE-optimal RTN.
Tables (embed_tokens, embed_tokens_per_layer) -> int8 per row (per row x layer block for the PLE), lm_head untied at RCO bits.
per_layer_model_projection stays BF16 (the HF loader does not wrap it; 27.5M params, noted as an approximation).
Activation scales stay the base's. Config: one anchored pattern per module, placed before the base patterns.

usage: rco_grid.py --base DIR --float DIR --assignment assignment.json --out DIR [--table-bits 8]
"""
import argparse, json, os, re, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.bolt_to_mobile import fit_rows  # noqa: E402
from distill.export_mobile import bits_of, pack_int  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--float", required=True)
    ap.add_argument("--assignment", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--table-bits", type=int, default=8)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.base, "config.json")))
    asg = json.load(open(a.assignment)); asg = asg.get("assignment", asg)
    g = safe_open(os.path.join(a.base, "model.safetensors"), "pt")
    fl = safe_open(os.path.join(a.float, "model.safetensors"), "pt"); fk = set(fl.keys())
    T = {k: g.get_tensor(k) for k in g.keys()}
    L = "model.language_model."
    kept = req = 0
    for mod, bits in asg.items():
        name = mod[len("model."):] if mod.startswith("model.") else mod
        if mod + ".weight_scale" not in T:
            print("not quantized in base, left as is:", mod, bits); continue
        old = bits_of(name, cfg)
        if old == bits:
            kept += 1; continue
        fkey = mod + ".weight" if mod + ".weight" in fk else f"{L}embed_tokens.weight"   # lm_head tied in the float model
        q, s = fit_rows(fl.get_tensor(fkey).float(), bits)
        T[mod + ".weight"] = pack_int(q.to(torch.int8), bits) if bits != 8 else q.to(torch.int8)
        T[mod + ".weight_scale"] = s.to(T[mod + ".weight_scale"].dtype).reshape(T[mod + ".weight_scale"].shape)
        req += 1; print(f"{mod}: {old} -> {bits} bits from {fkey}", flush=True)
    for t in ("embed_tokens", "embed_tokens_per_layer"):
        w = fl.get_tensor(f"{L}{t}.weight").float(); sc = T[f"{L}{t}.embedding_scale"]
        groups = sc.shape[1]; n = w.shape[1] // groups
        q, s = fit_rows(w.reshape(-1, n), a.table_bits)
        q = q.reshape(w.shape[0], -1).to(torch.int8)
        T[f"{L}{t}.embedding_quantized"] = pack_int(q, a.table_bits) if a.table_bits != 8 else q
        T[f"{L}{t}.embedding_scale"] = s.reshape(w.shape[0], groups).to(sc.dtype)
        print(f"{t}: -> int{a.table_bits}, {groups} scale groups/row", flush=True)
    mq = cfg["quantization_config"]["module_quant_configs"]
    new = {"(^|\\.)" + re.escape(m[len("model."):] if m.startswith("model.") else m) + "$": {"num_bits": b} for m, b in asg.items()}
    for t in ("embed_tokens", "embed_tokens_per_layer"):
        new[f"(^|\\.)language_model\\.{t}$"] = {"num_bits": a.table_bits}
    cfg["quantization_config"]["module_quant_configs"] = {**new, **mq}
    os.makedirs(a.out, exist_ok=True)
    save_file(T, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for x in os.listdir(a.base):
        if x not in ("model.safetensors", "config.json") and os.path.isfile(os.path.join(a.base, x)):
            shutil.copy(os.path.join(a.base, x), a.out)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(f"kept {kept}, re-quantized {req}; wrote {a.out}")


if __name__ == "__main__":
    main()
