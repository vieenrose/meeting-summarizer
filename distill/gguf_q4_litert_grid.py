"""Rewrite a Q4_0 GGUF so every Q4_0 tensor uses the grid the int4 QAT trained on (distill/sft_agent.py fq4:
per block of 32, symmetric, scale = bf16(max|w| / 7), q in [-8, 7]) instead of llama-quantize's
(scale = max / -8). Q4_0 stores any fp16 scale and 4-bit codes, so the QAT grid fits the format exactly.

  --src  f16 GGUF of the QAT model (values)   --ref  its Q4_0 GGUF (tensor types, metadata)   --out
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.expanduser("~/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


def bf16_round(x):
    b = x.astype(np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def q4_0_litert(w):
    blk = w.reshape(-1, 32).astype(np.float32)
    s = bf16_round(np.maximum(np.abs(blk).max(-1, keepdims=True), 1e-9) / 7)
    q = np.clip(np.round(blk / s), -8, 7).astype(np.int8) + 8
    qs = q.astype(np.uint8).reshape(-1, 2, 16)
    qs = qs[:, 0, :] | (qs[:, 1, :] << 4)
    return np.concatenate([s.astype(np.float16).view(np.uint8), qs], -1)


def q4_0_litert_imatrix(w, im):
    """Like q4_0_litert, but each block's scale is searched to minimise llama.cpp's importance-weighted error
    (weights im[col] * sqrt(sigma2_row + x^2), as quantize_row_q4_0_impl). XNNPACK rejects negative scales, so unlike
    llama-quantize's Q4_0 (scale = max / -8 when the largest value is positive) the scale stays positive."""
    rows, cols = w.shape
    x = w.astype(np.float32)
    qw = (im[None, :] * np.sqrt((x * x).mean(-1, keepdims=True) + x * x)).reshape(rows, -1, 32)
    x = x.reshape(rows, -1, 32)
    amax = np.maximum(np.abs(x).max(-1, keepdims=True), 1e-9)
    best_err = np.full(amax.shape, np.inf, np.float32)
    best_s = amax / 7
    for k in np.arange(5.0, 9.01, 0.1):
        s = amax / k
        for _ in range(2):                               # codes for s, then the weighted least-squares s for those codes
            q = np.clip(np.round(x / s), -8, 7)
            s_new = (qw * x * q).sum(-1, keepdims=True) / np.maximum((qw * q * q).sum(-1, keepdims=True), 1e-20)
            s = np.where(s_new > 0, s_new, s)
        s = bf16_round(s)                                # what XNNPACK computes with
        q = np.clip(np.round(x / s), -8, 7)
        err = (qw * (x - s * q) ** 2).sum(-1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s, best_s)
    q = (np.clip(np.round(x / best_s), -8, 7).astype(np.int8) + 8).astype(np.uint8).reshape(-1, 2, 16)
    qs = q[:, 0, :] | (q[:, 1, :] << 4)
    return np.concatenate([best_s.reshape(-1, 1).astype(np.float16).view(np.uint8), qs], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imatrix", help="importance matrix (llama-imatrix GGUF): per-block scale search, see q4_0_litert_imatrix")
    a = ap.parse_args()
    im = {}
    if a.imatrix:
        tens = {t.name: np.asarray(t.data, np.float32) for t in GGUFReader(a.imatrix).tensors}
        im = {k[:-len(".in_sum2")]: v.reshape(-1) / tens[k[:-len(".in_sum2")] + ".counts"].reshape(-1)[0]
              for k, v in tens.items() if k.endswith(".in_sum2")}
    src = {t.name: t for t in GGUFReader(a.src).tensors}
    ref = GGUFReader(a.ref)
    arch = ref.fields["general.architecture"]
    w = GGUFWriter(a.out, str(bytes(arch.parts[arch.data[0]]), "utf-8"))
    for f in ref.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture":
            continue
        vt = f.types[0]
        if vt == GGUFValueType.ARRAY:
            et = f.types[-1]
            val = [str(bytes(f.parts[i]), "utf-8") for i in f.data] if et == GGUFValueType.STRING else [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, val, vt, sub_type=et)
        elif vt == GGUFValueType.STRING:
            w.add_key_value(f.name, str(bytes(f.parts[f.data[0]]), "utf-8"), vt)
        else:
            w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)
    n = err_old = err_new = 0
    for t in ref.tensors:
        shape = [int(x) for x in reversed(t.shape)]          # numpy order
        # llama-quantize's Q4_0 mix makes a few ffn_down Q4_1 (asymmetric): LiteRT has no such type, so they go on the grid too
        if t.tensor_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q4_1):
            v = dequantize(src[t.name].data, src[t.name].tensor_type).reshape(shape).astype(np.float32)
            data = (q4_0_litert_imatrix(v.reshape(-1, shape[-1]), im[t.name]) if a.imatrix else
                    q4_0_litert(v)).reshape(shape[:-1] + [shape[-1] // 32 * 18])
            back = dequantize(data, GGMLQuantizationType.Q4_0).reshape(shape)
            err_new += float(((back - v) ** 2).sum()); n += 1
            err_old += float(((dequantize(t.data, t.tensor_type).reshape(shape) - v) ** 2).sum())
            w.add_tensor(t.name, data, raw_shape=data.shape, raw_dtype=GGMLQuantizationType.Q4_0)
        else:   # copied from --ref: it must be quantized from the same weights as --src, not from another model
            if t.tensor_type == GGMLQuantizationType.Q8_0:
                v = dequantize(src[t.name].data, src[t.name].tensor_type).reshape(shape).astype(np.float32)
                rel = np.linalg.norm(dequantize(t.data, t.tensor_type).reshape(shape) - v) / np.linalg.norm(v)
                assert rel < 0.02, f"{t.name}: --ref differs from --src (rel err {rel:.3f})"
            w.add_tensor(t.name, np.asarray(t.data), raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"{n} Q4_0 tensors on the QAT grid; squared error vs f16: llama-quantize {err_old:.4g}, QAT grid {err_new:.4g}")


if __name__ == "__main__":
    main()
