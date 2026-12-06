"""Inject a mixed-precision HF gemma_quant checkpoint into Google's Gemma-4 E4B mobile graph (LiteRT sections).

Successor of the scratch injector inject_bolt_full.py, which wrote every tensor in place at equal byte size and so
required the checkpoint to use Google's bit widths. This tool rebuilds the flatbuffers instead, so a tensor may change
type and size:
  - every FULLY_CONNECTED weight (q/k/v/o, gate/up/down, per_layer_input_gate, per_layer_projection, lm_head) takes the
    width the checkpoint config gives it (INT2/INT4/INT8, per-row scales),
  - the embedding table (Section2) and the 42 per-layer tables (Section3) take the checkpoint's width,
  - per_layer_model_projection (float in the checkpoint, int8 in the graph) is re-quantized, its activation scales
    calibrated on the embeddings of --calib-ids,
  - RMS-norm scales, layer scalars and the static int8 activation scales are written as in inject_bolt_full.py.
Output files use the extended flatbuffer format (all large constants after the flatbuffer, 64-byte aligned, absolute
offsets), so sections may pass 2 GB. The result goes through the usual recipe: litert-lm pack, or
tools/litert_fused/rewrite_mobile_attention.py + set_magic_ctx.py + mfa_engine.

Checkpoint storage (transformers gemma_quant): int8 = I8 [out, in]; int4 = U8 [out, in/2], low nibble first, offset +8;
int2 = U8 [out, in/4], low bits first, offset +2. TFLite stores the same nibble order in two's complement, so the
conversion is a byte XOR (0x88 / 0xAA).
With --base (the Google-grid checkpoint the graph was exported from), every tensor whose width is unchanged is first
checked against the graph, so a wrong mapping stops the run.

Usage: inject_mixed.py --unpacked google4 --mobile CKPT --calib-ids ids.txt --out-dir D [--base mobile4-tf]
       [--no-prefill-1024] [--copy-rest]
"""
import argparse, json, mmap, os, re, shutil, sys
import numpy as np
from safetensors import safe_open
from ai_edge_litert import schema_py_generated as fb
import flatbuffers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distill.tflite_ints import TT, unpack  # noqa: E402

TTI = {v: k for k, v in TT.items()}
BO = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}
LM = "model.language_model."
ROLE = {"q_einsum": "self_attn.q_proj", "k_einsum": "self_attn.k_proj", "v_einsum": "self_attn.v_proj",
        "attn_vec_einsum": "self_attn.o_proj", "gating_einsum1": "mlp.gate_proj", "gating_einsum2": "mlp.up_proj",
        "mlp/linear": "mlp.down_proj", "per_layer_embedding_gate": "per_layer_input_gate",
        "per_layer_embedding_projection/": "per_layer_projection"}
NORM = {"pre_attention_norm": "input_layernorm", "query_norm": "self_attn.q_norm", "key_norm": "self_attn.k_norm",
        "post_attention_norm": "post_attention_layernorm", "pre_ffw_norm": "pre_feedforward_layernorm",
        "post_ffw_norm": "post_feedforward_layernorm", "post_per_layer_input_norm": "post_per_layer_input_norm"}
ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]
XOR = {2: 0xAA, 4: 0x88}
TNAME = {2: "INT2", 4: "INT4", 8: "INT8"}
S2, S3, S10 = ("Section2_TFLiteModel_tf_lite_embedder.tflite", "Section3_TFLiteModel_tf_lite_per_layer_embedder.tflite",
               "Section10_TFLiteModel_tf_lite_prefill_decode.tflite")
ALIGN = 64
nm = lambda x: x.decode() if isinstance(x, bytes) else (x or "")


# ---------------------------------------------------------------- checkpoint side
class Ckpt:
    def __init__(self, path):
        self.f = safe_open(os.path.join(path, "model.safetensors"), "pt")
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        q = self.cfg.get("quantization_config", {})
        self.rules = list(q.get("module_quant_configs", {}).items())
        self.default = q.get("num_bits")

    def t(self, k):
        return self.f.get_tensor(k)

    def f32(self, k):
        return self.f.get_tensor(k).float().numpy()

    def cfg_bits(self, key):
        hf = key.replace("model.language_model.", "language_model.")
        for pat, c in self.rules:
            if re.search(pat, hf):
                return c["num_bits"]
        return self.default

    def qbits(self, k, width):
        """bit width of a stored weight from its dtype and packed width (logical width given by the graph)"""
        s = self.f.get_slice(k)
        dt, sh = s.get_dtype(), s.get_shape()
        if dt == "I8":
            assert sh[-1] == width, (k, sh, width)
            return 8
        assert dt == "U8", (k, dt)
        b = 8 * sh[-1] // width
        assert b in (2, 4) and sh[-1] * 8 == width * b, (k, sh, width)
        return b

    def tfl_bytes(self, k, bits, cols=None):
        """weight bytes in TFLite coding (row-major, rows packed back to back); cols = slice of the stored columns"""
        w = self.t(k).numpy()
        if cols is not None:
            w = w[:, cols]
        w = np.ascontiguousarray(w).view(np.uint8)
        return w if bits == 8 else w ^ np.uint8(XOR[bits])

    def ints(self, k, bits, rows=None, cols=None):
        w = self.t(k).numpy()
        if rows is not None:
            w = w[rows]
        if cols is not None:
            w = w[:, cols]
        w = np.ascontiguousarray(w)
        if bits == 8:
            return w.view(np.int8)
        n = w.shape[0]
        return unpack(w.reshape(-1) ^ np.uint8(XOR[bits]), TNAME[bits]).reshape(n, -1)


# ---------------------------------------------------------------- graph side
class Graph:
    """read through the flatbuffer accessors (on a read-only mmap); record edits; save() rebuilds the file"""

    def __init__(self, path):
        self.path = path
        fh = open(path, "rb")
        self.data = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        fh.close()
        self.m = fb.Model.GetRootAsModel(self.data, 0)
        self.new_buf = {}       # buffer index -> bytes / uint8 array
        self.new_type = {}      # (subgraph, tensor) -> TensorType
        self.new_scale = {}     # (subgraph, tensor) -> float32 array

    def span(self, t):
        bb = self.m.Buffers(t.Buffer())
        if bb.Offset() > 1:
            return bb.Offset(), bb.Size()
        o = bb._tab.Offset(4)
        if not o:
            return 0, 0
        return bb._tab.Vector(o), bb._tab.VectorLen(o)

    def raw(self, t):
        a, n = self.span(t)
        return np.frombuffer(self.data, dtype=np.uint8, count=n, offset=a)

    def has_data(self, t):
        return self.span(t)[1] > 0

    def scales(self, t, key=None):
        if key is not None and key in self.new_scale:
            return self.new_scale[key]
        qp = t.Quantization()
        return qp.ScaleAsNumpy().astype(np.float32) if qp and qp.ScaleLength() else np.zeros(0, np.float32)

    def code(self, op):
        c = self.m.OperatorCodes(op.OpcodeIndex())
        b = max(c.BuiltinCode(), c.DeprecatedBuiltinCode())
        return "CUSTOM:" + nm(c.CustomCode()) if b == fb.BuiltinOperator.CUSTOM else BO[b]

    def users(self, buf):
        """(subgraph, tensor index) of every tensor on a buffer"""
        out = []
        for si in range(self.m.SubgraphsLength()):
            sg = self.m.Subgraphs(si)
            for ti in range(sg.TensorsLength()):
                if sg.Tensors(ti).Buffer() == buf:
                    out.append((si, ti))
        return out

    def set_weight(self, buf, payload, typ, scale, users):
        payload = np.ascontiguousarray(payload).reshape(-1).view(np.uint8)
        self.new_buf[buf] = payload
        for k in users:
            if typ is not None:
                self.new_type[k] = TTI[typ]
            if scale is not None:
                self.new_scale[k] = np.asarray(scale, np.float32).ravel()

    def save(self, out, rename=None):
        model = fb.ModelT.InitFromObj(self.m)
        for (si, ti), typ in self.new_type.items():
            model.subgraphs[si].tensors[ti].type = typ
        for (si, ti), sc in self.new_scale.items():
            t = model.subgraphs[si].tensors[ti]
            q = t.quantization
            assert q is not None and q.scale is not None, ("tensor without quantization", si, ti)
            old = len(q.scale)
            q.scale = sc.astype(np.float32)
            if q.zeroPoint is not None and len(q.zeroPoint) != len(sc):
                assert old == len(q.zeroPoint) and not np.any(q.zeroPoint), ("non-zero zero points", si, ti)
                q.zeroPoint = np.zeros(len(sc), np.int64)
        # every buffer: inline (unchanged, small) or external (originally external, changed, or large)
        ext = []                                     # (BufferT, payload source)
        for i, b in enumerate(model.buffers):
            if i in self.new_buf:
                p = self.new_buf[i]
            elif b.offset and b.offset > 1:
                p = (b.offset, b.size)
            elif b.data is not None and len(b.data) >= 4096:
                p = np.asarray(b.data)
            else:
                continue
            n = len(p) if not isinstance(p, tuple) else p[1]
            if i in self.new_buf and n < 4096 and not (b.offset and b.offset > 1):
                b.data = np.asarray(p, np.uint8)     # small edited constant: stays inline
                continue
            b.data = None
            b.offset, b.size = 2, n                  # placeholders > 1 keep the u64 fields in the table
            ext.append((b, p))

        def build():
            bl = flatbuffers.Builder(64 * 1024 * 1024)
            bl.Finish(model.Pack(bl), file_identifier=b"TFL3")
            return bytes(bl.Output())

        fb1 = build()
        start = (len(fb1) + ALIGN - 1) // ALIGN * ALIGN
        pos = start
        for b, p in ext:
            n = p[1] if isinstance(p, tuple) else len(p)
            b.offset, b.size = pos, n
            pos = (pos + n + ALIGN - 1) // ALIGN * ALIGN
        fb2 = build()
        assert len(fb2) == len(fb1), "flatbuffer size changed between passes"
        if rename:
            fb2 = bytearray(fb2)
            for a, z in rename:
                assert len(a) == len(z)
                for mm in list(re.finditer(re.escape(a), fb2)):
                    fb2[mm.start():mm.end()] = z
            fb2 = bytes(fb2)
        with open(out, "wb") as fo:
            fo.write(fb2)
            fo.write(b"\0" * (start - len(fb2)))
            cur = start
            for b, p in ext:
                assert cur == b.offset
                if isinstance(p, tuple):
                    o, n = p
                    for c in range(0, n, 1 << 28):
                        fo.write(self.data[o + c:o + min(n, c + (1 << 28))])
                else:
                    fo.write(memoryview(np.ascontiguousarray(p).view(np.uint8)))
                    n = len(p)
                pad = (cur + n + ALIGN - 1) // ALIGN * ALIGN - cur - n
                fo.write(b"\0" * pad)
                cur += n + pad
        print(f"wrote {out}: flatbuffer {len(fb2)} B + {len(ext)} external buffers, {cur / 2**30:.3f} GiB")


# ---------------------------------------------------------------- helpers
def fc_key(name):
    if "per_layer_model_projection" in name:
        return LM + "per_layer_model_projection"
    if "embedder.decode" in name:
        return "lm_head"
    m = re.search(r"layer_(\d+)/", name)
    if not m:
        return None
    for k, v in ROLE.items():
        if k in name:
            return f"{LM}layers.{m.group(1)}.{v}"
    return None


def best_scale(x):
    mx = float(np.abs(x).max())
    best = None
    for a in ALPHAS:
        s = a * mx / 127
        e = float(((np.clip(np.round(x / s), -128, 127) * s - x) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, s, a)
    return best[1], best[2], mx


def fit_rows(w, bits=8):
    """per-row scale minimizing rounding MSE, ints in [-127, 127]"""
    q = 2 ** (bits - 1) - 1
    amax = np.abs(w).max(1, keepdims=True).clip(1e-12)
    best = bs = None
    for a in np.linspace(0.3, 1.0, 15):
        s = a * amax / q
        err = ((np.clip(np.round(w / s), -q, q) * s - w) ** 2).sum(1, keepdims=True)
        if best is None:
            best, bs = err, s
        else:
            m = err < best
            best, bs = np.where(m, err, best), np.where(m, s, bs)
    return np.clip(np.round(w / bs), -q, q).astype(np.int8), bs.ravel().astype(np.float32)


def check_base(g, t, A, key, bits, typ, what, cols=None):
    """graph bytes and scales == the Google-grid checkpoint (same width only)"""
    if A is None or {"INT2": 2, "INT4": 4, "INT8": 8}[typ] != bits:
        return False
    ok = np.array_equal(g.raw(t), A.tfl_bytes(key, bits, cols).reshape(-1))
    assert ok, (what, "graph ints != base checkpoint")
    return True


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unpacked", required=True, help="dir with Google's unpacked .litertlm sections")
    ap.add_argument("--mobile", required=True, help="HF gemma_quant checkpoint to inject")
    ap.add_argument("--base", help="Google-grid checkpoint of the graph: mapping checks")
    ap.add_argument("--calib-ids", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-prefill-1024", action="store_true")
    ap.add_argument("--copy-rest", action="store_true", help="copy the other sections (default: symlink)")
    a = ap.parse_args()
    B = Ckpt(a.mobile)
    A = Ckpt(a.base) if a.base else None
    os.makedirs(a.out_dir, exist_ok=True)
    nchk = 0

    # ---------------- Section2: embedding table
    g = Graph(os.path.join(a.unpacked, S2))
    sg = g.m.Subgraphs(0)
    ops = [sg.Operators(i) for i in range(sg.OperatorsLength()) if g.code(sg.Operators(i)) == "EMBEDDING_LOOKUP"]
    assert len(ops) == 1
    ti = ops[0].Inputs(1)
    t = sg.Tensors(ti)
    k = LM + "embed_tokens"
    rows, width = t.ShapeAsNumpy().tolist()
    bits = B.qbits(k + ".embedding_quantized", width)
    if A is not None:
        assert np.array_equal(g.scales(t), A.f32(k + ".embedding_scale").ravel()), "S2 base scales mismatch"
        nchk += check_base(g, t, A, k + ".embedding_quantized", A.qbits(k + ".embedding_quantized", width), TT[t.Type()], "S2")
    es = B.f32(k + ".embedding_scale").ravel()
    assert es.size == rows
    g.set_weight(t.Buffer(), B.tfl_bytes(k + ".embedding_quantized", bits), TNAME[bits], es, g.users(t.Buffer()))
    mul = [sg.Tensors(i) for i in range(sg.TensorsLength()) if nm(sg.Tensors(i).Name()).endswith("lookup_embedding_table/mul")]
    emul = float(np.frombuffer(bytes(g.raw(mul[0])), "<f4")[0])
    print(f"S2: embedding table {TT[t.Type()]} -> {TNAME[bits]} {rows}x{width} (normalizer {emul:.4f})")
    g.save(os.path.join(a.out_dir, S2))
    del g

    # ---------------- Section3: 42 per-layer tables
    g = Graph(os.path.join(a.unpacked, S3))
    sg = g.m.Subgraphs(0)
    k = LM + "embed_tokens_per_layer"
    sb = B.f32(k + ".embedding_scale")
    sa = A.f32(k + ".embedding_scale") if A is not None else None
    n = 0
    for oi in range(sg.OperatorsLength()):
        op = sg.Operators(oi)
        if g.code(op) != "EMBEDDING_LOOKUP":
            continue
        t = sg.Tensors(op.Inputs(1))
        rows, width = t.ShapeAsNumpy().tolist()
        nl = sb.shape[1]
        bits = B.qbits(k + ".embedding_quantized", width * nl)
        pb = width * bits // 8
        if A is not None:
            assert np.array_equal(g.scales(t), sa[:, n]), ("S3 base scales mismatch", n)
            ab = A.qbits(k + ".embedding_quantized", width * nl)
            nchk += check_base(g, t, A, k + ".embedding_quantized", ab, TT[t.Type()], f"S3 {n}",
                               slice(width * ab // 8 * n, width * ab // 8 * (n + 1)))
        g.set_weight(t.Buffer(), B.tfl_bytes(k + ".embedding_quantized", bits, slice(pb * n, pb * (n + 1))), TNAME[bits],
                     sb[:, n], g.users(t.Buffer()))
        if n == 0:
            print(f"S3: per-layer tables {TT[t.Type()]} -> {TNAME[bits]} {rows}x{width}")
        n += 1
    assert n == sb.shape[1] == 42, n
    g.save(os.path.join(a.out_dir, S3))
    del g

    # ---------------- Section10
    g = Graph(os.path.join(a.unpacked, S10))
    PL = LM + "per_layer_model_projection"
    # calibration of the per_layer_model_projection activations (float in HF, int8 in the graph)
    ids = np.unique(np.array(open(a.calib_ids).read().split(), dtype=np.int64))
    k = LM + "embed_tokens"
    ebits = B.qbits(k + ".embedding_quantized", B.f.get_slice(PL + ".weight").get_shape()[1])
    emb = B.ints(k + ".embedding_quantized", ebits, rows=ids).astype(np.float32) * es[ids][:, None] * emul
    wpl = B.f32(PL + ".weight")
    wq, ws = fit_rows(wpl)
    s_in, a_in, mx_in = best_scale(emb)
    xq = np.clip(np.round(emb / s_in), -128, 127) * s_in
    y = xq @ (wq.astype(np.float32) * ws[:, None]).T
    s_out, a_out, mx_out = best_scale(y)
    yf = emb @ wpl.T
    yq = np.clip(np.round(y / s_out), -128, 127) * s_out
    print(f"PLMP calib on {len(ids)} token ids: in scale {s_in:.5g} (alpha {a_in}, absmax {mx_in:.4g}), out scale {s_out:.5g} "
          f"(alpha {a_out}, absmax {mx_out:.4g}); rel err of quantized output vs float {np.linalg.norm(yq - yf) / np.linalg.norm(yf):.4f}")
    del emb, xq, y, yf, yq

    def act(key, which):
        return float(B.t(f"{key}.{which}_activation_scale"))

    allkeys = set()
    weights = {}       # buffer -> (key, [(si, ti)])
    floats = {}        # buffer -> (key, tensor)
    nact = nact_same = 0
    main_sgs = sorted({g.m.SignatureDefs(i).SubgraphIndex() for i in range(g.m.SignatureDefsLength())})
    for si in main_sgs:
        sg = g.m.Subgraphs(si)
        cons, prod = {}, {}
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            for j in range(op.InputsLength()):
                cons.setdefault(op.Inputs(j), []).append(oi)
            for j in range(op.OutputsLength()):
                prod[op.Outputs(j)] = oi
        touched = set()

        def set_act(ti, old, new, what):
            nonlocal nact, nact_same
            t = sg.Tensors(ti)
            assert TT[t.Type()] == "INT8", (what, nm(t.Name()), TT[t.Type()])
            cur = g.scales(t, (si, ti))
            assert cur.size == 1
            if ti in touched:
                assert np.isclose(cur[0], new, rtol=1e-6), ("conflicting activation scale", what, nm(t.Name()), cur[0], new)
                return
            if old is not None:
                assert np.isclose(cur[0], old, rtol=1e-5), ("graph activation scale != base", what, nm(t.Name()), cur[0], old)
            g.new_scale[(si, ti)] = np.array([new], np.float32)
            touched.add(ti)
            nact += 1
            nact_same += int(np.isclose(cur[0], new, rtol=1e-6))

        nfc = nnorm = nscal = 0
        shared_in = {}
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            c = g.code(op)
            if c == "FULLY_CONNECTED":
                wi = op.Inputs(1)
                wt = sg.Tensors(wi)
                key = fc_key(nm(wt.Name()))
                assert key, ("unmapped FULLY_CONNECTED", si, oi, nm(wt.Name()))
                weights.setdefault(wt.Buffer(), (key, []))
                assert weights[wt.Buffer()][0] == key, ("buffer shared by two modules", key, weights[wt.Buffer()][0])
                weights[wt.Buffer()][1].append((si, wi))
                nfc += 1
                if key == "lm_head":
                    assert TT[sg.Tensors(op.Inputs(0)).Type()] == "FLOAT32" and TT[sg.Tensors(op.Outputs(0)).Type()] == "FLOAT32"
                    assert act("lm_head", "input") == 0.0, "lm_head activation scales are not supported (float in the graph)"
                    continue
                if key == PL:
                    oin, nin, oout, nout = None, s_in, None, s_out
                else:
                    oin = act(key, "input") if A is None else float(A.t(key + ".input_activation_scale"))
                    oout = act(key, "output") if A is None else float(A.t(key + ".output_activation_scale"))
                    if A is None:
                        oin = oout = None
                    nin, nout = act(key, "input"), act(key, "output")
                    assert nin > 0 and nout > 0, key
                ti = op.Inputs(0)
                assert g.code(sg.Operators(prod[ti])) == "QUANTIZE", ("input not produced by QUANTIZE", key)
                # q/k/v (and gate/up) read ONE quantized tensor; the checkpoint has a clip per module -> median
                t_in = sg.Tensors(ti)
                assert TT[t_in.Type()] == "INT8"
                if ti not in shared_in:
                    if oin is not None:
                        assert np.isclose(g.scales(t_in)[0], oin, rtol=1e-5), ("graph activation scale != base", key, g.scales(t_in)[0], oin)
                    shared_in[ti] = []
                shared_in[ti].append(nin)
                todo = [op.Outputs(0)]
                while todo:
                    ti = todo.pop()
                    set_act(ti, oout, nout, key + ".out")
                    for co in cons.get(ti, []):
                        cc = g.code(sg.Operators(co))
                        if cc == "RESHAPE":
                            todo.append(sg.Operators(co).Outputs(0))
                        else:
                            assert cc == "DEQUANTIZE", ("unexpected consumer of an int8 activation", key, cc)
            elif c == "STABLEHLO_COMPOSITE" and op.InputsLength() == 2:
                ct = sg.Tensors(op.Inputs(1))
                if TT[ct.Type()] != "FLOAT32" or ct.ShapeLength() != 1 or not g.has_data(ct):
                    continue
                on = nm(sg.Tensors(op.Outputs(0)).Name())
                m = re.search(r"layer_(\d+)\.\w+/", on) or re.search(r"layer_(\d+)/", on)
                key = None
                if "value_norm" in on:
                    continue
                if "per_layer_embedding_projection_norm" in on:
                    key = LM + "per_layer_projection_norm"
                elif m:
                    for kk, v in NORM.items():
                        if "/" + kk + "/" in on:
                            key = f"{LM}layers.{m.group(1)}.{v}"
                if key is None:
                    nxt = [g.code(sg.Operators(co)) for co in cons.get(op.Outputs(0), [])]
                    assert all(x == "FULLY_CONNECTED" for x in nxt), ("unmapped rms_norm", si, oi, on, nxt)
                    key = LM + "norm"
                floats.setdefault(ct.Buffer(), (key + ".weight", ct))
                if floats[ct.Buffer()][0] != key + ".weight":
                    assert np.array_equal(B.f32(floats[ct.Buffer()][0]), B.f32(key + ".weight")), ("float buffer shared, values differ", key)
                    allkeys.add(key + ".weight")
                nnorm += 1
            elif c == "MUL":
                for j in range(op.InputsLength()):
                    ct = sg.Tensors(op.Inputs(j))
                    if "_maybe_apply_skip_scale" in nm(ct.Name()) and g.has_data(ct):
                        L = re.search(r"layer_(\d+)\._maybe_apply_skip_scale", nm(ct.Name())).group(1)
                        key = f"{LM}layers.{L}.layer_scalar"
                        floats.setdefault(ct.Buffer(), (key, ct))
                        if floats[ct.Buffer()][0] != key:
                            assert np.array_equal(B.f32(floats[ct.Buffer()][0]), B.f32(key)), ("scalar buffer shared, values differ", key)
                            allkeys.add(key)
                        nscal += 1
        ndis = 0
        for ti, v in shared_in.items():
            assert ti not in touched
            ndis += int(max(v) / min(v) > 1.0001)
            new = float(np.median(v))
            nact_same += int(np.isclose(g.scales(sg.Tensors(ti))[0], new, rtol=1e-6))
            g.new_scale[(si, ti)] = np.array([new], np.float32)
            touched.add(ti)
            nact += 1
        print(f"subgraph {si} {nm(sg.Name())}: {nfc} FC, {nnorm} norm scales, {nscal} layer scalars, {len(touched)} int8 "
              f"activations set; shared inputs {len(shared_in)} ({ndis} with differing per-module scales, median used)")
    print(f"activation scales written: {nact} tensors ({nact_same} equal to the graph's)")

    # float constants (graph float32, checkpoint bf16; some norms store 1 + w)
    kinds = {}
    for buf, (key, t) in floats.items():
        cur = np.frombuffer(bytes(g.raw(t)), "<f4")
        new = B.f32(key).ravel()
        ref = A.f32(key).ravel() if A is not None else new
        if np.array_equal(cur, ref):
            tr = "w"
        elif np.allclose(cur, ref, rtol=4.5e-3, atol=1e-6):
            tr = "w~bf16"
        elif np.allclose(cur, ref + 1, rtol=4.5e-3, atol=1e-6):
            tr, new = "1+w", new + 1
        elif A is None:
            # without the base: decide between w and 1 + w from Google's values (norm scales sit near 1 or near 0)
            tr = "1+w" if np.abs(cur - 1 - new).mean() < np.abs(cur - new).mean() else "w?"
            new = new + 1 if tr == "1+w" else new
        else:
            raise AssertionError(("float constant != base", key, cur[:4], ref[:4]))
        kinds[tr] = kinds.get(tr, 0) + 1
        g.new_buf[buf] = np.frombuffer(new.astype("<f4").tobytes(), np.uint8)
    want = {k for k in B.f.keys() if k.startswith(LM) and (k.endswith("norm.weight") or k.endswith("layer_scalar"))}
    got = {k for k, _ in floats.values()} | allkeys
    print(f"float constants written: {len(floats)} {kinds}; checkpoint float keys not in the graph: {sorted(want - got)[:8]} ({len(want - got)})")

    # weights
    stat = {}
    for buf, (key, users) in weights.items():
        si, ti = users[0]
        t = g.m.Subgraphs(si).Tensors(ti)
        typ, sh = TT[t.Type()], t.ShapeAsNumpy().tolist()
        if key == PL:
            if A is not None:
                deq = unpack(g.raw(t), typ).reshape(sh).astype(np.float32) * g.scales(t)[:, None]
                base = A.f32(key + ".weight")
                err = np.abs(deq - base).max(1)
                assert (err <= 0.51 * g.scales(t) + 2e-5 * np.abs(base).max(1) + 1e-9).mean() > 0.999, ("PLMP graph != base", err.max())
            g.set_weight(buf, wq.view(np.uint8), "INT8", ws, users)
            stat["plmp INT8 (re-quantized)"] = stat.get("plmp INT8 (re-quantized)", 0) + 1
            continue
        bits = B.qbits(key + ".weight", sh[1])
        cb = B.cfg_bits(key)
        assert cb == bits, ("config bits != stored width", key, cb, bits)
        if A is not None:
            ab = A.qbits(key + ".weight", sh[1])
            if check_base(g, t, A, key + ".weight", ab, typ, key):
                assert np.allclose(g.scales(t), A.f32(key + ".weight_scale").ravel(), rtol=1e-6), ("graph weight scales != base", key)
                nchk += 1
        sc = B.f32(key + ".weight_scale").ravel()
        assert sc.size == sh[0], (key, sc.size, sh)
        g.set_weight(buf, B.tfl_bytes(key + ".weight", bits), TNAME[bits], sc, users)
        kind = f"{typ}->{TNAME[bits]}" if typ != TNAME[bits] else typ
        stat[kind] = stat.get(kind, 0) + 1
    print("weight buffers written:", dict(sorted(stat.items())), f"; base checks passed: {nchk}" if A is not None else "")
    g.save(os.path.join(a.out_dir, S10), rename=[(b"prefill_1024", b"prefilX_1024")] if a.no_prefill_1024 else None)
    del g
    for f in os.listdir(a.unpacked):
        dst = os.path.join(a.out_dir, f)
        if not os.path.exists(dst):
            src = os.path.join(a.unpacked, f)
            if a.copy_rest or f.endswith(".toml") or f.endswith(".pbtext"):
                shutil.copy(src, dst)
            else:
                os.symlink(os.path.abspath(src), dst)
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
