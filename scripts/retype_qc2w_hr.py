#!/usr/bin/env python3
"""Retype FC weights of a LiteRT model to mixed QC2W / QC4W / QC8W (or block32 INT4)
with optional Hadamard rotation (custom `aeq.hadamard_rotation` or `DECOMPOSED_HADAMARD_ROTATION`).

Reads an `old.wover` (to match weight buffers in the input .tflite by blake2b hash) and a
`new.wover` + `spec.json` describing per-module:
  {"<module_name>": {"bits": 2|4|8, "granularity": "channel"|"block32", "hr_size": 0|64|...}}

If `spec.json` is omitted, infers bits/granularity from `new.wover` tensors and uses `--default-hr`.
"""
import argparse
import hashlib
import json
import mmap
import os
import shutil

import flatbuffers
from flatbuffers import flexbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s
from safetensors import safe_open


def pack2(q: np.ndarray) -> np.ndarray:
    q = q.reshape(-1).astype(np.int16)
    assert q.min() >= -2 and q.max() <= 1, (q.min(), q.max())
    assert q.size % 4 == 0
    u = (q & 0x3).astype(np.uint8)
    return (u[0::4] | (u[1::4] << 2) | (u[2::4] << 4) | (u[3::4] << 6)).astype(np.uint8)


def pack4(q: np.ndarray) -> np.ndarray:
    q = q.reshape(-1).astype(np.int16)
    assert q.min() >= -8 and q.max() <= 7, (q.min(), q.max())
    assert q.size % 2 == 0
    u = (q & 0xF).astype(np.uint8)
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def H(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=16).digest()


def make_hadamard(size: int) -> np.ndarray:
    h2 = np.array([[1, 1], [1, -1]], dtype=np.float32)
    h = h2
    while h.shape[0] < size:
        h = np.kron(h, h2)
    return (h / np.sqrt(float(size))).astype(np.float32)


def hr_flexbuffer(hadamard_size: int) -> bytes:
    fbb = flexbuffers.Builder()
    with fbb.Map():
        fbb.Int("hadamard_size", int(hadamard_size))
        fbb.VectorFromElements("random_binary_vector", [1] * int(hadamard_size))
    return fbb.Finish()


def ensure_opcode(model: s.ModelT, builtin_code: int, custom_code: str | None = None) -> int:
    for idx, oc in enumerate(model.operatorCodes):
        cc = oc.customCode.decode() if isinstance(oc.customCode, bytes) else oc.customCode
        if oc.builtinCode == builtin_code and (custom_code is None or cc == custom_code):
            return idx
    oc = s.OperatorCodeT()
    oc.deprecatedBuiltinCode = min(builtin_code, 127)
    oc.builtinCode = builtin_code
    if custom_code is not None:
        oc.customCode = custom_code
    model.operatorCodes.append(oc)
    return len(model.operatorCodes) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", help="Input .tflite")
    ap.add_argument("outp", help="Output .tflite")
    ap.add_argument("old_wover", help="Old .wover.safetensors (matches input .tflite)")
    ap.add_argument("new_wover", help="New .wover.safetensors")
    ap.add_argument("--spec", help="JSON per-module spec {name: {bits, granularity, hr_size}}")
    ap.add_argument("--hr-mode", choices=["custom", "decomp"], default="custom")
    ap.add_argument("--default-hr", type=int, default=0)
    args = ap.parse_args()

    f = open(args.inp, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(mm, 0))
    assert any(b.offset and b.offset > 1 for b in model.buffers), "expects >2GB extended flatbuffer"

    def raw(bi: int) -> bytes:
        b = model.buffers[bi]
        if b.data is not None and len(b.data):
            return bytes(np.asarray(b.data, np.uint8))
        return mm[b.offset:b.offset + b.size]

    OLD = safe_open(args.old_wover, "np")
    NEW = safe_open(args.new_wover, "np")
    spec = json.load(open(args.spec)) if args.spec else {}

    ids = None
    if os.path.exists(args.inp + ".ids"):
        a = np.fromfile(args.inp + ".ids", np.int32)
        ids = a[1:]
        print(f"reduced lm_head: {len(ids)} of {a[0]} rows", flush=True)

    names = sorted(k[:-2] for k in OLD.keys() if k.endswith(".q"))
    by_hash = {}
    for n in names:
        qo = OLD.get_tensor(n + ".q")
        so = OLD.get_tensor(n + ".s")
        pc = so.shape[1] == 1
        for rows in ([None] + ([ids] if n == "lm_head" and ids is not None else [])):
            q = qo if rows is None else qo[rows]
            by_hash[H(q.tobytes())] = (n, pc, "i8", rows)
            if not pc and q.min() >= -8 and q.max() <= 7:
                by_hash[H(pack4(q).tobytes())] = (n, pc, "i4", rows)

    match, seen = {}, set()
    for g in model.subgraphs:
        for t in g.tensors:
            if t.buffer in seen or t.type not in (s.TensorType.INT8, s.TensorType.INT4) or t.shape is None or len(t.shape) != 2:
                continue
            seen.add(t.buffer)
            if t.buffer >= len(model.buffers):
                continue
            r = raw(t.buffer)
            if not len(r):
                continue
            h = H(r)
            if h in by_hash:
                match[t.buffer] = by_hash[h]
    print(f"matched {len(match)} graph weight buffers", flush=True)

    ext = []

    def new_buf(payload: bytes) -> int:
        b = s.BufferT()
        b.offset, b.size = 2, len(payload)
        ext.append((b, payload))
        model.buffers.append(b)
        return len(model.buffers) - 1

    # Prepare new weight & scale buffers
    newbuf = {}  # old_bi -> (name, bw, bsc_or_None, sc_arr, bits, gran, hr_size, rows)
    for bi, (n, old_pc, old_kind, rows) in sorted(match.items()):
        qn = NEW.get_tensor(n + ".q")
        sc = NEW.get_tensor(n + ".s").astype(np.float32)
        if rows is not None:
            qn, sc = qn[rows], sc[rows]

        st_spec = spec.get(n, {})
        gran = st_spec.get("granularity", "channel" if sc.shape[1] == 1 else "block32")
        bits = st_spec.get("bits")
        if bits is None:
            if qn.min() >= -2 and qn.max() <= 1 and gran == "channel":
                bits = 2
            elif qn.min() >= -8 and qn.max() <= 7:
                bits = 4
            else:
                bits = 8
        hr_size = int(st_spec.get("hr_size", 0 if n == "lm_head" else args.default_hr))

        if bits == 2:
            if gran == "channel":
                assert sc.shape[1] == 1, (n, gran, sc.shape)
                bw = new_buf(pack2(qn).tobytes())
                bsc = None
            elif gran == "block64":
                # 2-bit block64 (Hadamard-64 aligned) for voxsum.qb2w_fc:
                # w_packed UINT8 [N, K/4], scales FLOAT16 [N, K/64] (raw, no quantization params).
                assert qn.ndim == 2 and qn.shape[1] % 64 == 0, (n, qn.shape)
                assert sc.shape == (qn.shape[0], qn.shape[1] // 64), (n, sc.shape, qn.shape)
                assert qn.min() >= -2 and qn.max() <= 1, (n, int(qn.min()), int(qn.max()))
                scales_f16 = np.maximum(sc.astype(np.float32), np.float32(6.1e-5)).astype(np.float16)
                assert np.all(np.isfinite(scales_f16)), n
                # reject zero/subnormal after fp16 rounding (min normal fp16 = 6.103515625e-5)
                assert np.all(scales_f16 >= np.float16(6.103515625e-5)), (
                    n, float(scales_f16.min()))
                bw = new_buf(pack2(qn).reshape(qn.shape[0], qn.shape[1] // 4).tobytes())
                bsc = new_buf(scales_f16.tobytes())
            else:
                raise ValueError(f"unsupported bits==2 granularity {gran} for {n}")
        elif bits == 4:
            if gran == "channel":
                assert sc.shape[1] == 1, (n, sc.shape)
                bw = new_buf(pack4(qn).tobytes())
                bsc = None
            else:
                assert gran == "block32" and qn.shape[1] // sc.shape[1] == 32, (n, qn.shape, sc.shape)
                s16 = sc.astype(np.float16)
                bw = new_buf(pack4(qn).tobytes())
                bsc = new_buf(s16.tobytes())
        elif bits == 8:
            if gran == "channel":
                assert sc.shape[1] == 1, (n, sc.shape)
                bw = new_buf(qn.astype(np.int8).tobytes())
                bsc = None
            else:
                assert gran == "block32" and qn.shape[1] // sc.shape[1] == 32, (n, qn.shape, sc.shape)
                s16 = sc.astype(np.float16)
                bw = new_buf(qn.astype(np.int8).tobytes())
                bsc = new_buf(s16.tobytes())
        else:
            raise ValueError(f"unsupported bits {bits} for {n}")

        newbuf[bi] = (n, bw, bsc, sc, bits, gran, hr_size, qn.shape)

    # Retype weight tensors and track which (subgraph, tensor_id) need Hadamard rotation
    fc_code = ensure_opcode(model, s.BuiltinOperator.FULLY_CONNECTED)
    qb2_code = ensure_opcode(model, s.BuiltinOperator.CUSTOM, "voxsum.qb2w_fc")
    if args.hr_mode == "custom":
        hr_code = ensure_opcode(model, s.BuiltinOperator.CUSTOM, "aeq.hadamard_rotation")
    else:
        reshape_code = ensure_opcode(model, s.BuiltinOperator.RESHAPE)

    hadamard_bufs = {}  # size -> buf_idx (for decomp mode)
    counts = {2: 0, 4: 0, 8: 0}
    hr_ops_inserted = 0

    for g in model.subgraphs:
        # Map tensor_id -> newbuf entry
        t_to_spec = {}
        sc_cache = {}
        for ti, t in enumerate(g.tensors):
            if t.buffer not in newbuf:
                continue
            n, bw, bsc, sc, bits, gran, hr_size, qshape = newbuf[t.buffer]
            if not ([int(v) for v in t.shape] == list(qshape)):
                continue  # already retyped weight tensor (e.g. scales sibling shape)
            r, c = qshape
            st_idx = -1
            if bits == 2 and gran == "block64":
                # Raw UINT8 packed weights [N, K/4] + raw FLOAT16 scales [N, K/64] tensor,
                # consumed by the CUSTOM op voxsum.qb2w_fc (no quantization params).
                t.shape = np.array([r, c // 4], np.int32)
                t.type = s.TensorType.UINT8
                t.quantization = None
                assert bsc is not None
                if bsc in sc_cache:
                    st_idx = sc_cache[bsc]
                else:
                    st = s.TensorT()
                    st.shape = np.array([r, c // 64], np.int32)
                    st.type = s.TensorType.FLOAT16
                    st.buffer = bsc
                    tname = t.name.decode() if isinstance(t.name, bytes) else (t.name or "w")
                    st.name = tname + "_scales"
                    st.isVariable = False
                    st.hasRank = False
                    g.tensors.append(st)
                    st_idx = len(g.tensors) - 1
                    sc_cache[bsc] = st_idx
                t.buffer = bw
                t_to_spec[ti] = (n, hr_size, bits, gran, st_idx)
                counts[bits] += 1
                continue
            if gran == "channel":
                qp = s.QuantizationParametersT()
                qp.scale = sc.reshape(-1).astype(np.float32)
                qp.zeroPoint = np.zeros(r, dtype=np.int64)
                qp.quantizedDimension = 0
                t.quantization = qp
            else:
                # block32
                if bsc in sc_cache:
                    st_idx = sc_cache[bsc]
                else:
                    st = s.TensorT()
                    st.shape = np.array([r, c // 32], np.int32)
                    st.type = s.TensorType.FLOAT16
                    st.buffer = bsc
                    tname = t.name.decode() if isinstance(t.name, bytes) else (t.name or "w")
                    st.name = tname + "_scales"
                    st.isVariable = False
                    st.hasRank = False
                    g.tensors.append(st)
                    st_idx = len(g.tensors) - 1
                    sc_cache[bsc] = st_idx
                qp = s.QuantizationParametersT()
                qp.detailsType = s.QuantizationDetails.BlockwiseQuantization
                d = s.BlockwiseQuantizationT()
                d.scales, d.zeroPoints, d.blockSize = st_idx, -1, 32
                qp.details = d
                qp.quantizedDimension = 0
                t.quantization = qp

            t.type = {2: s.TensorType.INT2, 4: s.TensorType.INT4, 8: s.TensorType.INT8}[bits]
            t.buffer = bw
            t_to_spec[ti] = (n, hr_size, bits, gran, st_idx)
            counts[bits] += 1

        # Insert Hadamard rotations for FC ops in this subgraph, sharing per (input_ti, hr_size)
        if not t_to_spec:
            continue
        rotated_cache = {}  # (in_ti, hr_size) -> rot_ti
        h_tensor_cache = {}  # hr_size -> h_ti
        new_ops = []
        for op in g.operators:
            if model.operatorCodes[op.opcodeIndex].builtinCode == s.BuiltinOperator.FULLY_CONNECTED and len(op.inputs) >= 2 and int(op.inputs[1]) in t_to_spec:
                w_ti = int(op.inputs[1])
                _, hr_size, bits, gran, scales_ti = t_to_spec[w_ti]
                if bits == 2 and gran == "block64":
                    # Replace FULLY_CONNECTED by CUSTOM voxsum.qb2w_fc (same output tensor).
                    if op.builtinOptionsType == s.BuiltinOptions.FullyConnectedOptions and op.builtinOptions is not None:
                        assert op.builtinOptions.fusedActivationFunction == s.ActivationFunctionType.NONE, (
                            w_ti, op.builtinOptions.fusedActivationFunction)
                    new_inputs = [int(op.inputs[0]), w_ti, scales_ti]
                    if len(op.inputs) >= 3:
                        bias_ti = int(op.inputs[2])
                        if bias_ti >= 0 and bias_ti < len(g.tensors):
                            bt = g.tensors[bias_ti]
                            nz = 1
                            if bt.shape is not None:
                                for dv in bt.shape:
                                    nz *= int(dv)
                            if nz > 0:
                                new_inputs.append(bias_ti)
                    op.opcodeIndex = qb2_code
                    op.inputs = np.array(new_inputs, dtype=np.int32)
                    op.builtinOptionsType = s.BuiltinOptions.NONE
                    op.builtinOptions = None
                    op.customOptions = None
                    assert s.TensorType.UINT8 == g.tensors[w_ti].type
                    assert s.TensorType.FLOAT16 == g.tensors[scales_ti].type
                if hr_size > 0:
                    in_ti = int(op.inputs[0])
                    key = (in_ti, hr_size)
                    if key not in rotated_cache:
                        in_t = g.tensors[in_ti]
                        assert in_t.type == s.TensorType.FLOAT32, (in_t.name, in_t.type)
                        in_name = in_t.name.decode() if isinstance(in_t.name, bytes) else (in_t.name or f"t{in_ti}")
                        if args.hr_mode == "custom":
                            rot_t = s.TensorT()
                            rot_t.name = in_name + f"_hr{hr_size}"
                            rot_t.type = s.TensorType.FLOAT32
                            rot_t.shape = in_t.shape.copy() if in_t.shape is not None else None
                            rot_t.shapeSignature = in_t.shapeSignature.copy() if in_t.shapeSignature is not None else None
                            rot_t.buffer = 0
                            g.tensors.append(rot_t)
                            rot_ti = len(g.tensors) - 1
                            cop = s.OperatorT()
                            cop.opcodeIndex = hr_code
                            cop.inputs = np.array([in_ti], dtype=np.int32)
                            cop.outputs = np.array([rot_ti], dtype=np.int32)
                            cop.customOptions = np.frombuffer(hr_flexbuffer(hr_size), dtype=np.uint8)
                            new_ops.append(cop)
                            rotated_cache[key] = rot_ti
                            hr_ops_inserted += 1
                        else:
                            # Decomposed: Reshape(x, [-1, hr_size]) -> FC(x2d, H) -> Reshape(y2d, orig_shape)
                            orig_shape = np.array(in_t.shape, dtype=np.int32)
                            pre_shape = np.array([-1, hr_size], dtype=np.int32)
                            total_elems = int(np.prod(orig_shape))
                            mid_shape = np.array([total_elems // hr_size, hr_size], dtype=np.int32)

                            def add_const(arr, cname):
                                bi = new_buf(arr.tobytes())
                                ct = s.TensorT()
                                ct.name = cname
                                ct.type = s.TensorType.INT32 if arr.dtype == np.int32 else s.TensorType.FLOAT32
                                ct.shape = np.array(arr.shape, dtype=np.int32)
                                ct.buffer = bi
                                g.tensors.append(ct)
                                return len(g.tensors) - 1

                            def add_act(shp, sig, aname):
                                at = s.TensorT()
                                at.name = aname
                                at.type = s.TensorType.FLOAT32
                                at.shape = np.array(shp, dtype=np.int32)
                                if sig is not None:
                                    at.shapeSignature = np.array(sig, dtype=np.int32)
                                at.buffer = 0
                                g.tensors.append(at)
                                return len(g.tensors) - 1

                            pre_shp_ti = add_const(pre_shape, in_name + "_preshp")
                            pre_ti = add_act(mid_shape, None, in_name + "_pre")
                            op_r1 = s.OperatorT()
                            op_r1.opcodeIndex = reshape_code
                            op_r1.inputs = np.array([in_ti, pre_shp_ti], dtype=np.int32)
                            op_r1.outputs = np.array([pre_ti], dtype=np.int32)
                            ro1 = s.ReshapeOptionsT()
                            ro1.newShape = pre_shape
                            op_r1.builtinOptionsType = s.BuiltinOptions.ReshapeOptions
                            op_r1.builtinOptions = ro1
                            new_ops.append(op_r1)

                            if hr_size not in h_tensor_cache:
                                if hr_size not in hadamard_bufs:
                                    hadamard_bufs[hr_size] = new_buf(make_hadamard(hr_size).tobytes())
                                ht = s.TensorT()
                                ht.name = f"hadamard_{hr_size}"
                                ht.type = s.TensorType.FLOAT32
                                ht.shape = np.array([hr_size, hr_size], dtype=np.int32)
                                ht.buffer = hadamard_bufs[hr_size]
                                g.tensors.append(ht)
                                h_tensor_cache[hr_size] = len(g.tensors) - 1

                            fc_out_ti = add_act(mid_shape, None, in_name + "_hr2d")
                            op_fc = s.OperatorT()
                            op_fc.opcodeIndex = fc_code
                            op_fc.inputs = np.array([pre_ti, h_tensor_cache[hr_size], -1], dtype=np.int32)
                            op_fc.outputs = np.array([fc_out_ti], dtype=np.int32)
                            fco = s.FullyConnectedOptionsT()
                            op_fc.builtinOptionsType = s.BuiltinOptions.FullyConnectedOptions
                            op_fc.builtinOptions = fco
                            new_ops.append(op_fc)

                            post_shp_ti = add_const(orig_shape, in_name + "_postshp")
                            rot_ti = add_act(orig_shape, in_t.shapeSignature, in_name + f"_hr{hr_size}")
                            op_r2 = s.OperatorT()
                            op_r2.opcodeIndex = reshape_code
                            op_r2.inputs = np.array([fc_out_ti, post_shp_ti], dtype=np.int32)
                            op_r2.outputs = np.array([rot_ti], dtype=np.int32)
                            ro2 = s.ReshapeOptionsT()
                            ro2.newShape = orig_shape
                            op_r2.builtinOptionsType = s.BuiltinOptions.ReshapeOptions
                            op_r2.builtinOptions = ro2
                            new_ops.append(op_r2)

                            rotated_cache[key] = rot_ti
                            hr_ops_inserted += 1
                    op.inputs = op.inputs.copy()
                    op.inputs[0] = rotated_cache[key]
            new_ops.append(op)
        g.operators = new_ops

    print(f"retyped tensor refs: {counts}, inserted {hr_ops_inserted} HR ops (mode={args.hr_mode})", flush=True)

    # Exact operator census (custom + retyped FC classes) before packing.
    from collections import Counter
    op_counts = Counter()
    for g in model.subgraphs:
        for op in g.operators:
            oc = model.operatorCodes[op.opcodeIndex]
            cc = oc.customCode.decode() if isinstance(oc.customCode, bytes) else oc.customCode
            if oc.builtinCode == s.BuiltinOperator.CUSTOM and cc:
                op_counts[{"voxsum.qb2w_fc": "qb2w_fc", "aeq.hadamard_rotation": "hadamard_rotation",
                           "voxsum.split_attn": "split_attn", "voxsum.i8_attention": "i8_attention"}.get(cc, cc)] += 1
            elif oc.builtinCode == s.BuiltinOperator.FULLY_CONNECTED and len(op.inputs) >= 2 and int(op.inputs[1]) >= 0:
                wt = g.tensors[int(op.inputs[1])]
                if wt.type == s.TensorType.FLOAT32:
                    op_counts["hadamard_decomp_fc"] += 1
                elif wt.type == s.TensorType.INT2:
                    op_counts["qc2w"] += 1
                elif wt.type == s.TensorType.INT4:
                    blk = (wt.quantization is not None and wt.quantization.detailsType == s.QuantizationDetails.BlockwiseQuantization)
                    op_counts["qb4w" if blk else "qc4w"] += 1
                elif wt.type == s.TensorType.INT8:
                    blk = (wt.quantization is not None and wt.quantization.detailsType == s.QuantizationDetails.BlockwiseQuantization)
                    op_counts["qb8w" if blk else "qc8w"] += 1
                else:
                    op_counts[f"fc_type_{int(wt.type)}"] += 1
            else:
                op_counts[f"builtin_{int(oc.builtinCode)}"] += 1
    print("op counts:", dict(sorted(op_counts.items())), flush=True)

    used = {t.buffer for g in model.subgraphs for t in g.tensors}
    dropped = 0
    for bi, b in enumerate(model.buffers):
        if bi not in used and b.offset and b.offset > 1:
            dropped += b.size
            b.offset, b.size = 0, 0
    print(f"dropped {dropped / 1e6:.1f} MB of unreferenced buffers", flush=True)

    def pack():
        bld = flatbuffers.Builder(64 * 1024 * 1024)
        bld.Finish(model.Pack(bld), file_identifier=b"TFL3")
        return bytes(bld.Output())

    align = 64
    extb = {id(e) for e, _ in ext}
    olds_ = sorted([(b.offset, b.size, b) for b in model.buffers
                    if b.offset and b.offset > 1 and id(b) not in extb], key=lambda x: x[0])
    for _, _, b in olds_:
        b.offset = 2
    fb1 = pack()
    pos = (len(fb1) + align - 1) // align * align
    plan = []
    for o, n, b in olds_:
        pos = (pos + align - 1) // align * align
        b.offset = pos
        plan.append((o, n, pos))
        pos += n
    for b, payload in ext:
        pos = (pos + align - 1) // align * align
        b.offset = pos
        plan.append((None, payload, pos))
        pos += len(payload)
    fb2 = pack()
    assert len(fb2) == len(fb1), (len(fb1), len(fb2))
    tmp = args.outp + ".part"
    with open(tmp, "wb") as fo:
        fo.write(fb2)
        for o, n, at in plan:
            fo.write(b"\0" * (at - fo.tell()))
            if o is None:
                fo.write(n)
            else:
                for a in range(o, o + n, 256 << 20):
                    fo.write(mm[a:min(o + n, a + (256 << 20))])
    os.replace(tmp, args.outp)
    if os.path.exists(args.inp + ".ids"):
        shutil.copyfile(args.inp + ".ids", args.outp + ".ids")
    print(f"wrote {args.outp} ({os.path.getsize(args.outp) / 1e9:.3f} GB, was {len(mm) / 1e9:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
