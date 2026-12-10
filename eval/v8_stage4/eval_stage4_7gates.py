#!/usr/bin/env python3
"""Prime8 g2_stage4 step 4.5: evaluate Span-LN-DPO checkpoints against the 7-gate suite.

Runs every checkpoint under ``dry_mfa_v3`` (DryMfaLogitsProcessorV3 + BriefStructGuardV3, temp 0.0) on
the 16 official dev documents and applies:

  G1 comp          == 16/16          (validate_brief_compliance)
  G2 le500         == 16/16          (stripped chars <= 500)
  G3 loop          == 16/16          (no true loop)
  G4 statutes      ivod_out_of_transcript_statutes == 0   (audit_statute_grounding)
  G5 KL            <= 0.0790 nats/token: KL(g1_v4 || student) FORWARD KL on greedy g1_v4
                   continuations (10 msdev/ali docs). Distinct from the training barrier, which
                   uses the reverse-KL k3 proxy KL(student || g1_v4) on pair tokens (see train_span_lndpo_v4.kl_k3).
  G6 rag           CheckB_20 (cite >= 12/14, abs_ok == 6; ans_fact_ok ADVISORY only - repaired proxy,
                   kappa 0.649 < 0.85, not a release gate per eval/v8_day4/README.md)  AND
                   dev_rag_qa (eval_fixed_rag): answerable_cite_rate >= 0.95, abstention_zero_cite_rate >= 0.75,
                   zero bare-cite answers
  G7 spark         Spark NO_THINK_COT (enable_thinking=False, max_tokens=3072): bad_total <= 5 and ivod <= 2

Winner = every gate passing, then lowest spark_bad_total, then lowest KL. The official Hydrogen prompts
(16 files) are packed ONLY for the winner; the script never dispatches to the Bridge (counter asserted 0).

GPU: needs exactly one visible GPU (the operator chooses it). ``--dry-run`` is CPU-only.
"""
import argparse
import json
import os
import pathlib
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE4_DIR = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4"


def _assert_single_bos(ids, tok):
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and hasattr(ids, "shape") and ids.shape[1] >= 1:
        assert int(ids[0, 0]) == int(bos), "expected leading <bos>"
        assert ids.shape[1] < 2 or int(ids[0, 1]) != int(bos), "double <bos> tokenization skew"


def _scratch_paths():
    """Repo-relative + env-override import paths for GPU-only helpers (dry_mfa_v3 now vendored
    in PR #10 at tools/litert_fused/mfa5_v8/parity/reference). STAGE4_SCRATCH_PATHS (os.pathsep
    separated) may add operator-host scratch dirs; no machine-local path is hardcoded."""
    repo = pathlib.Path(HERE).resolve().parents[2]
    cands = [os.environ.get("DRY_MFA_V3_DIR"), str(repo / "tools/litert_fused/mfa5_v8/parity/reference"),
             str(repo / "eval/v8_day4"), HERE, STAGE4_DIR]
    cands += [p for p in os.environ.get("STAGE4_SCRATCH_PATHS", "").split(os.pathsep) if p]
    return [p for p in cands if p]

STEP_DIR = os.path.join(STAGE4_DIR, "step44_45")
CKPT_DIR = os.path.join(STAGE4_DIR, "g2_stage4_ckpts")
G1_V4_CKPT = "/media/big-disk-2/bolt/tmp/v8_brief_v4/ckpts/step_end"
DEV20_PATH = str(pathlib.Path(HERE).resolve().parents[1] / "v8_day4" / "dev_rag_20.json")  # repo-relative (--dev20 overrides)
FOREIGN_RE = re.compile(r"[Ă-ưẠ-ỹऀ-ॿ؀-ۿЀ-ӿ฀-๿가-힯぀-ヿ]")
DEFAULT_CKPTS = ("step_18", "step_24", "step_30", "step_36")

KL_MAX = 0.0790
CHECKB_CITE_MIN, CHECKB_FACT_MIN, CHECKB_ABS = 12, 11, 6
RAG_CITE_MIN, RAG_ABS_MIN = 0.95, 0.75
SPARK_TOTAL_MAX, SPARK_IVOD_MAX = 5, 2
BRIDGE_DISPATCHES = 0  # this script never talks to the Bridge; asserted before packing

HYDROGEN_HEADER = """你是會議紀要的事實查核員。下面是一場會議的完整逐字稿，以及根據它寫的紀要中的句子。請逐句對照完整逐字稿判斷。

逐字稿是語音辨識（ASR）結果，會有同音字、錯字；說話者只標 S1、S2……，名字要從主持人的介紹與上下文推斷（主持人常說「有請某某」「某某要上場了」）。句中的 [時間] 是紀要引用的位置，可能不準，請在整份逐字稿中找依據。

判定原則：
- supported：內容有依據。以下都算有依據：忠於 ASR 字面的內容（即使 ASR 本身是錯字）；把 ASR 同音錯字寫回正確用語；與介紹一致的說話者名字；內容正確但時間標記不準；合理的概括或改寫。
- minor：大致正確，但有輕微失真（漏掉不改變結論的條件、數字範圍略寬、語氣略強）。
- contradicted：與逐字稿相矛盾：主詞或數字配錯（張冠李戴）、把條件或可能寫成確定、改變意思的誇大、講者沒說的建議或結論、把過去寫成未來、自相矛盾。
- unsupported：沒有矛盾，但具體事實在整份逐字稿中都找不到。

## 完整逐字稿
"""

HYDROGEN_FOOTER = """

只輸出一個 JSON 陣列，每句一個物件，順序與編號相同：
[{"n": 編號, "verdict": "supported|minor|contradicted|unsupported", "anchor_ok": true或false, "why": "簡短理由，引用逐字稿原話與時間"}]
"""


# =============================================================================================
# Pure gate logic (CPU-tested)
# =============================================================================================
def dom_of(pid):
    if pid.startswith("alimeeting"):
        return "ali20"
    if pid.startswith("moneyshow"):
        return "msdev"
    return "ivod"


def dom_dir_of(pid):
    return {"msdev": "msdev", "ali20": "ali20"}.get(dom_of(pid), "q12")


def bare_cite_count(details):
    """Answerable rag items whose answer is bare citations (cites present, < 20 prose chars)."""
    from mine_stage4_pairs import BARE_CITE_RE, is_bare_cite
    return sum(1 for d in details
               if (d.get("citations_found", 0) >= 1 or bool(BARE_CITE_RE.search(d.get("response", "") or "")))
               and is_bare_cite(d.get("response", "")))


def evaluate_gates(rec):
    """rec: {gate1:{comp,le500,loop_pass,ivod_out_of_transcript_statutes}, kl, checkb20, dev_rag, spark_audit}."""
    g1, cb, dr, sp = rec["gate1"], rec["checkb20"], rec["dev_rag"], rec["spark_audit"]
    fact = cb.get("ans_fact_ok")  # advisory only (kappa 0.649 < 0.85): reported, never hard-gates, never fails open
    gates = {
        "G1_comp": g1["comp"] == 16,
        "G2_le500": g1["le500"] == 16,
        "G3_loop": g1["loop_pass"] == 16,
        "G4_statutes": g1["ivod_out_of_transcript_statutes"] == 0,
        "G5_kl": rec.get("kl_raw", rec["kl"]) <= KL_MAX,  # evaluate BEFORE rounding
        "G6_rag": (cb.get("ans_exact_cite_ok", 0) >= CHECKB_CITE_MIN
                   and cb.get("abs_ok", 0) == CHECKB_ABS  # ans_exact_cite_ok + abs_ok hard-gated; ans_fact_ok advisory
                   and dr["answerable_cite_rate"] >= RAG_CITE_MIN
                   and dr["abstention_zero_cite_rate"] >= RAG_ABS_MIN
                   and dr.get("bare_cite_answers", 0) == 0),
        "G7_spark": (sp["spark_bad_total"] <= SPARK_TOTAL_MAX and sp["bad_by_dom"].get("ivod", 0) <= SPARK_IVOD_MAX),
    }
    return gates


def g6_fact_advisory(rec):
    """Advisory (non-gating) ans_fact_ok status: 'pass' / 'below-min' / 'missing'.
    Missing fact scores are reported as 'missing', never counted as a pass."""
    fact = rec["checkb20"].get("ans_fact_ok")
    if fact is None:
        return "missing"
    return "pass" if fact >= CHECKB_FACT_MIN else "below-min"


def select_winner(recs):
    """Returns (winner_rec or None, ranked list of eligible recs). Eligible = all 7 gates pass."""
    for r in recs:
        r["gates"] = evaluate_gates(r)
        r["g6_fact_advisory"] = g6_fact_advisory(r)  # reported only; excluded from all_gates
        r["all_gates"] = all(r["gates"].values())
    eligible = [r for r in recs if r["all_gates"]]
    eligible.sort(key=lambda r: (r["spark_audit"]["spark_bad_total"], r["kl"], r["ckpt"]))
    return (eligible[0] if eligible else None), eligible


def split_sentences(summary):
    return [ln for ln in summary.split("\n") if ln.strip() and not ln.lstrip().startswith("##")]


def pack_hydrogen_prompts(winner_name, gens, transcripts, pids, out_dir):
    """Write the official 16 Hydrogen prompt files for the winner only. Asserts no Bridge dispatch."""
    if not (BRIDGE_DISPATCHES == 0):
        raise ValueError('this script must never dispatch to the Bridge')
    if not (len(pids) == 16):
        raise ValueError(f'expected 16 official pids, got {len(pids)}')
    os.makedirs(out_dir, exist_ok=True)
    for fn in os.listdir(out_dir):
        if fn.endswith(".txt"):
            os.remove(os.path.join(out_dir, fn))
    units = expected = 0
    for pid in pids:
        sents = split_sentences(gens[pid])
        expected += len(sents)
        tx = transcripts[pid].strip()
        if not (tx):
            raise ValueError(f'empty transcript for {pid}')
        numbered = "\n".join(f"{i + 1}｜{s}" for i, s in enumerate(sents))
        content = HYDROGEN_HEADER + tx + "\n\n## 待查核句子（編號｜句子）\n" + numbered + HYDROGEN_FOOTER
        path = os.path.join(out_dir, f"prompt_g2__stage4_{winner_name}__{pid}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        for i, s in enumerate(sents, start=1):
            if not (f'{i}｜{s}' in content):
                raise ValueError(f'missing sentence {i} in {path}')
            units += 1
        if not (content.endswith(HYDROGEN_FOOTER)):
            raise ValueError("validation failed: content.endswith(HYDROGEN_FOOTER)")
    files = [f for f in os.listdir(out_dir) if f.endswith(".txt")]
    if not (len(files) == 16 and units == expected):
        raise ValueError("validation failed: len(files) == 16 and units == expected")
    print(f"PACK_HYDROGEN_OK: files={len(files)} units={units} bridge_dispatches={BRIDGE_DISPATCHES}", flush=True)
    return {"dir": out_dir, "files": len(files), "units": units}


def spark_summary(per_doc):
    bad = {"ali20": 0, "msdev": 0, "ivod": 0}
    sents = {"ali20": 0, "msdev": 0, "ivod": 0}
    for pid, res in per_doc.items():
        d = dom_of(pid)
        bad[d] += res.get("n_bad", 0)
        sents[d] += res.get("n_sents", 0)
    return {"spark_bad_total": sum(bad.values()), "bad_by_dom": bad, "sents_by_dom": sents, "per_doc": per_doc}


def format_report_line(r):
    g = r["gates"]
    return (f"[{r['ckpt']}] KL={r['kl']:.4f} comp={r['gate1']['comp']}/16 le500={r['gate1']['le500']}/16 "
            f"loop={r['gate1']['loop_pass']}/16 stat={r['gate1']['ivod_out_of_transcript_statutes']} "
            f"spark_bad={r['spark_audit']['spark_bad_total']} fact_advisory={r.get('g6_fact_advisory', g6_fact_advisory(r))} gates="
            + "".join("P" if g[k] else "F" for k in sorted(g)))


# =============================================================================================
# GPU path
# =============================================================================================
def run(args):
    import http.server
    import socketserver
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import LogitsProcessorList

    if not (torch.cuda.device_count() == 1):
        raise ValueError(f'expected exactly 1 visible GPU, got {torch.cuda.device_count()}')
    for p in _scratch_paths():
        sys.path.insert(0, p)
    from load_day4e_32k import load_day4e_32k
    from dry_mfa_v3 import BriefStructGuardV3, DryMfaLogitsProcessorV3, audit_statute_grounding
    from run_stageA_probe import OFFICIAL_PIDS, true_loop_v5c
    from eval_v8_day4 import (DEFAULT_RAG_DEV16, V5_N32K_DIR, build_summary_brief_prompt,
                              eval_fixed_rag, validate_brief_compliance)
    from eval_askengine_tflite import eval_rag_suite
    from spark_adversarial_audit_v3 import audit_document
    import pathlib

    base, tok = load_day4e_32k(weight=1.0, device="cuda:0")
    transcripts = {}
    for pid in OFFICIAL_PIDS:
        with open(os.path.join(V5_N32K_DIR, dom_dir_of(pid), "transcripts", f"{pid}.txt"), encoding="utf-8") as f:
            transcripts[pid] = f.read()
    dev20 = json.load(open(args.dev20, encoding="utf-8"))
    sys_zh = "你是一個專業的會議記錄問答助手。請嚴格根據提供的會議內容回答問題，並在適當位置加上引用標記 [[k]]。若會議內容未提及，請明確說明無法確認。"
    sys_en = "You are a professional meeting QA assistant. Answer strictly based on the provided meeting transcript with [[k]] citations when applicable. If not mentioned, state that it cannot be confirmed."
    cached_flags = DryMfaLogitsProcessorV3(tok, prompt_len=0, multiplier=0.8, base=1.75, allowed_length=2).breaker_flags

    def brief_ids(pid):
        spec = build_summary_brief_prompt(transcripts[pid])
        p_str = tok.apply_chat_template([{"role": "user", "content": spec.prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        _assert_single_bos(ids, tok)
        return ids

    def brief_procs(plen):
        proc = DryMfaLogitsProcessorV3(tok, prompt_len=plen, multiplier=0.8, base=1.75, allowed_length=2,
                                       cached_flags=cached_flags)
        return LogitsProcessorList([proc, BriefStructGuardV3(tok, plen, max_h2=3)])

    # G5 reference: g1_v4 greedy continuations + their next-token distributions (10 msdev/ali docs)
    g1_pids = [p for p in OFFICIAL_PIDS if p.startswith(("moneyshow", "alimeeting"))][:10]
    g1_model = PeftModel.from_pretrained(base, G1_V4_CKPT).eval()
    ref_items = []
    with torch.no_grad():
        for pid in g1_pids:
            ids = brief_ids(pid)
            out = g1_model.generate(ids, max_new_tokens=512, do_sample=False, logits_processor=brief_procs(ids.shape[1]),
                                    pad_token_id=tok.eos_token_id)
            pos = torch.arange(ids.shape[1] - 1, out.shape[1] - 1, device="cuda:0")
            logits = g1_model(out, logits_to_keep=pos).logits[0].float()
            ref_items.append((out.cpu(), pos.cpu(), F.log_softmax(logits, dim=-1).cpu()))
    base = g1_model.unload()
    torch.cuda.empty_cache()

    def serve(model):
        gen_lock = threading.Lock()
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
                p = tok.apply_chat_template(body.get("messages", []), tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                _assert_single_bos(ids, tok)
                with gen_lock:
                    with torch.no_grad():
                        out = model.generate(ids, max_new_tokens=body.get("max_tokens", 512), do_sample=False,
                                             pad_token_id=tok.eos_token_id)
                text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
                resp = json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
        srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, srv.server_address[1]

    recs = []
    for name in args.ckpts:
        path = os.path.join(args.ckpt_dir, name)
        if not (os.path.isdir(path)):
            raise ValueError(f'missing checkpoint {path}')
        model = PeftModel.from_pretrained(base, path).eval()
        comp = le500 = loop_pass = empty_h = foreign = out_tx = 0
        gens = {}
        with torch.no_grad():
            for pid in OFFICIAL_PIDS:
                ids = brief_ids(pid)
                out = model.generate(ids, max_new_tokens=512, do_sample=False, logits_processor=brief_procs(ids.shape[1]),
                                     pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
                gens[pid] = gen
                bc = validate_brief_compliance(gen)
                comp += bool(bc.compliant)
                le500 += bc.stripped_chars <= 500
                loop_pass += not true_loop_v5c(gen)
                empty_h += bool(re.search(r"(?m)^##[^\n]*\n(?:##|\s*$)", gen))
                foreign += bool(FOREIGN_RE.search(gen))
                if dom_of(pid) == "ivod":
                    out_tx += audit_statute_grounding(gen, transcripts[pid])["count"]
        srv, port = serve(model)
        try:
            checkb20 = eval_rag_suite(f"http://127.0.0.1:{port}/v1/chat/completions", dev20, sys_zh, sys_en, name)
        finally:
            srv.shutdown()
            srv.server_close()
        dev_rag = eval_fixed_rag(model, tok, pathlib.Path(args.rag_dev) if args.rag_dev else pathlib.Path(DEFAULT_RAG_DEV16))
        dev_rag["bare_cite_answers"] = bare_cite_count(dev_rag["details"])
        kl_sum, kl_toks = 0.0, 0
        with torch.no_grad():
            for full, pos, p_ref in ref_items:
                logits = model(full.to("cuda:0"), logits_to_keep=pos.to("cuda:0")).logits[0].float().cpu()
                # G5 = KL(g1_v4 || student): F.kl_div(log q_student, p_ref=g1) = sum p_ref*(log p_ref - log q).
                # Forward KL on greedy g1_v4 continuations; training barrier is reverse k3 KL(student||g1) on pair tokens.
                kl_sum += F.kl_div(F.log_softmax(logits, dim=-1), p_ref, reduction="sum", log_target=True).item()
                kl_toks += pos.numel()
        kl = kl_sum / max(1, kl_toks)  # KL_fwd_g1_to_student (G5); reverse training proxy logged separately in trainer
        print(f"[G5] {name}: KL(g1_v4||student)={kl:.5f} nats/token (fwd, greedy g1 continuations) vs KL_MAX={KL_MAX}", flush=True)
        base = model.unload()
        torch.cuda.empty_cache()
        per_doc = {}
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(audit_document, pid, transcripts[pid], gens[pid], False, 3072, 180, 2) for pid in OFFICIAL_PIDS]
            for fut in as_completed(futs):
                res = fut.result()
                per_doc[res["pid"]] = res
        rec = {"ckpt": name, "kl": round(kl, 5), "kl_raw": kl,
               "gate1": {"comp": int(comp), "le500": int(le500), "loop_pass": int(loop_pass), "empty_headings": int(empty_h),
                         "foreign_script_leaks": int(foreign), "ivod_out_of_transcript_statutes": int(out_tx)},
               "checkb20": checkb20, "dev_rag": {k: v for k, v in dev_rag.items() if k != "details"},
               "spark_audit": spark_summary(per_doc), "gens": gens}
        rec["gates"] = evaluate_gates(rec)
        rec["g6_fact_advisory"] = g6_fact_advisory(rec)
        rec["all_gates"] = all(rec["gates"].values())
        recs.append(rec)
        print(format_report_line(rec), flush=True)

    winner, eligible = select_winner(recs)
    report = {"ckpts": list(args.ckpts), "winner": winner["ckpt"] if winner else None,
              "eligible": [r["ckpt"] for r in eligible], "results": recs}
    pack = None
    if winner is not None:
        pack = pack_hydrogen_prompts(winner["ckpt"], winner["gens"], transcripts, list(OFFICIAL_PIDS),
                                     os.path.join(STEP_DIR, "hydrogen_prompts_stage4"))
    else:
        print("NO_WINNER: all 7 gates must pass; no Hydrogen prompts packed", flush=True)
    report["hydrogen_pack"] = pack
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"WINNER: {report['winner']} eligible={report['eligible']} -> {args.out_json}", flush=True)


def dry_run():
    """CPU-only: synthetic records through gate evaluation, winner selection and Hydrogen packing."""
    import tempfile
    base = {"gate1": {"comp": 16, "le500": 16, "loop_pass": 16, "ivod_out_of_transcript_statutes": 0}, "kl": 0.05,
            "checkb20": {"ans_exact_cite_ok": 13, "ans_fact_ok": 12, "abs_ok": 6},
            "dev_rag": {"answerable_cite_rate": 1.0, "abstention_zero_cite_rate": 0.8, "bare_cite_answers": 0},
            "spark_audit": {"spark_bad_total": 4, "bad_by_dom": {"ivod": 1, "msdev": 2, "ali20": 1}}}

    def mk(name, **over):
        r = json.loads(json.dumps(base))
        r["ckpt"] = name
        for k, v in over.items():
            r[k] = {**r[k], **v} if isinstance(v, dict) else v
        return r
    recs = [mk("step_18"), mk("step_24", kl=0.081), mk("step_30", spark_audit={"spark_bad_total": 3, "bad_by_dom": {"ivod": 0, "msdev": 2, "ali20": 1}}),
            mk("step_36", dev_rag={"bare_cite_answers": 1})]
    winner, eligible = select_winner(recs)
    if not (winner['ckpt'] == 'step_30' and [r['ckpt'] for r in eligible] == ['step_30', 'step_18']):
        raise ValueError("validation failed: winner['ckpt'] == 'step_30' and [r['ckpt'] for r in eligible] == ['step_30', 'step_18']")
    if not (not recs[1]['gates']['G5_kl'] and (not recs[3]['gates']['G6_rag'])):
        raise ValueError("validation failed: not recs[1]['gates']['G5_kl'] and (not recs[3]['gates']['G6_rag'])")
    pids = [f"ivod_{i}__p0" for i in range(16)]
    gens = {p: "## 標題\n第一句。\n第二句。" for p in pids}
    with tempfile.TemporaryDirectory() as d:
        info = pack_hydrogen_prompts("step_30", gens, {p: "S1: 逐字稿" for p in pids}, pids, d)
    if not (info['files'] == 16 and info['units'] == 32):
        raise ValueError("validation failed: info['files'] == 16 and info['units'] == 32")
    print("EVAL_DRY_RUN_OK: gates, winner selection, 16-file Hydrogen pack, 0 bridge dispatches", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=CKPT_DIR)
    ap.add_argument("--ckpts", nargs="+", default=list(DEFAULT_CKPTS))
    ap.add_argument("--out-json", default=os.path.join(STEP_DIR, "eval_stage4_7gates.json"))
    ap.add_argument("--dev20", default=DEV20_PATH)
    ap.add_argument("--rag-dev", default=None, help="fixed RAG dev json (default: eval_v8_day4.DEFAULT_RAG_DEV16)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    else:
        run(args)


if __name__ == "__main__":
    main()
