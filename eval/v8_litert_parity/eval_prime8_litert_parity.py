#!/usr/bin/env python3
"""Prime8 LiteRT parity gate: .tflite (via lt_server_v8_guardv3.py) vs the PyTorch reference, one command.

  python3 eval_prime8_litert_parity.py --tflite ~/.cache/v8_day4e/model_split_lm_v8_d4e.tflite --wcache ~/.cache/v8_day4e/split8lm_v8_d4e.wcache
  python3 eval_prime8_litert_parity.py --url http://127.0.0.1:8865       # use an already running guardv3 server
  python3 eval_prime8_litert_parity.py --dry-run                         # no server, no model: inputs + plan + self-check

Gates (exit 1 if any fails)
  BRIEF_500 (dev16, make_brief500_v3_config)  compliance N/N, le500 N/N, out_of_transcript_statutes == 0,
                                              |mean stripped-char delta| vs PyTorch <= --tol-delta (default 80)
  TITLE     (same 16 transcripts)             single-line N/N, 0 bleed, <= 20 CJK chars N/N
  RAG_QA    (dev_rag_20 = CheckB_20)          exact [[k]] cites on every answerable item, abstention 6/6, EN 4/4, 0 loops,
                                              0 timestamp/heading leaks, 0 malformed cites
  ISOLATION (server _meta)                    v3 guard ON only for BRIEF requests, never for TITLE / RAG
CPU only: the spawned server runs `nice -n 19`, --threads 2, CUDA_VISIBLE_DEVICES="" and refuses the production ports.
The PyTorch arm is NOT re-run (no GPU): --ref-json is the saved reference (gens + per-doc stripped chars).
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import parity_scoring as PS  # noqa: E402

RESERVED = {8831, 8832, 8833, 8834, 8851, 8871}
DEFAULT_WORK = "/media/big-disk-2/bolt/tmp/ltwork_sft5cC1"
DEFAULT_TOK = "/dev/shm/g0m_rco"
DEFAULT_LITERT_DIR = "/home/luigi/.venvs/litertlm/lib/python3.12/site-packages/litert_lm"
DEFAULT_RAG = os.path.join(REPO, "eval", "v8_day4", "dev_rag_20.json")
EXPECT_MODE = {"BRIEF": "SUMMARY_BRIEF_500", "TITLE": "TITLE", "RAG": "RAG_QA"}


def post(url: str, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(url: str, proc: subprocess.Popen | None, timeout: int = 900) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
                return json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            time.sleep(2)
    raise TimeoutError("server did not become healthy")


def spawn_server(a) -> tuple[subprocess.Popen, str]:
    if a.port in RESERVED:
        raise SystemExit(f"port {a.port} is reserved (production servers)")
    py = a.server_python or (os.path.expanduser("~/.venvs/vllm/bin/python") if os.path.exists(
        os.path.expanduser("~/.venvs/vllm/bin/python")) else sys.executable)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(a.threads), MFA_PREFILL="512", MFA_NO_PIN="1",
               MFA_NO_REUSE="1", LD_LIBRARY_PATH=a.litert_dir + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    cmd = ["nice", "-n", "19", py, os.path.join(HERE, "lt_server_v8_guardv3.py"), "--work", a.work, "--graph", a.tflite,
           "--tok", a.tok, "--port", str(a.port), "--threads", str(a.threads), "--deterministic", "--lib", a.lib, "--softcap", str(a.softcap)]
    if a.wcache:
        cmd += ["--cache", a.wcache]
    log = open(a.server_log, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def _kill(*_):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
    atexit.register(_kill)
    signal.signal(signal.SIGTERM, lambda *x: (_kill(), sys.exit(143)))
    return proc, f"http://127.0.0.1:{a.port}"


def load_inputs(a) -> dict:
    inp = {"missing": []}
    ref = {}
    if os.path.isfile(a.ref_json):
        ref = json.load(open(a.ref_json, encoding="utf-8"))
    else:
        inp["missing"].append(a.ref_json)
    pids = [p for p in PS.OFFICIAL_PIDS if not a.pids or p in a.pids]
    tx = {}
    for p in pids:
        path = PS.transcript_path(a.data, p)
        if os.path.isfile(path):
            tx[p] = open(path, encoding="utf-8").read()
        else:
            inp["missing"].append(path)
    queries = []
    if os.path.isfile(a.rag):
        queries = json.load(open(a.rag, encoding="utf-8"))
        if a.rag_ids:
            queries = [q for q in queries if q["id"] in a.rag_ids]
    else:
        inp["missing"].append(a.rag)
    inp.update(ref=ref, ref_gens=ref.get("gens", {}), ref_chars={k: v["stripped_chars"] for k, v in
                                                                 ref.get("per_doc_metrics", {}).items()},
               pids=[p for p in pids if p in tx], transcripts=tx, queries=queries)
    return inp


def dry_run(a, inp) -> int:
    report = {"mode": "dry-run", "softcap": getattr(a, "softcap", 30.0), "inputs_missing": inp["missing"], "brief_docs": len(inp["pids"]),
              "title_docs": len(inp["pids"]), "rag_queries": len(inp["queries"]),
              "has_reference": bool(inp["ref_gens"]), "ports_reserved": sorted(RESERVED), "threads": a.threads,
              "gates": {"brief": ["compliance_all", "le500_all", "statutes_zero", "length_delta_ok"],
                        "title": ["single_line_all", "zero_bleed", "cjk_le_max_all"],
                        "rag": ["cites_exact_all", "abstention_all", "en_all", "zero_loops", "zero_ts_bleed_malformed"],
                        "isolation": ["v3_only_on_brief"]}}
    try:
        sc = PS.load_scorers(a.ref_root, a.dry_mfa_v3, REPO)
    except Exception as e:  # noqa: BLE001
        report["self_check"] = f"skipped: {e}"
        sc = None
    if sc and inp["ref_gens"] and inp["pids"] and inp["queries"]:
        cands = {p: inp["ref_gens"][p] for p in inp["pids"] if p in inp["ref_gens"]}
        b = PS.brief_gate(cands, inp["transcripts"], sc, inp["ref_chars"], a.tol_delta)
        titles = {p: "會議重點整理" for p in cands}
        t = PS.title_gate(titles, sc)
        r = PS.rag_gate(inp["queries"], {q["id"]: q.get("demo_answer", "") for q in inp["queries"]}, sc, require_all_buckets=not bool(getattr(a, "rag_ids", [])))
        report["self_check"] = {"brief_reference_vs_itself": {k: b[k] for k in ("n", "compliant", "le500",
                                "out_of_transcript_statutes", "mean_abs_delta_chars", "pass")},
                                "title_stub": {k: t[k] for k in ("n", "single_line", "bleed", "cjk_le_max", "pass")},
                                "rag_demo_answers": {k: r[k] for k in ("ans_total", "ans_exact_cite_ok", "abs_total",
                                                     "abs_ok", "en_ok", "en_total", "loops", "pass")}}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if (a.strict_inputs and inp["missing"]) else 0


def run(a, inp, url: str) -> dict:
    sc = PS.load_scorers(a.ref_root, a.dry_mfa_v3, REPO)
    meta, t0 = [], time.time()

    def call(mode_key, body):
        body = dict(body, task_mode=EXPECT_MODE[mode_key], temperature=0.0, top_k=1, seed=0)
        r = post(url, body)
        m = r.get("_meta", {})
        ok = m.get("mode") == EXPECT_MODE[mode_key] and bool(m.get("guard_v3")) == (mode_key == "BRIEF")
        meta.append({"want": mode_key, "got": m.get("mode"), "guard_v3": m.get("guard_v3"), "ok": ok,
                     "stop": m.get("stop_reason"), "vocab_fp": m.get("vocab_fp")})
        return r["choices"][0]["message"]["content"], r

    out = {"started": time.strftime("%F %T"), "args": {k: v for k, v in vars(a).items() if k != "queries"}}
    only = set(a.only.split(","))
    brief_txt, title_raw = {}, {}
    if "brief" in only:
        for p in inp["pids"]:
            spec = sc.build_brief_prompt(inp["transcripts"][p])
            txt, r = call("BRIEF", {"messages": [{"role": "user", "content": spec.prompt}], "max_tokens": 512})
            brief_txt[p] = txt.strip()
            print(f"[BRIEF] {p}: {len(txt)} chars stop={meta[-1]['stop']} {r['timings']['predicted_ms'] / 1e3:.0f}s", flush=True)
        out["brief"] = PS.brief_gate(brief_txt, inp["transcripts"], sc, inp["ref_chars"], a.tol_delta)
        out["brief"]["gens"] = brief_txt
    if "title" in only:
        for p in inp["pids"]:
            spec = sc.build_title_prompt(inp["transcripts"][p])
            txt, _ = call("TITLE", {"messages": [{"role": "user", "content": spec.prompt}], "max_tokens": 48})
            title_raw[p] = txt
            print(f"[TITLE] {p}: {txt.strip()!r}", flush=True)
        out["title"] = PS.title_gate(title_raw, sc)
    if "rag" in only:
        resp = {}
        for q in inp["queries"]:
            sysm = q.get("system")
            msgs = ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": q["user"]}]
            txt, _ = call("RAG", {"messages": msgs, "max_tokens": 320})
            resp[q["id"]] = txt
            print(f"[RAG] {q['id']}: {txt[:70]!r}", flush=True)
        out["rag"] = PS.rag_gate(inp["queries"], resp, sc, require_all_buckets=not bool(a.rag_ids))
    bad = [m for m in meta if not m["ok"]]
    out["isolation"] = {"requests": len(meta), "violations": bad, "pass": not bad and bool(meta),
                        "vocab_fps": sorted({m["vocab_fp"] for m in meta if m["vocab_fp"]})}
    out["pass"] = all(out[k]["pass"] for k in ("brief", "title", "rag", "isolation") if k in out)
    out["elapsed_s"] = round(time.time() - t0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", default=os.path.expanduser("~/.cache/v8_day4e/model_split_lm_v8_d4e.tflite"))
    ap.add_argument("--wcache", default=os.path.expanduser("~/.cache/v8_day4e/split8lm_v8_d4e.wcache"))
    ap.add_argument("--url", default="", help="use a running guardv3 server instead of spawning one")
    ap.add_argument("--port", type=int, default=8865)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--work", default=DEFAULT_WORK)
    ap.add_argument("--tok", default=DEFAULT_TOK)
    ap.add_argument("--lib", default=os.environ.get("MFA_PARITY_LIB", "/media/big-disk-2/bolt/tmp/v8_litert_parity_build/libmfa_parity.so"))
    ap.add_argument("--litert-dir", default=DEFAULT_LITERT_DIR)
    ap.add_argument("--server-python", default="")
    ap.add_argument("--server-log", default="/media/big-disk-2/bolt/tmp/v8_litert_parity_build/parity_server.log")
    ap.add_argument("--ref-json", default=PS.DEFAULT_REF_JSON)
    ap.add_argument("--ref-root", default=PS.DEFAULT_REF_ROOT, help="checkout holding eval/qa_score_v8.py, title_rag_v8.py, rag_prompt_v8.py")
    ap.add_argument("--dry-mfa-v3", default=PS.DEFAULT_DRY_MFA_V3)
    ap.add_argument("--data", default=PS.DEFAULT_DATA)
    ap.add_argument("--rag", default=DEFAULT_RAG)
    ap.add_argument("--only", default="brief,title,rag")
    ap.add_argument("--pids", nargs="*", default=[], help="restrict BRIEF/TITLE docs")
    ap.add_argument("--rag-ids", nargs="*", default=[], help="restrict RAG queries")
    ap.add_argument("--tol-delta", type=float, default=80.0, help="max |mean stripped-char delta| vs PyTorch")
    ap.add_argument("--softcap", type=float, default=30.0, help="final logit softcap forwarded to server (recorded in report)")
    ap.add_argument("--out", default="parity_report.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strict-inputs", action="store_true", help="dry-run: exit 2 when an input file is missing")
    a = ap.parse_args(argv)
    if a.port in RESERVED:
        ap.error(f"port {a.port} is reserved")
    inp = load_inputs(a)
    if a.dry_run:
        return dry_run(a, inp)
    if inp["missing"]:
        print("missing inputs:", *inp["missing"], sep="\n  ", file=sys.stderr)
        return 2
    proc = None
    url = a.url
    if not url:
        proc, url = spawn_server(a)
    h = wait_health(url, proc)
    print("server:", h, flush=True)
    if not h.get("vocab_text_set"):
        print("FAIL: server has no set_vocab_text_pieces()", file=sys.stderr)
        return 1
    res = run(a, inp, url)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for k in ("brief", "title", "rag", "isolation"):
        if k in res:
            print(f"{k.upper():10s} {'PASS' if res[k]['pass'] else 'FAIL'}  {res[k].get('gates', '')}")
    print("PARITY", "PASS" if res["pass"] else "FAIL", f"({res['elapsed_s']} s) -> {a.out}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
