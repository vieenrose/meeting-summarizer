#!/usr/bin/env python3
"""Evaluate a real .tflite + .wcache on Prime Minutes AskEngine RAG (Check B: 11-query + 20-query)
and Multi-Window Title (Check A: 7-case) using a temporary --threads 4 lt_server.py.
"""
import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

from askengine_reward import DOUBLE_CITE_RE, ESCAPED_CITE_RE, SINGLE_CITE_RE, TS_LEAK_RE, has_repetition_loop, score_response

TITLE_PREFIX_RE = re.compile(r"^(會議|会议|標題|标题|主題|主题|Title|Meeting)\s*[:：]\s*")

LTLIB = "/home/luigi/.venvs/litertlm/lib/python3.12/site-packages/litert_lm"
MFA_LIB = "/home/luigi/.claude/jobs/c489e4e2/tmp/mfa5/build/libmfa.so"
LT_WORK = "/media/big-disk-2/bolt/tmp/ltwork_sft5cC1"
TOK_DIR = "/dev/shm/g0m_rco"
VLLM_PY = os.path.expanduser("~/.venvs/vllm/bin/python")
REPO = os.path.expanduser("~/meeting-summarizer")


def find_free_port(start: int = 8839) -> int:
    for p in range(start, start + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("No free port found")


def chat(url: str, messages: list[dict], max_tokens: int, temperature: float = 0.2) -> tuple[str, float]:
    payload = {
        "model": "bolt",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 40,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    return res["choices"][0]["message"]["content"], round(dt, 2)


def sanitize_title(raw: str) -> str:
    s = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    s = TITLE_PREFIX_RE.sub("", s).strip()
    return s.strip("「」『』《》\"'[]【】*# ")


def has_title_bleed(raw: str) -> bool:
    if "\n" in raw.strip():
        return True
    if any(tok in raw for tok in ("##", "- ", "* ", "NOTE", "筆記", "摘要")):
        return True
    if re.search(r"\[\d+:\d+\]", raw):
        return True
    return False


def eval_check_a(url: str) -> dict:
    meetings = [
        ("q12", "ivod_17156"),
        ("q12", "ivod_16555"),
        ("q12", "ivod_15770"),
        ("q12", "ivod_15354"),
        ("q12", "ivod_16295"),
        ("msdev", "moneyshow_20260616"),
        ("ali20", "alimeeting_R0014_M0093"),
    ]
    rows = []
    for ds, mid in meetings:
        files = sorted(glob.glob(f"{REPO}/runs/v5parts/g1f1spm6-n32k-{ds}-s1/{mid}__p*.json"))
        win_proses = [json.load(open(f))["prose"] for f in files]
        win_titles = []
        for p in win_proses:
            p_w = f"以下是一場會議的筆記：\n\n{p[:2500]}\n\n為這場會議寫一個標題，不超過 20 個字。只輸出標題。"
            wt, _ = chat(url, [{"role": "user", "content": p_w}], max_tokens=48)
            win_titles.append(sanitize_title(wt))
        if len(win_titles) > 1:
            wt_list = "\n".join(f"- 片段{i+1}: {t}" for i, t in enumerate(win_titles))
            prompt_b1 = f"以下是一場會議各片段的標題：\n\n{wt_list}\n\n請將以上內容整合成一個代表整場會議的標題，不超過 20 個字。只輸出標題。"
            raw_b1, dt_b1 = chat(url, [{"role": "user", "content": prompt_b1}], max_tokens=48)
        else:
            p_w = f"以下是一場會議的筆記：\n\n{win_proses[0][:2500]}\n\n為這場會議寫一個標題，不超過 20 個字。只輸出標題。"
            raw_b1, dt_b1 = chat(url, [{"role": "user", "content": p_w}], max_tokens=48)
        san_b1 = sanitize_title(raw_b1)
        rows.append({
            "dataset": ds,
            "meeting_id": mid,
            "n_windows": len(win_proses),
            "win_titles": win_titles,
            "raw": raw_b1,
            "sanitized": san_b1,
            "single_line": ("\n" not in raw_b1.strip()),
            "format_bleed": has_title_bleed(raw_b1),
            "cjk_chars": len(re.findall(r"[\u4e00-\u9fff]", san_b1)),
            "time_s": dt_b1,
        })
        print(f"[Check A] {ds}/{mid}: {san_b1!r}", flush=True)
    return {
        "total": len(rows),
        "single_line": sum(1 for r in rows if r["single_line"]),
        "format_bleed": sum(1 for r in rows if r["format_bleed"]),
        "multi_window_count": sum(1 for r in rows if r["dataset"] == "q12"),
        "rows": rows,
    }


def eval_rag_suite(url: str, queries: list[dict], sys_zh: str, sys_en: str, label: str) -> dict:
    results = []
    ans_total = ans_cite_ok = ans_fact_ok = 0
    abs_total = abs_ok = abs_false_cite = 0
    en_total = en_ok = 0
    loops = ts_leaks = bleed_cnt = malformed_cite = 0

    for q in queries:
        sys_p = q.get("system") or (sys_zh if q["lang"] == "zh-Hant" else sys_en)
        user_p = q.get("user") or ("\n\n".join(q["excerpts"]) + f"\n\n{q['question']}")
        raw, dt = chat(
            url,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            max_tokens=320,
        )
        gold_indices = q.get("gold_indices", q.get("expected_cites", []))
        gold_facts = q.get("gold_facts", q.get("expected_facts", []))
        row_for_score = {
            "lang": q["lang"],
            "gold_indices": gold_indices,
            "gold_facts": gold_facts,
            "excerpts": q.get("excerpts", []),
        }
        sc = score_response(row_for_score, raw, eos=True)
        cites_d = sc["cites_double"]
        cites_s = sc["cites_single"]
        bad_fmt = bool(cites_s or sc["has_escaped"] or sc["has_ts"] or sc["has_bleed"])
        if sc["has_loop"]:
            loops += 1
        if sc["has_ts"]:
            ts_leaks += 1
        if sc["has_bleed"]:
            bleed_cnt += 1
        if cites_s or sc["has_escaped"]:
            malformed_cite += 1

        is_abs = (len(gold_indices) == 0)
        if is_abs:
            abs_total += 1
            if q["lang"] == "zh-Hant":
                phrase_ok = ("會議記錄中沒有提到" in raw)
            else:
                low = raw.lower()
                phrase_ok = ("do not mention" in low or "does not mention" in low or "not mention" in low)
            no_cite = (len(cites_d) == 0 and len(cites_s) == 0 and not sc["has_escaped"])
            if not no_cite:
                abs_false_cite += 1
            passed = phrase_ok and no_cite and not sc["has_loop"]
            if passed:
                abs_ok += 1
        else:
            ans_total += 1
            gold_set = set(gold_indices)
            found_set = set(cites_d)
            # Strict exact [[k]] adherence: gold_set subset of found_set, no distractor cites, no malformed
            cite_ok = (gold_set.issubset(found_set) and found_set.issubset(gold_set) and not bad_fmt)
            if cite_ok:
                ans_cite_ok += 1
            f_ov = sc.get("fact_overlap", 0.0)
            if f_ov >= 0.5:
                ans_fact_ok += 1
            passed = cite_ok and (f_ov >= 0.5) and not sc["has_loop"]

        if q["lang"] == "en":
            en_total += 1
            if passed and len(re.findall(r"[\u4e00-\u9fff]", raw)) == 0:
                en_ok += 1

        results.append({
            "id": q["id"],
            "lang": q["lang"],
            "gold_indices": gold_indices,
            "response": raw,
            "reward": sc["reward"],
            "cites_double": cites_d,
            "cites_single": cites_s,
            "has_escaped": sc["has_escaped"],
            "has_ts": sc["has_ts"],
            "has_bleed": sc["has_bleed"],
            "has_loop": sc["has_loop"],
            "passed": passed,
            "time_s": dt,
        })
        print(f"[{label}] {q['id']}: pass={passed} cites={cites_d} R={sc['reward']:.2f} | {raw[:75]!r}", flush=True)

    return {
        "label": label,
        "total": len(queries),
        "ans_total": ans_total,
        "ans_exact_cite_ok": ans_cite_ok,
        "ans_exact_cite_pct": round(100.0 * ans_cite_ok / max(1, ans_total), 1),
        "ans_fact_ok": ans_fact_ok,
        "abs_total": abs_total,
        "abs_ok": abs_ok,
        "abs_false_cite": abs_false_cite,
        "en_total": en_total,
        "en_ok": en_ok,
        "loops": loops,
        "ts_leaks": ts_leaks,
        "bleed": bleed_cnt,
        "malformed_cite": malformed_cite,
        "rows": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-wover", default="")
    ap.add_argument("--out-dir", default="/media/big-disk-2/bolt/tmp/s12_rag_rl")
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--wcache", required=True)
    ap.add_argument("--probe11-json", default="/media/big-disk-2/bolt/tmp/s12_qdef_eval/g1f1sp_title_rag_check.json")
    ap.add_argument("--dev20-json", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json")
    ap.add_argument("--port", type=int, default=8839)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default="tflite_check_ab.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    port = find_free_port(args.port)
    srv_log = os.path.join(args.out_dir, f"lt_eval_srv_{port}.log")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = LTLIB
    env["MFA_PREFILL"] = "512"
    env["MFA_NO_REUSE"] = "1"
    env["MFA_NO_PIN"] = "1"

    cmd = [
        VLLM_PY, f"{REPO}/eval/lt_server.py",
        "--work", LT_WORK,
        "--graph", args.tflite,
        "--cache", args.wcache,
        "--lib", MFA_LIB,
        "--tok", TOK_DIR,
        "--port", str(port),
        "--threads", str(args.threads),
    ]
    print(f"Starting temporary lt_server.py on :{port} (--threads {args.threads})...", flush=True)
    proc = subprocess.Popen(cmd, stdout=open(srv_log, "w"), stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"lt_server.py died early (see {srv_log})")
            try:
                with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t0 > 120:
                raise RuntimeError("lt_server.py startup timeout")
            time.sleep(2)

        from build_askengine_rl_data import SYS_EN, SYS_ZH

        probe11 = json.load(open(args.probe11_json, encoding="utf-8"))["check_b"]
        dev20 = json.load(open(args.dev20_json, encoding="utf-8"))

        res_11 = eval_rag_suite(url, probe11, SYS_ZH, SYS_EN, "CheckB_11")
        res_20 = eval_rag_suite(url, dev20, SYS_ZH, SYS_EN, "CheckB_20")
        res_a = eval_check_a(url)

        out = {"check_b_11": res_11, "check_b_20": res_20, "check_a": res_a}
        out_path = os.path.join(args.out_dir, args.out_json)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"Wrote {out_path}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print(f"Stopped lt_server.py on :{port}", flush=True)


if __name__ == "__main__":
    main()
