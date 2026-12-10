#!/usr/bin/env python3
"""Vendored zero-overlap scrubber for Stage 4 pair mining (PR #11 P1-1).

Clean self-contained subset of AIW ``stage4b_sft.load_all_exclusions`` /
``assert_strict_zero_overlap`` (read-only inspected on ai-workstation,
``.../v8-day1-eval-scrubber/scripts/stage4b_sft.py``): loads eval/sealed-test
exclusions WITHOUT reading ``data/{v8,v6,v5}test/`` directly, and asserts
strict zero overlap of training rows against them. Paths are parameters
(defaults: the AIW locations, env-overridable via ``STAGE4B_*`` vars), so the
check can run from this repo instead of an unpushed scratch worktree.
Exclusions must be non-empty: an empty exclusion set can never pass silently.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

DAY1_DIR = pathlib.Path(os.environ.get("STAGE4B_DAY1_DIR", "/media/big-disk-2/bolt/tmp/v8_day2/day1_teacher"))
DATA_DIR = pathlib.Path(os.environ.get("STAGE4B_DATA_DIR", "/home/luigi/meeting-summarizer/data"))
FIXED_RAG_DEV16 = pathlib.Path(os.environ.get("STAGE4B_FIXED_RAG_DEV16", str(pathlib.Path.home() / ".cache/v8_day4/fixed_rag_dev16.json")))
PROBE11_JSON = pathlib.Path(os.environ.get("STAGE4B_PROBE11_JSON", "/media/big-disk-2/bolt/tmp/s12_qdef_eval/g1f1sp_title_rag_check.json"))
DEV20_JSON = pathlib.Path(os.environ.get("STAGE4B_DEV20_JSON", "/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json"))

CHECK_A_SIDS = {"ivod_17156", "ivod_16555", "ivod_15770", "ivod_15354", "ivod_16295", "moneyshow_20260616", "alimeeting_R0014_M0093"}


def norm_snip(text: str) -> str:
    s = re.sub(r"^\[\[\d+\]\][^\n]*\n?", "", text.strip())
    s = re.sub(r"^S\d+:\s*", "", s)
    s = re.sub(r"\s+", "", s)
    return s[:64]


def load_all_exclusions(data_dir=DATA_DIR, day1_dir=DAY1_DIR, fixed_rag_dev16=FIXED_RAG_DEV16,
                        probe11_json=PROBE11_JSON, dev20_json=DEV20_JSON) -> dict[str, set[str]]:
    """Load all eval and sealed-test exclusions WITHOUT reading data/{v8,v6,v5}test/ directly."""
    data_dir, day1_dir = pathlib.Path(data_dir), pathlib.Path(day1_dir)
    manifest = json.loads((day1_dir / "manifest_track_b_v2_scrubbed_sha256.json").read_text(encoding="utf-8"))
    v8_sids = set(manifest["split"]["v8test_sids"])

    m6 = json.loads((data_dir / "ivod_v6test_manifest.json").read_text(encoding="utf-8"))
    v6_sids = {f"ivod_{s['ivod_id']}" for s in m6.get("sessions", []) if isinstance(s, dict) and "ivod_id" in s}

    v5_dev_and_test: set[str] = set()
    for name in ("split_v2.json", "split.json", "split_a4test.json", "split_ali20.json",
                 "split_msdev.json", "split_rt_heldout38.json", "split_rt_dev.json", "split_rt_quick12.json"):
        p = data_dir / name
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            for k in ("heldout", "test", "val", "dev"):
                if k in obj and isinstance(obj[k], list):
                    for item in obj[k]:
                        sid = item if isinstance(item, str) else item.get("session") or item.get("id") or ""
                        if sid:
                            v5_dev_and_test.add(sid.split("__p")[0])
    for sub in ("tali", "ta4", "tivod", "tms", "ali20", "msdev", "msdev3", "q12"):
        sub_dir = data_dir / "v5/n32k" / sub
        if sub_dir.exists():
            for p in sub_dir.rglob("*.txt"):
                v5_dev_and_test.add(p.stem.split("__p")[0])

    rag16_items = json.loads(pathlib.Path(fixed_rag_dev16).read_text(encoding="utf-8"))["items"]
    rag16_sids = {c["sid"].split("__p")[0] for it in rag16_items for c in it["chunks"]}
    rag16_qids = {it["id"] for it in rag16_items}
    rag16_qs = {it["query"].strip() for it in rag16_items}
    rag16_snips = {norm_snip(c["text"]) for it in rag16_items for c in it["chunks"] if len(norm_snip(c["text"])) >= 20}

    b11_items = json.loads(pathlib.Path(probe11_json).read_text(encoding="utf-8"))["check_b"]
    b20_items = json.loads(pathlib.Path(dev20_json).read_text(encoding="utf-8"))
    # Union official repo dev_rag_20 (eval/v8_day4/dev_rag_20.json) if present beside this file's eval/ dir.
    _repo_dev20 = pathlib.Path(__file__).resolve().parents[1] / "v8_day4" / "dev_rag_20.json"
    if _repo_dev20.is_file() and _repo_dev20.resolve() != pathlib.Path(dev20_json).resolve():
        try:
            b20_items = b20_items + json.loads(_repo_dev20.read_text(encoding="utf-8"))
        except Exception:
            pass
    b_sids: set[str] = set(); b_qids: set[str] = set(); b_qs: set[str] = set(); b_snips: set[str] = set()
    for q in b11_items + b20_items:
        b_qids.add(q["id"]); b_qs.add(q["question"].strip())
        if q.get("meeting_id"):
            for m in str(q["meeting_id"]).split("+"):
                if m and m != "none":
                    b_sids.add(m.split("__p")[0])
        for ex in q.get("excerpts", []):
            ns = norm_snip(ex)
            if len(ns) >= 20:
                b_snips.add(ns)

    excl = {
        "v8_sids": v8_sids, "v6_sids": v6_sids, "v5_dev_and_test": v5_dev_and_test,
        "rag16_sids": rag16_sids, "b_sids": b_sids, "check_a_sids": set(CHECK_A_SIDS),
        "all_sids": (v8_sids | v6_sids | v5_dev_and_test | rag16_sids | b_sids | CHECK_A_SIDS) - {"", "none"},
        "all_qids": rag16_qids | b_qids, "all_qs": rag16_qs | b_qs, "all_snips": rag16_snips | b_snips,
    }
    for key in ("all_sids", "all_qids", "all_qs", "all_snips"):
        if not excl[key]:
            raise ValueError(f"overlap_scrubber: exclusion set {key} is empty; refusing to run a vacuous zero-overlap check")
    return excl


def extract_row_sids(row: dict[str, Any]) -> set[str]:
    sids: set[str] = set()
    for s in row.get("sids", []):
        if s and s != "none":
            sids.add(str(s).split("__p")[0])
    pid = row.get("part_id", "")
    if pid and pid != "none":
        sids.add(str(pid).split("__p")[0])
    mid = row.get("meeting_id", "")
    if mid and mid != "none":
        for m in str(mid).split("+"):
            if m and m != "none":
                sids.add(m.split("__p")[0])
    return sids


def extract_row_snips(row: dict[str, Any]) -> set[str]:
    snips: set[str] = set()
    for ex in row.get("excerpts", []):
        ns = norm_snip(ex)
        if len(ns) >= 20:
            snips.add(ns)
    return snips


REQUIRED_EXCLUSION_KEYS = ("v8_sids", "v6_sids", "v5_dev_and_test", "rag16_sids", "b_sids",
                           "check_a_sids", "all_sids", "all_qids", "all_qs", "all_snips")


def assert_strict_zero_overlap(rows: list[dict[str, Any]], excl: dict[str, set[str]]) -> dict[str, int]:
    """Raise ValueError unless rows have zero overlap with every exclusion set (all must be non-empty)."""
    missing = [k for k in REQUIRED_EXCLUSION_KEYS if k not in excl]
    if missing:
        raise ValueError(f"overlap_scrubber: missing exclusion keys {missing}")
    empty = [k for k in ("all_sids", "all_qids", "all_qs", "all_snips") if not excl[k]]
    if empty:
        raise ValueError(f"overlap_scrubber: empty exclusion sets {empty}; refusing vacuous check")
    counts = {"v8test_sid_ov": 0, "v6test_sid_ov": 0, "v5_dev_test_sid_ov": 0, "eval_sid_ov": 0,
              "qid_ov": 0, "question_ov": 0, "snippet_ov": 0}
    for r in rows:
        rsids = extract_row_sids(r)
        if not rsids:
            raise ValueError(f"ZERO-OVERLAP: row {r.get('id','?')!r} has empty sids (extract_row_sids empty); refusing fail-open")
        counts["v8test_sid_ov"] += len(rsids & excl["v8_sids"])
        counts["v6test_sid_ov"] += len(rsids & excl["v6_sids"])
        counts["v5_dev_test_sid_ov"] += len(rsids & excl["v5_dev_and_test"])
        counts["eval_sid_ov"] += len(rsids & (excl["rag16_sids"] | excl["b_sids"] | excl["check_a_sids"]))
        if r.get("id", "") in excl["all_qids"] or r.get("src_id", "") in excl["all_qids"]:
            counts["qid_ov"] += 1
        qtxt = (r.get("question") or r.get("query") or "").strip()
        if qtxt and qtxt in excl["all_qs"]:
            counts["question_ov"] += 1
        if extract_row_snips(r) & excl["all_snips"]:
            counts["snippet_ov"] += 1
    if not all(v == 0 for v in counts.values()):
        raise ValueError(f"ZERO-OVERLAP ASSERTION FAILED: {counts}")
    print(f"STRICT ZERO-OVERLAP ASSERTION PASS: {counts}", flush=True)
    return counts
