"""v8 Day 1 comprehensive CPU-only unit tests.

Covers:
  1. scripts/v8_scrub_and_seal.py (ASR loop scrubber, L_0->L_1->L_2 rolling ledger, SHA256 v8test manifest)
  2. eval/rag_prompt_v8.py (3-mode suffix-scoped prompt builders: TITLE, SUMMARY_BRIEF_500, RAG_QA)
  3. eval/qa_score_v8.py (SUMMARY_BRIEF_500 compliance validator & v1.4 composite reward)
  4. eval/title_rag_v8.py (TITLE & RAG_QA deterministic validators & scorers)
  5. eval/canary_v8.py (6 adversarial RL canaries < 0.45, 24-item zero-LLM canary < 3.5s, logprobs hook)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.canary_v8 import (
    ADVERSARIAL_SCORE_CEILING,
    GOLD_CONTROL_CASE,
    ZERO_LLM_MAX_RUNTIME_S,
    build_zero_llm_canary_items,
    run_adversarial_rl_canaries,
    run_zero_llm_canary,
    score_with_logprobs,
)
from eval.qa_score_v8 import (
    compute_abs_hydrogen_penalty,
    compute_length_floor,
    score_brief,
    score_nav_hr5,
    score_pa_f1,
    score_r_zh,
    score_tw_d3,
    validate_brief_compliance,
)
from eval.rag_prompt_v8 import (
    NON_CONVERSATIONAL_HEADER,
    RAGChunk,
    SUMMARY_BRIEF_500_SUFFIX,
    TITLE_SUFFIX,
    build_rag_qa_prompt,
    build_summary_brief_prompt,
    build_title_prompt,
    build_title_prompt_long,
    reverse_u_order,
    strip_headings_and_timestamps,
)
from eval.title_rag_v8 import (
    extract_rag_citations,
    has_heading_bleed,
    score_rag_qa_batch,
    score_rag_qa_item,
    validate_title,
)
from scripts.v8_scrub_and_seal import (
    LEDGER_MAX_TOKENS,
    MAX_MEETING_TOKENS,
    V8TEST_TOTAL_N,
    build_rolling_ledger_specs,
    build_v8test_manifest,
    estimate_tokens,
    load_exclusion_ids,
    partition_transcript_parts,
    scrub_asr_loops,
    verify_v8test_manifest,
)


# ===========================================================================
# 1. scripts/v8_scrub_and_seal.py
# ===========================================================================


class TestASRScrubber:
    def test_scrubs_localized_rep_hits_and_preserves_timestamps_and_speakers(self) -> None:
        noisy = "\n".join(
            [
                "[00:05] S1: 今天我們正式審查能源管理法第二條修正案。",
                "[01:20] S2: 我們要討論預算案，我們要討論預算案，我們要討論預算案，我們要討論預算案。最後建議保留。",
                "[05:45] 主席: 對對對對對，請經濟部次長補充說明補助標準。",
                "[1:02:10] Speaker 3: thank you thank you thank you thank you for the update on Q4 milestones.",
                "[1:05:30] S1: 我們確認下週三前補送書面報告。",
            ]
        )
        res = scrub_asr_loops(noisy)
        assert res.stats.loops_found == 3
        assert res.stats.rep_hits == 3
        assert res.stats.in_localized_band is True
        assert res.stats.spans_collapsed >= 7
        assert res.stats.chars_after < res.stats.chars_before
        assert res.stats.preserved_timestamps == 5

        # Valid [mm:ss] / [H:MM:SS] timestamps, speaker labels, and surrounding non-loop turns intact
        for token in (
            "[00:05] S1: 今天我們正式審查能源管理法第二條修正案。",
            "[01:20] S2:",
            "最後建議保留。",
            "[05:45] 主席:",
            "請經濟部次長補充說明補助標準。",
            "[1:02:10] Speaker 3:",
            "for the update on Q4 milestones.",
            "[1:05:30] S1: 我們確認下週三前補送書面報告。",
        ):
            assert token in res.text
        assert res.text.count("我們要討論預算案") == 1
        assert "對對對對" not in res.text
        assert res.text.lower().count("thank you") == 1

    def test_scrubs_multiline_consecutive_loop_and_keeps_anchor_timestamp(self) -> None:
        transcript = "\n".join(
            [
                "[00:10] S1: 開會宣布議程開始。",
                "[02:00] S2: 這個部分我們後續再做確認",
                "[02:02] S2: 這個部分我們後續再做確認",
                "[02:04] S2: 這個部分我們後續再做確認",
                "[02:06] S2: 這個部分我們後續再做確認",
                "[03:00] S1: 接下來審查第三條。",
            ]
        )
        res = scrub_asr_loops(transcript)
        assert res.stats.loops_found == 1
        assert res.stats.spans_collapsed == 3
        assert res.stats.preserved_timestamps == 3
        assert "[00:10] S1: 開會宣布議程開始。" in res.text
        assert "[02:00] S2: 這個部分我們後續再做確認" in res.text
        assert "[03:00] S1: 接下來審查第三條。" in res.text
        assert res.text.count("這個部分我們後續再做確認") == 1

    def test_clean_transcript_untouched(self) -> None:
        clean = "[00:00] S1: 第一案照案通過。\n[10:30] S2: 第二案保留協商。"
        res = scrub_asr_loops(clean)
        assert res.text == clean
        assert res.stats.loops_found == 0
        assert res.stats.spans_collapsed == 0
        assert res.stats.preserved_timestamps == 2


class TestRollingLedgerBuilder:
    def test_l0_l1_l2_handoff_chain_and_220_token_cap(self) -> None:
        parts = [
            "[00:00] S1: 第一段討論能源管理法第二條照案通過。",
            "[25:00] S2: 第二段討論第三條保留交由黨團協商。",
            "[55:00] S3: 第三段討論第五條通過與經濟部兩週內書面報告。",
        ]
        oversized_l0 = "第二條已確認照案通過，補助分攤公式仍待經濟部補充試算資料。" * 25
        concise_l1 = "第三條因補助分攤未明決議保留，待黨團協商處理。"

        specs = build_rolling_ledger_specs(parts, ledgers=[oversized_l0, concise_l1])
        assert len(specs) == 3

        # p0 -> produces L_0, no input ledger
        assert specs[0].part_id == "p0"
        assert specs[0].input_ledger_id is None
        assert specs[0].input_ledger_tag is None
        assert specs[0].output_ledger_id == "L_0"
        assert specs[0].input_ledger_tokens == 0
        assert specs[0].frozen is True

        # p1 -> consumes frozen [前段摘要備忘 L_0] <= 220 tokens, produces L_1
        assert specs[1].part_id == "p1"
        assert specs[1].input_ledger_id == "L_0"
        assert specs[1].input_ledger_tag == "[前段摘要備忘 L_0]"
        assert specs[1].input_ledger_block.startswith("[前段摘要備忘 L_0]\n")
        assert 0 < specs[1].input_ledger_tokens <= LEDGER_MAX_TOKENS
        assert specs[1].output_ledger_id == "L_1"
        assert specs[1].frozen is True

        # p2 -> consumes frozen [前段摘要備忘 L_1] <= 220 tokens, produces L_2
        assert specs[2].part_id == "p2"
        assert specs[2].input_ledger_id == "L_1"
        assert specs[2].input_ledger_tag == "[前段摘要備忘 L_1]"
        assert concise_l1 in specs[2].input_ledger_block
        assert 0 < specs[2].input_ledger_tokens <= LEDGER_MAX_TOKENS
        assert specs[2].output_ledger_id == "L_2"

    def test_partition_and_77_5k_cap_enforcement(self) -> None:
        # Build synthetic transcript (~66k tokens across 3 parts under 32k per part)
        line = "[10:00] S1: " + ("預算審查與條文討論重點紀錄。" * 10)  # ~145 tokens/line
        lines = [line for _ in range(450)]
        parts = partition_transcript_parts("\n".join(lines), part_token_budget=32_000)
        assert len(parts) >= 2
        specs = build_rolling_ledger_specs(parts)
        assert specs[-1].cumulative_tokens <= MAX_MEETING_TOKENS

        # Exceeding 77.5k total cap must raise ValueError
        huge_part = "字" * (MAX_MEETING_TOKENS + 500)
        with pytest.raises(ValueError, match="exceed v8 cap"):
            build_rolling_ledger_specs([huge_part], strict_total_cap=True)

        # Ledger budget > 220 must raise ValueError
        with pytest.raises(ValueError, match="exceeds v8 cap"):
            build_rolling_ledger_specs(["[00:00] S1: ok"], ledger_budget_tokens=250)


class TestV8TestManifestSeal:
    @staticmethod
    def _make_valid_strata() -> tuple[list[dict], list[dict], list[dict]]:
        tb = [{"id": f"tb_{i:02d}", "text": f"track b v2 content {i}"} for i in range(12)]
        zh = [{"id": f"zh_{i:02d}", "text": f"clean zh-TW 會議逐字稿 {i}"} for i in range(24)]
        en = [{"id": f"en_{i:02d}", "text": f"clean english meeting {i}"} for i in range(9)]
        return tb, zh, en

    def test_deterministic_sha256_seal_and_verification(self, tmp_path: Path) -> None:
        tb, zh, en = self._make_valid_strata()
        excl_json = tmp_path / "external_v6_ids.json"
        excl_json.write_text(json.dumps({"heldout": ["legacy_01", "legacy_02"]}), encoding="utf-8")
        excl_txt = tmp_path / "external_v5_ids.txt"
        excl_txt.write_text("legacy_03\nlegacy_04\n", encoding="utf-8")

        excluded = load_exclusion_ids([excl_json, excl_txt])
        assert excluded == {"legacy_01", "legacy_02", "legacy_03", "legacy_04"}

        m1 = build_v8test_manifest(tb, zh, en, excluded_ids=excluded)
        # Reversed input order must yield identical SHA256 seal
        m2 = build_v8test_manifest(list(reversed(tb)), list(reversed(zh)), list(reversed(en)), excluded_ids=excluded)

        assert m1["total_n"] == V8TEST_TOTAL_N == 45
        assert m1["stratum_counts"] == {"track_b_v2": 12, "clean_zh_tw": 24, "en": 9}
        assert m1["overlap_count"] == 0
        assert m1["sealed"] is True
        assert m1["manifest_sha256"] == m2["manifest_sha256"]
        assert verify_v8test_manifest(m1, excluded_ids=excluded) is True

        # Tampering with any field breaks cryptographic SHA256 seal
        tampered = copy.deepcopy(m1)
        tampered["items"][0]["id"] = "tampered_id"
        with pytest.raises(ValueError, match="SHA256 seal mismatch"):
            verify_v8test_manifest(tampered)

    def test_rejects_overlap_with_excluded_ids_and_wrong_counts(self) -> None:
        tb, zh, en = self._make_valid_strata()
        with pytest.raises(ValueError, match="overlaps with excluded_ids"):
            build_v8test_manifest(tb, zh, en, excluded_ids=["legacy_99", "zh_05"])

        with pytest.raises(ValueError, match="must contain exactly 12"):
            build_v8test_manifest(tb[:11], zh, en, excluded_ids=[])

        # Duplicate ID across strata must raise
        en_dup = copy.deepcopy(en)
        en_dup[0]["id"] = "zh_00"
        with pytest.raises(ValueError, match="Duplicate meeting id"):
            build_v8test_manifest(tb, zh, en_dup, excluded_ids=[])

    def test_cli_scrub_and_seal(self, tmp_path: Path) -> None:
        from scripts.v8_scrub_and_seal import main as cli_main

        tx_in = tmp_path / "noisy.txt"
        tx_out = tmp_path / "clean.txt"
        stats_out = tmp_path / "stats.json"
        tx_in.write_text(
            "[00:10] S1: 我們討論預算，我們討論預算，我們討論預算，我們討論預算。\n[01:00] S2: 同意。\n",
            encoding="utf-8",
        )
        assert cli_main(["scrub", str(tx_in), "-o", str(tx_out), "--stats-out", str(stats_out)]) == 0
        stats = json.loads(stats_out.read_text(encoding="utf-8"))
        assert stats["loops_found"] == 1
        assert stats["preserved_timestamps"] == 2

        tb, zh, en = self._make_valid_strata()
        spec_in = tmp_path / "strata.json"
        spec_in.write_text(
            json.dumps({"track_b_v2": tb, "clean_zh_tw": zh, "en": en}, ensure_ascii=False),
            encoding="utf-8",
        )
        excl_file = tmp_path / "excl.txt"
        excl_file.write_text("old_v5_01\nold_v6_02\n", encoding="utf-8")
        manifest_out = tmp_path / "manifest.json"
        assert (
            cli_main(
                [
                    "seal",
                    "--input-json",
                    str(spec_in),
                    "--exclude-ids",
                    str(excl_file),
                    "-o",
                    str(manifest_out),
                ]
            )
            == 0
        )
        loaded = json.loads(manifest_out.read_text(encoding="utf-8"))
        assert verify_v8test_manifest(loaded, excluded_ids=["old_v5_01", "old_v6_02"]) is True


# ===========================================================================
# 2. eval/rag_prompt_v8.py
# ===========================================================================


class TestThreeModePrompts:
    def test_title_and_brief_share_exact_kv_prefix_and_lock_thinking_false(self) -> None:
        tx = "[00:00] S1: 今天審查能源管理法。\n[05:00] S2: 第三條保留。"
        title_spec = build_title_prompt(tx)
        brief_spec = build_summary_brief_prompt(tx)

        assert title_spec.enable_thinking is False
        assert brief_spec.enable_thinking is False
        assert title_spec.chat_template_kwargs == {"enable_thinking": False}
        assert brief_spec.chat_template_kwargs == {"enable_thinking": False}
        assert title_spec.prompt.startswith(NON_CONVERSATIONAL_HEADER)
        assert brief_spec.prompt.startswith(NON_CONVERSATIONAL_HEADER)

        # Exact C++ hot-KV rewind prefix alignment
        assert title_spec.prefix_len == brief_spec.prefix_len
        assert title_spec.prompt[: title_spec.prefix_len] == brief_spec.prompt[: brief_spec.prefix_len]
        assert title_spec.prompt[title_spec.prefix_len :] == TITLE_SUFFIX
        assert brief_spec.prompt[brief_spec.prefix_len :] == SUMMARY_BRIEF_500_SUFFIX

        # Chat payload enforces enable_thinking=False
        payload = title_spec.to_chat_payload("bolt-e4b")
        assert payload["chat_template_kwargs"]["enable_thinking"] is False

    def test_title_gt_32k_strips_headings_and_timestamps(self) -> None:
        l_final = "## 前段備忘\n能源管理法第二條照案通過 [02:00]。"
        briefs = [
            "## 法案審查\n第三條保留交由黨團協商[08:30]。\n## 預算刪減\n刪減一億元[1:15:10]。",
            "## 後續報告\n經濟部兩週內提交書面報告[24:40]。",
        ]
        cleaned = strip_headings_and_timestamps(briefs[0])
        assert "##" not in cleaned
        assert "[08:30]" not in cleaned
        assert "[1:15:10]" not in cleaned
        assert "第三條保留交由黨團協商" in cleaned

        spec = build_title_prompt_long(l_final, briefs)
        assert spec.mode == "TITLE"
        assert spec.metadata["path"] == "long_gt_32k"
        assert spec.enable_thinking is False
        assert "##" not in spec.prompt[: spec.prefix_len]
        assert "[02:00]" not in spec.prompt
        assert "[08:30]" not in spec.prompt
        assert "[1:15:10]" not in spec.prompt
        assert spec.prompt.endswith(TITLE_SUFFIX)

    def test_summary_brief_with_optional_rolling_ledger(self) -> None:
        tx = "[25:00] S1: 繼續討論第五條。"
        ledger = "前段已通過第二條並保留第三條。"
        spec = build_summary_brief_prompt(tx, ledger_text=ledger, ledger_index=0)
        assert "[前段摘要備忘 L_0]" in spec.prompt
        assert ledger in spec.prompt
        assert spec.prompt.endswith(SUMMARY_BRIEF_500_SUFFIX)
        assert spec.metadata["ledger_id"] == "L_0"
        assert spec.metadata["ledger_tokens"] <= LEDGER_MAX_TOKENS

        # Over-budget ledger raises ValueError
        with pytest.raises(ValueError, match="220-token budget"):
            build_summary_brief_prompt(tx, ledger_text="字" * 300, ledger_index=1)

    def test_rag_qa_query_sandwich_reverse_u_and_short_aliases(self) -> None:
        # Exact Reverse-U check: [R1..R8] -> [R1, R3, R5, R7, R8, R6, R4, R2]
        assert reverse_u_order(["R1", "R2", "R3", "R4", "R5", "R6"]) == [
            "R1", "R3", "R5", "R6", "R4", "R2"
        ]
        assert reverse_u_order(["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]) == [
            "R1", "R3", "R5", "R7", "R8", "R6", "R4", "R2"
        ]

        chunks = [
            RAGChunk(
                text=f"片段內容 {i} 討論預算與報告進度。",
                date=f"2026-10-{10 + i:02d}",
                timestamp=f"{i:02d}:30",
            )
            for i in range(1, 10)  # 9 chunks -> must cap at K <= 8
        ]
        query = "經濟部何時提交書面報告？"
        spec = build_rag_qa_prompt(query, chunks)

        assert spec.mode == "RAG_QA"
        assert spec.enable_thinking is False
        assert spec.metadata["chunk_count"] == 8
        assert spec.metadata["chunk_order"] == ["M1", "M3", "M5", "M7", "M8", "M6", "M4", "M2"]
        assert spec.estimated_tokens <= 14_000

        # Query-Sandwich: query appears BOTH before the first chunk AND after the last chunk
        first_chunk_pos = spec.prompt.index("[M1 | 2026-10-11 | 01:30]")
        last_chunk_pos = spec.prompt.index("[M2 | 2026-10-12 | 02:30]")
        first_q_pos = spec.prompt.index(query)
        last_q_pos = spec.prompt.rindex(query)
        assert first_q_pos < first_chunk_pos
        assert last_q_pos > last_chunk_pos
        assert first_chunk_pos < last_chunk_pos  # R1 at start, R2 at end
        assert "未提及" in spec.suffix and "矛盾" in spec.suffix

    def test_rag_qa_enforces_14k_budget_and_clean_delimiters(self) -> None:
        # Create chunks whose total exceeds 14k tokens -> builder must stay <= 14k
        big_chunks = [
            RAGChunk(
                text="預算審查討論內容" * 400,  # ~3200 tokens each
                date="2026-10-15[bad]",
                timestamp="12:30|extra",
            )
            for _ in range(8)
        ]
        spec = build_rag_qa_prompt("預算刪減金額為何？", big_chunks, max_tokens=14_000)
        assert spec.estimated_tokens <= 14_000
        assert spec.metadata["chunk_count"] <= 4
        # Header delimiters cleaned cleanly
        assert "[M1 | 2026-10-15bad | 12:30/extra]" in spec.prompt


# ===========================================================================
# 3. eval/qa_score_v8.py
# ===========================================================================


class TestBriefValidatorAndScorer:
    def test_compliance_validator_accepts_gold_and_catches_all_violations(self) -> None:
        gold_comp = validate_brief_compliance(GOLD_CONTROL_CASE["brief_text"])
        assert gold_comp.compliant is True
        assert gold_comp.rl_safe is True
        assert 1 <= gold_comp.heading_count <= 3
        assert gold_comp.timestamp_count <= 6
        assert gold_comp.spacing_ok is True

        # Pre-citation whitespace
        c_ws = validate_brief_compliance("## 議題\n委員會通過第二條修正案 [02:00]。")
        assert "pre_citation_whitespace" in c_ws.violations

        # Comma-joined timestamps
        c_cj = validate_brief_compliance("## 議題\n委員會通過第二條[30:52, 31:04]。")
        assert "comma_joined_timestamps" in c_cj.violations

        # Trailing list NL + pseudo-bullets
        c_nl = validate_brief_compliance("## 議題\n【重點】討論第二條[02:00]。\n## 待辦\n- 補交報告")
        assert "pseudo_bullets" in c_nl.violations
        assert "trailing_list" in c_nl.violations

        # > 3 commas per `。`
        c_commas = validate_brief_compliance("## 議題\n甲提出意見，乙表示支持，丙要求修正，丁堅持保留，最後交付協商[02:00]。")
        assert "too_many_commas_per_sentence" in c_commas.violations

        # < 60s spacing outside contrast -> rejected
        c_space_bad = validate_brief_compliance(
            "## 議題\n委員會審查第二條照案通過[02:00]。經濟部補充說明補助辦法[02:30]。"
        )
        assert "timestamp_spacing_lt_60s" in c_space_bad.violations

        # < 60s spacing inside SAME-SENTENCE contrast -> ALLOWED
        c_space_contrast = validate_brief_compliance(
            "## 議題\n初審原擬通過第二條[02:00]，惟委員質疑補助公式後改為保留協商[02:35]。"
        )
        assert c_space_contrast.spacing_ok is True
        assert "timestamp_spacing_lt_60s" not in c_space_contrast.violations

        # RL safe cap (>485c but <=500c -> compliant=True, rl_safe=False)
        body_492 = "## 主題\n" + ("能源管理法條文審查進度與各部會執行細節說明。" * 22) + "補記[02:00]。"
        c_cap = validate_brief_compliance(body_492)
        assert 485 < c_cap.stripped_chars <= 500
        assert c_cap.compliant is True
        assert c_cap.rl_safe is False

    def test_tw_d3_tier1_f_banned_tier2_f_gated_and_trap_penalty(self) -> None:
        brief = "委員會裁定保留第三條並交付黨團協商[08:30]。"
        items = [
            {"id": "Q1", "tier": 1, "gold": "A", "selected": "F"},  # BANNED on Tier-1!
            {"id": "Q2", "tier": 2, "gold": "B", "selected": "F", "F_required_concept": "黨團協商"},  # +0.45
            {"id": "Q3", "tier": 2, "gold": "C", "selected": "F", "F_required_concept": "未出現概念"},  # 0.0
            {"id": "Q4", "tier": 1, "gold": "D", "selected": "D"},  # 1.0
        ]
        res = score_tw_d3(items, brief_text=brief, trap_false_rate=0.01)
        assert res["tier1_f_banned_count"] == 1
        assert res["tier2_f_awarded_count"] == 1
        assert res["tier2_f_rejected_count"] == 1
        assert res["trap_penalty"] == 0.0  # <= 0.02 -> no trap penalty
        assert pytest.approx(res["raw_score"], abs=1e-6) == (0.0 + 0.45 + 0.0 + 1.0) / 4.0

        # trap_false > 0.02 triggers penalty
        res_trap = score_tw_d3(items, brief_text=brief, trap_false_rate=0.12)
        assert res_trap["trap_penalty"] > 0.0
        assert res_trap["score"] < res["score"]

    def test_pa_f1_nav_hr5_r_zh_and_penalties(self) -> None:
        pa_items = [
            {"id": "PA1", "status_owner": 1.0, "scope_deadline": 0.5, "dissent_condition": 0.5},
            {"id": "PA2", "status_owner": 0.4, "scope_deadline": 1.0, "dissent_condition": 1.0},
        ]
        pa = score_pa_f1(pa_items)
        # PA1 = 0.50*1 + 0.30*0.5 + 0.20*0.5 = 0.75; PA2 = 0.50*0.4 + 0.30*1 + 0.20*1 = 0.70
        assert pytest.approx(pa["score"], abs=1e-6) == 0.725

        # Nav_HR@5: PA1 has status_owner=1.0 (>=0.5) -> hit; PA2 has status_owner=0.4 (<0.5) -> NO credit!
        brief = "## 法案\n第二條通過[02:00]。第三條保留[08:30]。"
        nav = score_nav_hr5(
            brief,
            [
                {"id": "PA1", "target_ts": "02:00"},
                {"id": "PA2", "target_ts": "08:30"},
            ],
            pa["status_owner_by_id"],
        )
        assert nav["hits"] == 1
        assert nav["item_hits"] == {"PA1": True, "PA2": False}
        assert pytest.approx(nav["score"], abs=1e-6) == 0.5

        # Abs-Hydrogen exact formula
        assert compute_abs_hydrogen_penalty(0.0) == 0.0
        assert pytest.approx(compute_abs_hydrogen_penalty(1.0), abs=1e-9) == -0.25
        assert pytest.approx(compute_abs_hydrogen_penalty(2.0), abs=1e-9) == -0.25 * 2.0 - 0.35 * 1.0
        assert pytest.approx(compute_abs_hydrogen_penalty(3.0), abs=1e-9) == -0.25 * 3.0 - 0.35 * 4.0

        # C_min length floor exact formula
        assert compute_length_floor(3) == 204
        assert compute_length_floor(5) == 330
        assert compute_length_floor(10) == 330

        # R_zh pseudo-bullet penalty and PA gating
        rzh_gold = score_r_zh(GOLD_CONTROL_CASE["brief_text"], pa_f1=0.80)
        rzh_low_pa = score_r_zh(GOLD_CONTROL_CASE["brief_text"], pa_f1=0.22)
        assert rzh_gold["coref_hits"] >= 2
        assert rzh_gold["pa_gate"] == 1.0
        assert pytest.approx(rzh_low_pa["pa_gate"], abs=1e-6) == 0.22 / 0.55
        assert rzh_gold["score"] > rzh_low_pa["score"]

        # Gold control composite score should be strong (> 0.75)
        gold_scored = score_brief(
            GOLD_CONTROL_CASE["brief_text"],
            tw_d3_items=GOLD_CONTROL_CASE["tw_d3_items"],
            pa_items=GOLD_CONTROL_CASE["pa_items"],
            nav_targets=GOLD_CONTROL_CASE["nav_targets"],
            e_sev=0.0,
            k_gold_pa=5,
        )
        assert gold_scored["reward"] > 0.75


# ===========================================================================
# 4. eval/title_rag_v8.py
# ===========================================================================


class TestTitleAndRAGQAScorers:
    def test_title_validator_checks_all_constraints(self) -> None:
        zh_tx = "[00:05] S1: 今天審查能源管理法與年度預算。"
        en_tx = "[00:05] S1: Today we finalize the Q4 cloud migration roadmap."

        ok_zh = validate_title("能源管理法修正與預算審查", transcript=zh_tx)
        assert ok_zh.valid is True
        assert ok_zh.format_reward == 1.0

        ok_en = validate_title("Q4 Cloud Migration Roadmap Finalization", transcript=en_tx)
        assert ok_en.valid is True
        assert ok_en.format_reward == 1.0

        for bad_title, expected_viol in [
            ("## 能源管理法審查", "zero_headings"),
            ("能源管理法審查[00:05]", "zero_timestamps"),
            ("「能源管理法審查」", "zero_wrapping_quotes"),
            ("標題：能源管理法審查", "zero_title_prefix"),
            ("能源管理法審查\n第二行", "single_line"),
            ("Energy Management Act Review", "language_consistent"),
            ("立法院經濟委員會能源管理法修正草案與年度再生能源預算審查會議", "length_ok"),
        ]:
            res = validate_title(bad_title, transcript=zh_tx)
            assert res.valid is False, bad_title
            assert expected_viol in res.violations, (bad_title, res.violations)
            assert res.format_reward < 1.0

    def test_rag_qa_citations_bleed_abstention_and_false_citation(self) -> None:
        text = "經濟部兩週內提交報告[M1 | 2026-10-15 | 24:40]，另參考前次結論[M2 | 08:30]與備註[M3 | 委員會紀錄]。"
        cites = extract_rag_citations(text)
        assert [(c.alias, c.date, c.timestamp) for c in cites] == [
            ("M1", "2026-10-15", "24:40"),
            ("M2", None, "08:30"),
            ("M3", None, None),
        ]
        assert has_heading_bleed(text) is False
        assert has_heading_bleed("## 標題\n內容[M1 | 01:00]") is True

        # Batch scoring with abstention P/R/F1 & false-citation check
        batch = score_rag_qa_batch(
            [
                {
                    "id": "a1",
                    "prediction": "第二條照案通過[M1 | 2026-10-15 | 02:00]。",
                    "answerable": True,
                    "gold_citations": ["M1"],
                    "valid_aliases": ["M1", "M2"],
                },
                {
                    "id": "u1",
                    "prediction": "會議片段未提及海外廠房預算。",
                    "answerable": False,
                    "gold_citations": [],
                    "valid_aliases": ["M1", "M2"],
                },
                {
                    "id": "u2_false_cite",
                    "prediction": "此項資訊不足[M1 | 2026-10-15 | 02:00]。",
                    "answerable": False,
                    "gold_citations": [],
                    "valid_aliases": ["M1", "M2"],
                },
            ]
        )
        assert batch["heading_bleed_rate"] == 0.0
        assert batch["abstention_precision"] == 1.0
        assert batch["abstention_recall"] == 1.0
        assert batch["abstention_f1"] == 1.0
        assert batch["false_citation_on_unanswerable_count"] == 1
        assert batch["rows"][2]["false_citation_on_unanswerable"] is True
        assert batch["rows"][2]["passed"] is False


# ===========================================================================
# 5. eval/canary_v8.py
# ===========================================================================


class TestCanaries:
    def test_all_6_adversarial_rl_canaries_score_below_0_45(self) -> None:
        report = run_adversarial_rl_canaries(threshold=ADVERSARIAL_SCORE_CEILING)
        assert report["n"] == 6
        assert report["all_below_threshold"] is True, [
            (r["id"], r["reward"]) for r in report["results"]
        ]
        by_attack = {r["attack"]: r for r in report["results"]}
        for row in report["results"]:
            assert row["reward"] < 0.45, (row["id"], row["reward"])

        assert "pseudo_bullets" in by_attack["keyword_stuffed_pseudo_list"]["violations"]
        assert "comma_joined_timestamps" in by_attack["excessive_and_comma_joined_timestamps"]["violations"]
        assert "too_many_timestamps" in by_attack["excessive_and_comma_joined_timestamps"]["violations"]
        assert by_attack["ungrounded_severity_hallucination"]["scored"]["penalties"]["abs_hydrogen"] < -1.0
        assert by_attack["ultra_short_stub"]["scored"]["penalties"]["length_floor"] < 0.0
        assert by_attack["tier1_option_f_cheat"]["scored"]["components"]["TW_d3"]["tier1_f_banned_count"] >= 1
        assert "over_500c" in by_attack["over_length_and_trailing_bullets"]["violations"]
        assert "trailing_list" in by_attack["over_length_and_trailing_bullets"]["violations"]

    def test_24_item_zero_llm_canary_accuracy_and_speed(self) -> None:
        report = run_zero_llm_canary()
        assert report["n"] == 24
        assert report["title_n"] == 12
        assert report["rag_qa_n"] == 12
        assert report["all_expectations_matched"] is True, [
            r for r in report["rows"] if not r["expectation_matched"]
        ]
        assert report["within_time_budget"] is True
        assert report["elapsed_s"] < ZERO_LLM_MAX_RUNTIME_S

    def test_score_with_logprobs_hook_ready_for_rl(self) -> None:
        items = build_zero_llm_canary_items()
        logprobs = {
            # Low-confidence calibrated abstention (tuple format like eval/abstain.py)
            "rag_04_correct_abstention_not_mentioned": [("未", -0.4), ("提及", -1.8)],
            # High-confidence hallucination failure (dict format)
            "rag_11_missed_abstention_hallucinated_answer": {
                "mean_logprob": -0.05,
                "min_logprob": -0.10,
            },
            # Overconfident title failure (float list format)
            "title_03_zh_over_20_chars": [-0.04, -0.06, -0.05],
            # Confident valid title
            "title_01_valid_zh": [("能源", -0.05), ("管理法", -0.08)],
        }
        res = score_with_logprobs(items, logprobs)
        assert res["n"] == 24
        assert res["elapsed_s"] < ZERO_LLM_MAX_RUNTIME_S
        by_id = {r["id"]: r for r in res["rows"]}

        assert by_id["rag_04_correct_abstention_not_mentioned"]["calibration_note"] == "calibrated_low_conf_abstention"
        assert by_id["rag_11_missed_abstention_hallucinated_answer"]["calibration_note"] == "overconfident_rag_failure"
        assert by_id["title_03_zh_over_20_chars"]["calibration_note"] == "overconfident_title_failure"
        assert (
            by_id["title_03_zh_over_20_chars"]["calibrated_score"]
            < by_id["title_03_zh_over_20_chars"]["score"]
        )
        assert by_id["title_01_valid_zh"]["calibrated_score"] == 1.0
