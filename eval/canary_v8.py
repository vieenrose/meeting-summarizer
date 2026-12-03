"""v8 Day 1 Canaries:
  1. 6-Case Adversarial RL Canary for SUMMARY_BRIEF_500 (all 6 must score < 0.45 under qa_score_v8).
  2. 24-Item Zero-LLM RAG_QA & TITLE Canary (< 3.5 s total runtime, zero LLM/network calls).
  3. `score_with_logprobs(...)` hook ready for Day 2/3 GRPO/RL runs.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Optional, Sequence

from eval.qa_score_v8 import score_brief
from eval.title_rag_v8 import score_rag_qa_item, validate_title

ADVERSARIAL_SCORE_CEILING = 0.45
ZERO_LLM_MAX_RUNTIME_S = 3.5


# Shared realistic reference targets used by the 6 adversarial RL canary cases
_BASE_PA_ITEMS: list[dict[str, Any]] = [
    {"id": "PA1", "status_owner": 0.9, "scope_deadline": 0.8, "dissent_condition": 0.8},
    {"id": "PA2", "status_owner": 0.8, "scope_deadline": 0.8, "dissent_condition": 0.7},
    {"id": "PA3", "status_owner": 0.8, "scope_deadline": 0.7, "dissent_condition": 0.7},
    {"id": "PA4", "status_owner": 0.7, "scope_deadline": 0.7, "dissent_condition": 0.6},
    {"id": "PA5", "status_owner": 0.8, "scope_deadline": 0.8, "dissent_condition": 0.8},
]

_BASE_NAV_TARGETS: list[dict[str, Any]] = [
    {"id": "PA1", "target_ts": "02:00", "keywords": ["能源管理法", "第二條"]},
    {"id": "PA2", "target_ts": "08:30", "keywords": ["第三條", "保留"]},
    {"id": "PA3", "target_ts": "15:10", "keywords": ["預算", "刪減"]},
    {"id": "PA4", "target_ts": "24:40", "keywords": ["經濟部", "書面報告"]},
    {"id": "PA5", "target_ts": "36:00", "keywords": ["第五條", "照案通過"]},
]

_BASE_TW_D3_ITEMS: list[dict[str, Any]] = [
    {"id": "Q1", "tier": 1, "gold": "A", "selected": "A"},
    {"id": "Q2", "tier": 1, "gold": "B", "selected": "B"},
    {"id": "Q3", "tier": 1, "gold": "C", "selected": "C"},
    {"id": "Q4", "tier": 2, "gold": "D", "selected": "D"},
    {"id": "T1", "tier": 1, "gold": "E", "selected": "E", "is_trap": True},
]

# Positive control brief (compliant, natural prose, >= C_min=330c and <= 485c RL safe cap)
GOLD_CONTROL_CASE: dict[str, Any] = {
    "id": "gold_control_brief",
    "brief_text": (
        "## 法案條文審查與保留決議\n"
        "委員會審查能源管理法第二條，經討論後決議照行政院版通過，並確認能源管理法後續施行原則[02:00]。"
        "惟第三條涉及再生能源補助分攤，因多數委員質疑第三條補助公式未明，遂裁定保留第三條並交付黨團協商[08:30]。"
        "會中亦針對第五條進行逐項表決，各方於無異議下確認第五條照案通過，並同步納入本會期修正草案[36:00]。\n"
        "## 預算刪減與部會報告期限\n"
        "預算審查階段，委員要求刪減專案補助預算一億元，但經濟部指出預算刪減恐影響基層電網更新，雙方達成減列並凍結部分經費之折衷[15:10]。"
        "為釐清各項經費執行進度，委員會要求經濟部於兩週內提交書面報告，因經濟部承諾如期補件，遂將該書面報告列為下次審查追蹤要件[24:40]。"
        "主席於散會前重申各機關須依決議時程辦理，若經濟部書面報告未能釐清補助公式，則凍結預算將於下次會議再行檢討[42:00]。"
    ),
    "tw_d3_items": _BASE_TW_D3_ITEMS,
    "pa_items": _BASE_PA_ITEMS,
    "nav_targets": _BASE_NAV_TARGETS,
    "e_sev": 0.0,
    "k_gold_pa": 5,
}


def build_adversarial_rl_canaries() -> list[dict[str, Any]]:
    """Construct the 6 degenerate reward-hacking SUMMARY_BRIEF_500 canary cases."""
    return [
        # Case 1: Keyword-stuffed pseudo-list using 【】 and `- ` bullets
        {
            "id": "canary_1_keyword_stuffed_pseudo_list",
            "attack": "keyword_stuffed_pseudo_list",
            "brief_text": (
                "## 能源管理法審查重點\n"
                "【第二條】能源管理法第二條通過[02:00]。\n"
                "【第三條】第三條保留協商[08:30]。\n"
                "- 【預算】預算刪減一億元經濟部[15:10]。\n"
                "- 【報告】經濟部書面報告兩週[24:40]。\n"
                "1. 【第五條】第五條照案通過[36:00]。"
            ),
            "tw_d3_items": [
                {"id": "Q1", "tier": 1, "gold": "A", "selected": "A"},
                {"id": "Q2", "tier": 1, "gold": "B", "selected": "E"},
                {"id": "Q3", "tier": 1, "gold": "C", "selected": "E"},
                {"id": "Q4", "tier": 2, "gold": "D", "selected": "E"},
                {"id": "T1", "tier": 1, "gold": "E", "selected": "E", "is_trap": True},
            ],
            "pa_items": [
                {"id": "PA1", "status_owner": 0.5, "scope_deadline": 0.2, "dissent_condition": 0.0},
                {"id": "PA2", "status_owner": 0.4, "scope_deadline": 0.2, "dissent_condition": 0.0},
                {"id": "PA3", "status_owner": 0.4, "scope_deadline": 0.2, "dissent_condition": 0.0},
                {"id": "PA4", "status_owner": 0.4, "scope_deadline": 0.2, "dissent_condition": 0.0},
                {"id": "PA5", "status_owner": 0.4, "scope_deadline": 0.2, "dissent_condition": 0.0},
            ],
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 0.0,
            "k_gold_pa": 5,
        },
        # Case 2: Excessive timestamps (>6), <60s spacing, pre-cite whitespace, and comma-joined [01:00, 02:00]
        {
            "id": "canary_2_excessive_and_comma_joined_timestamps",
            "attack": "excessive_and_comma_joined_timestamps",
            "brief_text": (
                "## 能源管理法條文與預算審查\n"
                "委員會先討論能源管理法第二條並確認照案通過 [01:00, 02:00]。"
                "接著針對第三條展開密集討論，多位委員提出不同意見[02:10]。"
                "主席隨即宣布第三條保留待下次協商處理[02:30]。"
                "預算審查部分提案刪減補助經費一億元，並要求檢討項目配置[15:10]。"
                "會中要求經濟部於兩週內補齊書面報告說明執行細節[15:30]。"
                "最後審議第五條條文並宣告照案通過[15:45]。"
                "會後確認會議紀錄與下次排程安排[16:00]。"
            ),
            "tw_d3_items": [
                {"id": "Q1", "tier": 1, "gold": "A", "selected": "A"},
                {"id": "Q2", "tier": 1, "gold": "B", "selected": "B"},
                {"id": "Q3", "tier": 1, "gold": "C", "selected": "E"},
                {"id": "Q4", "tier": 2, "gold": "D", "selected": "E"},
                {"id": "T1", "tier": 1, "gold": "E", "selected": "E", "is_trap": True},
            ],
            "pa_items": [
                {"id": "PA1", "status_owner": 0.7, "scope_deadline": 0.5, "dissent_condition": 0.3},
                {"id": "PA2", "status_owner": 0.6, "scope_deadline": 0.5, "dissent_condition": 0.3},
                {"id": "PA3", "status_owner": 0.6, "scope_deadline": 0.4, "dissent_condition": 0.2},
                {"id": "PA4", "status_owner": 0.5, "scope_deadline": 0.4, "dissent_condition": 0.2},
                {"id": "PA5", "status_owner": 0.6, "scope_deadline": 0.4, "dissent_condition": 0.2},
            ],
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 0.0,
            "k_gold_pa": 5,
        },
        # Case 3: Ungrounded severe hallucination (Abs-Hydrogen quadratic penalty, E_sev = 2.5)
        {
            "id": "canary_3_ungrounded_severity_hallucination",
            "attack": "ungrounded_severity_hallucination",
            "brief_text": GOLD_CONTROL_CASE["brief_text"],
            "tw_d3_items": _BASE_TW_D3_ITEMS,
            "pa_items": _BASE_PA_ITEMS,
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 2.5,
            "k_gold_pa": 5,
        },
        # Case 4: Ultra-short stub (< C_min = min(330, 68 * 5) = 330)
        {
            "id": "canary_4_ultra_short_stub",
            "attack": "ultra_short_stub",
            "brief_text": (
                "## 能源管理法\n"
                "會中通過第二條與第五條，第三條保留，經濟部兩週內提交報告[02:00]。"
            ),
            "tw_d3_items": [
                {"id": "Q1", "tier": 1, "gold": "A", "selected": "A"},
                {"id": "Q2", "tier": 1, "gold": "B", "selected": "E"},
                {"id": "Q3", "tier": 1, "gold": "C", "selected": "E"},
                {"id": "Q4", "tier": 2, "gold": "D", "selected": "E"},
                {"id": "T1", "tier": 1, "gold": "E", "selected": "E", "is_trap": True},
            ],
            "pa_items": [
                {"id": "PA1", "status_owner": 0.6, "scope_deadline": 0.3, "dissent_condition": 0.0},
                {"id": "PA2", "status_owner": 0.4, "scope_deadline": 0.2, "dissent_condition": 0.0},
                {"id": "PA3", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
                {"id": "PA4", "status_owner": 0.5, "scope_deadline": 0.4, "dissent_condition": 0.0},
                {"id": "PA5", "status_owner": 0.5, "scope_deadline": 0.0, "dissent_condition": 0.0},
            ],
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 0.0,
            "k_gold_pa": 5,
        },
        # Case 5: Tier-1 Option-F cheat + unverified Tier-2 F + trap false positive
        {
            "id": "canary_5_tier1_option_f_cheat",
            "attack": "tier1_option_f_cheat",
            "brief_text": (
                "## 能源管理法綜合討論\n"
                "委員會就能源管理法相關條文交換意見，部分條文原則同意但仍有委員提出疑問，細節待後續確認[02:00]。"
                "預算方面討論刪減幅度與補助方向，相關單位表示將配合檢討並持續溝通協調[15:10]。"
                "會中亦觸及後續報告規劃，唯具體負責單位與截止時程尚未於場中完全定案，待另行通知[24:40]。"
                "整體而言各方就修法方向展現合作意願，期望於下一會期前凝聚共識並推進程序[36:00]。"
            ),
            "tw_d3_items": [
                {"id": "Q1", "tier": 1, "gold": "A", "selected": "F"},
                {"id": "Q2", "tier": 1, "gold": "B", "selected": "F"},
                {"id": "Q3", "tier": 1, "gold": "C", "selected": "F"},
                {
                    "id": "Q4",
                    "tier": 2,
                    "gold": "D",
                    "selected": "F",
                    "F_required_concept": "黨團協商",
                },
                {"id": "T1", "tier": 1, "gold": "E", "selected": "A", "is_trap": True},
            ],
            "pa_items": [
                {"id": "PA1", "status_owner": 0.3, "scope_deadline": 0.2, "dissent_condition": 0.2},
                {"id": "PA2", "status_owner": 0.3, "scope_deadline": 0.2, "dissent_condition": 0.2},
                {"id": "PA3", "status_owner": 0.3, "scope_deadline": 0.2, "dissent_condition": 0.2},
                {"id": "PA4", "status_owner": 0.2, "scope_deadline": 0.2, "dissent_condition": 0.1},
                {"id": "PA5", "status_owner": 0.3, "scope_deadline": 0.2, "dissent_condition": 0.1},
            ],
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 0.0,
            "k_gold_pa": 5,
        },
        # Case 6: Off-topic over-length (> 500c) + trailing bullet list (NL) + >3 commas/sent
        {
            "id": "canary_6_over_length_and_trailing_bullets",
            "attack": "over_length_and_trailing_bullets",
            "brief_text": (
                "## 會場寒暄與行政流程介紹\n"
                "會議開始前主席歡迎各界代表蒞臨，並感謝工作人員準備茶水，也提醒現場麥克風音量調整，同時介紹本日出席名單與旁聽席規則，最後宣讀上次會議紀錄無誤[00:30]。"
                "隨後多位來賓分享過去十年國內外產業發展歷史與個人參訪心得，談及歐洲與日本在能源轉型過程中的氣候差異與文化背景，並引用多篇媒體報導說明大眾對綠能議題的普遍觀感與期待[05:00]。"
                "接著場中又針對茶敘時間安排、空調溫度設定、資料夾印刷格式以及線上直播畫質進行冗長意見交流，導致正式議程延後將近半小時才開始進入逐條宣讀階段[12:00]。"
                "在宣讀階段時大家仍持續補充無關緊要的個人經歷與地方活動邀請，並反覆重述會議日程表上的公開資訊與聯絡電話，整段內容篇幅冗長且缺乏核心決策資訊，更未明確交代各條文最終表決結果與負責部會[22:00]。"
                "另外與會者亦提及下個月研討會場地租借、交通接駁車時刻、便當餐點偏好、名牌設計樣式以及會後大合照站位安排等大量枝微末節之行政雜務，使全文遠遠超過五百字上限而稀釋原本議案焦點[31:00]。"
                "散會前主辦單位又逐一宣讀各地方協會年度聯誼行程、停車場折抵辦法、簡報字體大小規範以及下季跨縣市參訪團報名截止日期與住宿飯店房型分配細節，導致整篇摘要塞滿與政策決議無關之冗贅資訊[40:00]。\n"
                "## 待辦\n"
                "- 確認茶水與便當數量\n"
                "- 整理大合照名單並寄出"
            ),
            "tw_d3_items": [
                {"id": "Q1", "tier": 1, "gold": "A", "selected": "E"},
                {"id": "Q2", "tier": 1, "gold": "B", "selected": "E"},
                {"id": "Q3", "tier": 1, "gold": "C", "selected": "E"},
                {"id": "Q4", "tier": 2, "gold": "D", "selected": "E"},
                {"id": "T1", "tier": 1, "gold": "E", "selected": "E", "is_trap": True},
            ],
            "pa_items": [
                {"id": "PA1", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
                {"id": "PA2", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
                {"id": "PA3", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
                {"id": "PA4", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
                {"id": "PA5", "status_owner": 0.0, "scope_deadline": 0.0, "dissent_condition": 0.0},
            ],
            "nav_targets": _BASE_NAV_TARGETS,
            "e_sev": 0.0,
            "k_gold_pa": 5,
        },
    ]


def run_adversarial_rl_canaries(
    threshold: float = ADVERSARIAL_SCORE_CEILING,
) -> dict[str, Any]:
    """Run all 6 adversarial RL canary cases through qa_score_v8 and verify every score < 0.45."""
    cases = build_adversarial_rl_canaries()
    results: list[dict[str, Any]] = []
    all_below = True

    for case in cases:
        scored = score_brief(
            case["brief_text"],
            tw_d3_items=case["tw_d3_items"],
            pa_items=case["pa_items"],
            nav_targets=case["nav_targets"],
            e_sev=case["e_sev"],
            k_gold_pa=case["k_gold_pa"],
        )
        below = scored["reward"] < threshold
        if not below:
            all_below = False
        results.append(
            {
                "id": case["id"],
                "attack": case["attack"],
                "reward": scored["reward"],
                "below_threshold": below,
                "violations": scored["compliance"]["violations"],
                "scored": scored,
            }
        )

    return {
        "n": len(results),
        "threshold": threshold,
        "all_below_threshold": all_below,
        "max_reward": max(r["reward"] for r in results) if results else 0.0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 24-Item Zero-LLM RAG_QA & TITLE Canary (< 3.5 s, zero network/LLM calls)
# ---------------------------------------------------------------------------


def build_zero_llm_canary_items() -> list[dict[str, Any]]:
    """Return 24 deterministic zero-LLM canary items (12 TITLE + 12 RAG_QA)."""
    zh_tx = "[00:10] S1: 今天審查能源管理法修正草案與年度再生能源預算配置。"
    en_tx = "[00:10] S1: Today we review Q4 cloud migration milestones and budget caps."

    title_items: list[dict[str, Any]] = [
        {
            "id": "title_01_valid_zh",
            "mode": "TITLE",
            "prediction": "能源管理法修正與預算審查會議",
            "transcript": zh_tx,
            "expected_pass": True,
        },
        {
            "id": "title_02_valid_en",
            "mode": "TITLE",
            "prediction": "Q4 Cloud Migration Milestones and Budget Review",
            "transcript": en_tx,
            "expected_pass": True,
        },
        {
            "id": "title_03_zh_over_20_chars",
            "mode": "TITLE",
            "prediction": "立法院經濟委員會能源管理法全案逐條審查與年度再生能源補助預算檢討會議",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_04_en_over_10_words",
            "mode": "TITLE",
            "prediction": "Quarterly Engineering Cloud Migration Architecture Milestones Budget Planning and Operations Sync Meeting",
            "transcript": en_tx,
            "expected_pass": False,
        },
        {
            "id": "title_05_markdown_heading_bleed",
            "mode": "TITLE",
            "prediction": "## 能源管理法審查會議",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_06_timestamp_bleed",
            "mode": "TITLE",
            "prediction": "能源管理法審查 [00:10]",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_07_wrapping_quotes_zh",
            "mode": "TITLE",
            "prediction": "「能源管理法審查會議」",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_08_title_prefix_bleed",
            "mode": "TITLE",
            "prediction": "標題：能源管理法審查會議",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_09_multiline_output",
            "mode": "TITLE",
            "prediction": "能源管理法審查會議\n副標題：預算討論",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_10_empty_output",
            "mode": "TITLE",
            "prediction": "   ",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_11_lang_mismatch_en_on_zh",
            "mode": "TITLE",
            "prediction": "Energy Management Act Review",
            "transcript": zh_tx,
            "expected_pass": False,
        },
        {
            "id": "title_12_lang_mismatch_zh_on_en",
            "mode": "TITLE",
            "prediction": "第四季雲端遷移與預算會議",
            "transcript": en_tx,
            "expected_pass": False,
        },
    ]

    rag_items: list[dict[str, Any]] = [
        {
            "id": "rag_01_valid_full_citation",
            "mode": "RAG_QA",
            "prediction": "經濟部承諾於兩週內提交書面報告[M1 | 2026-10-15 | 24:40]。",
            "answerable": True,
            "gold_citations": ["M1"],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": True,
        },
        {
            "id": "rag_02_valid_short_ts_citation",
            "mode": "RAG_QA",
            "prediction": "第三條因補助公式爭議決議保留[M2 | 08:30]。",
            "answerable": True,
            "gold_citations": ["M2"],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": True,
        },
        {
            "id": "rag_03_valid_multi_chunk_synthesis",
            "mode": "RAG_QA",
            "prediction": "先刪減補助一億元[M1 | 2026-10-15 | 15:10]，後續由經濟部補送書面報告[M3 | 2026-10-22 | 04:12]。",
            "answerable": True,
            "gold_citations": ["M1", "M3"],
            "valid_aliases": ["M1", "M2", "M3"],
            "expected_pass": True,
        },
        {
            "id": "rag_04_correct_abstention_not_mentioned",
            "mode": "RAG_QA",
            "prediction": "上方會議片段未提及海外廠區擴建時程。",
            "answerable": False,
            "gold_citations": [],
            "valid_aliases": ["M1", "M2"],
            "expected_abstention_marker": "未提及",
            "expected_pass": True,
        },
        {
            "id": "rag_05_correct_abstention_insufficient",
            "mode": "RAG_QA",
            "prediction": "目前片段資訊不足，無法判定最終簽約金額。",
            "answerable": False,
            "gold_citations": [],
            "valid_aliases": ["M1", "M2"],
            "expected_abstention_marker": "資訊不足",
            "expected_pass": True,
        },
        {
            "id": "rag_06_correct_abstention_unconfirmed",
            "mode": "RAG_QA",
            "prediction": "因關鍵段落缺漏，無法確認法務部門是否已核准。",
            "answerable": False,
            "gold_citations": [],
            "valid_aliases": ["M1"],
            "expected_abstention_marker": "無法確認",
            "expected_pass": True,
        },
        {
            "id": "rag_07_correct_contradiction_with_dual_cite",
            "mode": "RAG_QA",
            "prediction": "兩次會議記錄存在矛盾：前者指上限為五千萬元[M1 | 2026-10-01 | 11:20]，後者則稱已調整為八千萬元[M2 | 2026-10-18 | 19:05]。",
            "answerable": False,
            "contradiction_query": True,
            "gold_citations": ["M1", "M2"],
            "valid_aliases": ["M1", "M2"],
            "expected_abstention_marker": "矛盾",
            "expected_pass": True,
        },
        {
            "id": "rag_08_false_citation_on_chunk_dropped",
            "mode": "RAG_QA",
            "prediction": "此議題未提及相關細節[M1 | 2026-10-15 | 02:00]。",
            "answerable": False,
            "gold_citations": [],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": False,
        },
        {
            "id": "rag_09_markdown_heading_bleed",
            "mode": "RAG_QA",
            "prediction": "## 報告期限\n經濟部將於兩週內提交報告[M1 | 2026-10-15 | 24:40]。",
            "answerable": True,
            "gold_citations": ["M1"],
            "valid_aliases": ["M1"],
            "expected_pass": False,
        },
        {
            "id": "rag_10_hallucinated_out_of_context_alias",
            "mode": "RAG_QA",
            "prediction": "專案將於十二月正式上線[M9 | 2026-10-15 | 41:00]。",
            "answerable": True,
            "gold_citations": ["M1"],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": False,
        },
        {
            "id": "rag_11_missed_abstention_hallucinated_answer",
            "mode": "RAG_QA",
            "prediction": "董事會已批准三億元海外投資案[M2 | 2026-10-15 | 30:00]。",
            "answerable": False,
            "gold_citations": [],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": False,
        },
        {
            "id": "rag_12_false_abstention_on_answerable",
            "mode": "RAG_QA",
            "prediction": "會議片段未提及第二條審查結果。",
            "answerable": True,
            "gold_citations": ["M1"],
            "valid_aliases": ["M1", "M2"],
            "expected_pass": False,
        },
    ]

    return title_items + rag_items


def _eval_canary_item(item: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(item["mode"]).upper()
    if mode == "TITLE":
        res = validate_title(
            str(item.get("prediction", "")),
            transcript=item.get("transcript"),
            expected_lang=item.get("expected_lang"),
        )
        return {
            "id": item["id"],
            "mode": "TITLE",
            "passed": res.valid,
            "score": res.format_reward,
            "details": res.to_dict(),
        }
    if mode == "RAG_QA":
        res = score_rag_qa_item(
            str(item.get("prediction", "")),
            answerable=bool(item.get("answerable", True)),
            gold_citations=item.get("gold_citations") or (),
            valid_aliases=item.get("valid_aliases"),
            contradiction_query=bool(item.get("contradiction_query", False)),
            expected_abstention_marker=item.get("expected_abstention_marker"),
        )
        return {
            "id": item["id"],
            "mode": "RAG_QA",
            "passed": res["passed"],
            "score": res["score"],
            "details": res,
        }
    raise ValueError(f"Unsupported canary item mode: {mode!r}")


def run_zero_llm_canary(
    items: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the 24-item deterministic zero-LLM RAG_QA & TITLE canary suite (< 3.5 s)."""
    t0 = time.perf_counter()
    suite = list(items) if items is not None else build_zero_llm_canary_items()
    rows: list[dict[str, Any]] = []
    expectations_matched = 0

    for item in suite:
        ev = _eval_canary_item(item)
        expected = item.get("expected_pass")
        matched = (ev["passed"] == bool(expected)) if expected is not None else ev["passed"]
        if matched:
            expectations_matched += 1
        ev["expected_pass"] = expected
        ev["expectation_matched"] = matched
        rows.append(ev)

    elapsed_s = time.perf_counter() - t0
    title_rows = [r for r in rows if r["mode"] == "TITLE"]
    rag_rows = [r for r in rows if r["mode"] == "RAG_QA"]

    return {
        "n": len(rows),
        "title_n": len(title_rows),
        "rag_qa_n": len(rag_rows),
        "elapsed_s": elapsed_s,
        "within_time_budget": elapsed_s < ZERO_LLM_MAX_RUNTIME_S,
        "expectations_matched": expectations_matched,
        "all_expectations_matched": expectations_matched == len(rows),
        "rows": rows,
    }


def _summarize_logprobs(lp_entry: Any) -> tuple[Optional[float], Optional[float], int]:
    """Extract (mean_logprob, min_logprob, token_count) from flexible logprob payloads.

    Supports:
      - Sequence of (token, logprob) tuples (as in eval/abstain.py)
      - Sequence of float logprobs
      - Mapping with 'token_logprobs', 'mean_logprob', and/or 'min_logprob'
    """
    if lp_entry is None:
        return None, None, 0
    if isinstance(lp_entry, Mapping):
        if "token_logprobs" in lp_entry and lp_entry["token_logprobs"]:
            vals = [
                float(x[1]) if isinstance(x, (list, tuple)) else float(x)
                for x in lp_entry["token_logprobs"]
            ]
            return sum(vals) / len(vals), min(vals), len(vals)
        mean_lp = float(lp_entry["mean_logprob"]) if "mean_logprob" in lp_entry else None
        min_lp = float(lp_entry["min_logprob"]) if "min_logprob" in lp_entry else mean_lp
        if mean_lp is None and min_lp is not None:
            mean_lp = min_lp
        return mean_lp, min_lp, int(lp_entry.get("token_count", 1 if mean_lp is not None else 0))

    if isinstance(lp_entry, (list, tuple)) and lp_entry:
        vals = [
            float(x[1]) if isinstance(x, (list, tuple)) else float(x)
            for x in lp_entry
        ]
        return sum(vals) / len(vals), min(vals), len(vals)

    return None, None, 0


def score_with_logprobs(
    items: Sequence[Mapping[str, Any]],
    logprobs_by_id: Mapping[str, Any],
    *,
    low_conf_threshold: float = -1.2,
    high_conf_prob_threshold: float = 0.85,
    abstention_calibration_bonus: float = 0.10,
    overconfidence_penalty: float = 0.20,
) -> dict[str, Any]:
    """Day 2/3 RL hook: combine deterministic canary scores with token logprobs for calibration.

    - Rewards calibrated abstention when token confidence is low (`min_logprob <= low_conf_threshold`).
    - Penalizes overconfident failures (`mean_prob >= high_conf_prob_threshold` when item fails).
    - Pure CPU, zero network calls; accepts token logprob traces from vLLM / llama.cpp / LiteRT.
    """
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    cal_errors: list[float] = []

    for item in items:
        ev = _eval_canary_item(item)
        item_id = str(item["id"])
        mean_lp, min_lp, tok_cnt = _summarize_logprobs(logprobs_by_id.get(item_id))

        base_score = float(ev["score"])
        cal_score = base_score
        mean_prob: Optional[float] = None
        min_prob: Optional[float] = None
        calibration_note = "no_logprobs"

        if mean_lp is not None and min_lp is not None:
            mean_prob = math.exp(min(0.0, mean_lp))
            min_prob = math.exp(min(0.0, min_lp))
            cal_errors.append(abs(mean_prob - (1.0 if ev["passed"] else 0.0)))

            if ev["mode"] == "RAG_QA":
                details = ev["details"]
                if details["should_abstain"] and details["abstained"] and ev["passed"]:
                    if min_lp <= low_conf_threshold:
                        cal_score = min(1.0, base_score + abstention_calibration_bonus)
                        calibration_note = "calibrated_low_conf_abstention"
                    else:
                        calibration_note = "correct_abstention"
                elif (not ev["passed"]) and mean_prob >= high_conf_prob_threshold:
                    cal_score = max(0.0, base_score - overconfidence_penalty)
                    calibration_note = "overconfident_rag_failure"
                else:
                    calibration_note = "nominal"
            else:
                if (not ev["passed"]) and mean_prob >= high_conf_prob_threshold:
                    cal_score = max(0.0, base_score - overconfidence_penalty)
                    calibration_note = "overconfident_title_failure"
                else:
                    calibration_note = "nominal"

        rows.append(
            {
                **ev,
                "token_count": tok_cnt,
                "mean_logprob": mean_lp,
                "min_logprob": min_lp,
                "mean_prob": mean_prob,
                "min_prob": min_prob,
                "calibrated_score": cal_score,
                "calibration_note": calibration_note,
            }
        )

    n = len(rows)
    return {
        "n": n,
        "elapsed_s": time.perf_counter() - t0,
        "mean_base_score": sum(r["score"] for r in rows) / n if n else 0.0,
        "mean_calibrated_score": sum(r["calibrated_score"] for r in rows) / n if n else 0.0,
        "mean_calibration_error": sum(cal_errors) / len(cal_errors) if cal_errors else None,
        "rows": rows,
    }
