#!/usr/bin/env python3
"""Issue #11 tests: language router, prompt routing, gate checks, manifest disjointness, AMI adapter. CPU only, stdlib only.

  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v eval/v6_multilingual/test_multilingual_gate.py     (from the repo root)
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v test_multilingual_gate                              (from this directory)
Tests that need data outside the repo (release prompt bundle, AIW data root) skip when it is absent.
"""
import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ami_adapter as AA  # noqa: E402
import build_manifest as BM  # noqa: E402
import eval_multilingual_gate as G  # noqa: E402
import gen_script_tables  # noqa: E402
import lang_router as LR  # noqa: E402
import _zh_script_tables as T  # noqa: E402

MANIFEST = os.path.join(HERE, "manifest_multilingual_ref.json")
BUNDLE = os.environ.get("PRIME6_PROMPTS", "/home/luigi/.cache/v6release/p35/prompts")
DATA_ROOT = BM.DEFAULT_ROOT

EN_TX = (
    "[0:03] S1: Okay so let's start with the budget for the third quarter and see where we are.\n"
    "[0:15] S2: We overspent on hardware mostly because the supplier changed the price twice.\n"
    "[0:41] S1: Right, and the remote team asked whether we can postpone the purchase of new laptops.\n"
    "[1:20] S3: I think we can, but the review board needs the numbers before Friday.\n"
)
ZH_TW_TX = (
    "[0:03] S1: 好，那我們先來看第三季的預算，看看目前執行到哪裡。\n"
    "[0:15] S2: 硬體超支比較多，主要是因為供應商兩次調整價格。\n"
    "[0:41] S1: 對，遠端團隊也問說可不可以延後採購新的筆電。\n"
    "[1:20] S3: 我覺得可以，但是審查委員會週五前需要看到數字。\n"
)
ZH_CN_TX = (
    "[0:03] S1: 好，那我们先来看第三季度的预算，看看目前执行到哪里。\n"
    "[0:15] S2: 硬件超支比较多，主要是因为供应商两次调整价格。\n"
    "[0:41] S1: 对，远程团队也问说可不可以延后采购新的笔记本电脑。\n"
    "[1:20] S3: 我觉得可以，但是审查委员会周五前需要看到数字。\n"
)
# Taiwanese tech meeting: Traditional prose full of English acronyms / product names
CODE_SWITCH_TX = (
    "[0:05] S1: 我們這週的 sprint review 先看 API gateway 的 latency，P99 還是太高。\n"
    "[0:30] S2: 對，我覺得是 Kubernetes 的 HPA 設定有問題，pod 一直 scale up 又 scale down。\n"
    "[1:02] S1: OK，那 GPU 這邊呢？CUDA 版本跟 PyTorch 2.3 有沒有 mismatch？\n"
    "[1:40] S3: 有，我已經開了 PR，merge 之後 CI 會自動跑 benchmark。\n"
)
EN_WITH_CJK_NAMES = (
    "[0:03] 王小明: Okay so let's start with the budget for the third quarter and see where we are.\n"
    "[0:15] 李美玲: We overspent on hardware mostly because the supplier changed the price twice.\n"
    "[0:41] 王小明: Right, and 陳大文 asked whether we can postpone the purchase of new laptops.\n"
    "[1:20] S3: I think we can, but the review board needs the numbers before Friday.\n"
)

ZH_SUMMARY = (
    "## 預算討論\n團隊先檢視了第三季的預算分配與超支原因。[0:30]大家同意先凍結新增採購。[1:10]\n"
    "## 人事安排\n新進工程師將在下週報到並由資深同事帶領。[5:20]主管提醒要先完成設備申請。[6:00]\n"
    "## 風險\n供應商延遲交貨可能影響出貨日期與驗收。[7:00]\n"
)
ZH_CN_SUMMARY = (
    "## 预算讨论\n团队先检视了第三季度的预算分配与超支原因。[0:30]大家同意先冻结新增采购。[1:10]\n"
    "## 人事安排\n新进工程师将在下周报到并由资深同事带领。[5:20]主管提醒要先完成设备申请。[6:00]\n"
    "## 风险\n供应商延迟交货可能影响出货日期与验收。[7:00]\n"
)
EN_SUMMARY = (
    "## Budget\nThe team reviewed the third quarter budget and the causes of the overrun. [0:30] Everyone agreed to freeze new purchases. [1:10]\n"
    "## Staffing\nA new engineer will join next week and be mentored by a senior colleague. [5:20] The manager asked everyone to finish the equipment request. [6:00]\n"
    "## Risks\nSupplier delays could affect shipping dates and acceptance testing. [7:00]\n"
)


def _jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _w(p, s):
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)


class RouterTests(unittest.TestCase):
    def test_pure_languages(self):
        self.assertEqual(LR.classify(EN_TX), "en")
        self.assertEqual(LR.classify(ZH_TW_TX), "zh-TW")
        self.assertEqual(LR.classify(ZH_CN_TX), "zh-CN")

    def test_code_switched_taiwanese_tech_meeting_is_zh_tw(self):
        r = LR.detect(CODE_SWITCH_TX)
        self.assertEqual(r.lang, "zh-TW", r)
        self.assertGreater(r.en_words, 0)

    def test_english_with_cjk_speaker_names_is_en(self):
        r = LR.detect(EN_WITH_CJK_NAMES)
        self.assertEqual(r.lang, "en", r)
        self.assertGreater(r.cjk, 0)          # the names are counted, they just do not win

    def test_speaker_and_timestamp_tags_are_stripped(self):
        tagged = "[1:02:03] 講者 3: hello\n[0:05] S12: world\n[12:34] SPK1: ok"
        stripped = LR.strip_markup(tagged)
        self.assertNotIn("講者", stripped)
        self.assertNotRegex(stripped, r"\d:\d\d")
        self.assertNotIn("S12", stripped)
        # Chinese speaker labels must not tip an English meeting into zh
        many = "\n".join(f"[0:{i:02d}] 講者 {i % 4 + 1}: we should ship the release on Friday after the review" for i in range(40))
        self.assertEqual(LR.classify(many), "en")
        # and tags of an English meeting do not count as words
        self.assertEqual(LR.count_units("[0:01] S1: \n[0:02] S2: ")[:2], (0, 0))

    def test_acronyms_and_numbers_do_not_count_as_english(self):
        cjk, words, _, _ = LR.count_units("我們用 GPU 跑 CUDA 12.4 和 USB-C，H100 也可以 100%")
        self.assertEqual(words, 0)
        self.assertGreater(cjk, 5)

    def test_urls_are_ignored(self):
        self.assertEqual(LR.count_units("https://example.com/some/long/path?q=1 www.example.org a@b.com")[:2], (0, 0))

    def test_short_or_empty_defaults_to_zh_tw(self):
        for tx in ("", "[0:01] S1: ok", "好"):
            r = LR.detect(tx)
            self.assertEqual(r.lang, "zh-TW")
            self.assertEqual(r.reason, "min_evidence")

    def test_tie_between_scripts_is_zh_tw(self):
        # only characters valid in both scripts -> no discriminative evidence -> zh-TW
        self.assertEqual(LR.classify("著於后台里面干么" * 6), "zh-TW")

    def test_taiwan_traditional_high_frequency_chars_are_not_simplified_only(self):
        for c in "家出合同向回真表面台只吃群才":
            self.assertNotIn(c, T.SIMP_ONLY, c)
        for s in ("本季營收表現非常亮眼，出貨量同比去年大幅提升三成，各位同仁辛苦了，希望大家保持合作精神。",
                  "真的是太好了，大家都很同意這次推出的新制度，下周一正式上線，請各位同事多留意相關表格與封面。",
                  "大家早安，今天早上我們出門去台中參加公司年度合作提案，下午四點回家休息。"):
            r = LR.detect(s)
            self.assertEqual(r.lang, "zh-TW", r)
            self.assertEqual(r.simp_hits, 0, r)
            self.assertGreater(r.trad_hits, 0, r)
            self.assertEqual(r.reason, "zh_traditional_or_tie")

    def test_chinese_lines_with_latin_labels_are_not_english(self):
        for line in ("[0:05] Speaker 2: 我們討論進度", "[0:05] Alex Chen: 好", "[0:05] https://example.com/very/long/english/path 看一下",
                     "[0:05] [Music] [Applause] 好"):
            one = LR.count_units(line)
            self.assertEqual(one[1], 0, (line, one))                      # no English word from the label / URL / annotation
            for tx in (line, (line + "\n") * 8):
                r = LR.detect(tx)
                self.assertNotEqual(r.lang, "en", (line, r))
                self.assertEqual(r.lang, "zh-TW", (line, r))
        # a named speaker is stripped only after a timestamp, and real English speech is still counted
        self.assertEqual(LR.classify("[0:05] Dr. Lee: We should ship the release on Friday after the review\n" * 3), "en")
        self.assertEqual(LR.classify("[0:05] [Music] We should ship the release on Friday after the review\n" * 3), "en")

    def test_at_most_one_speaker_label_is_stripped_per_line(self):
        # "S1:" is the label; the capitalised "Budget Review Plan:" inside the speech is English content, not a second label
        self.assertEqual(LR.strip_markup("[0:05] S1: Budget Review Plan: 好的"), "Budget Review Plan: 好的")
        self.assertEqual(LR.count_units("[0:05] S1: Budget Review Plan: 好的")[1], 3)
        self.assertEqual(LR.strip_markup("[0:05] Speaker 2: Action Items: 好"), "Action Items: 好")
        self.assertEqual(LR.strip_markup("[0:05] Alex Chen: 好"), "好")                 # a named speaker alone is still a label
        self.assertEqual(LR.strip_markup("[0:05] Alex Chen: Next Steps: 好"), "Next Steps: 好")
        self.assertEqual(LR.strip_markup("[0:05] S1: 好"), "好")

    def test_timestamps_with_three_digit_minutes(self):
        self.assertEqual(LR.strip_markup("[100:00] S1: 好 [101:30] 嗎").split(), ["好", "嗎"])
        self.assertEqual(LR.strip_markup("[100:00] Alex Chen: 好"), "好")
        self.assertEqual(AA.fmt_ts(6000), "[100:00]")
        self.assertEqual(BM.duration_s("[99:59] a\n" + AA.fmt_ts(6125) + " b\n"), 6125)
        m = G.ANCHOR.fullmatch("[100:00]")
        self.assertIsNotNone(m); self.assertEqual(G.secs(m), 6000)
        self.assertTrue(G.check_anchors(ZH_SUMMARY.replace("[7:00]", "[100:00]"), 7000)["pass"])
        self.assertFalse(G.check_anchors(ZH_SUMMARY.replace("[7:00]", "[100:60]"), 7000)["pass"])
        self.assertFalse(G.check_anchors(ZH_SUMMARY.replace("[7:00]", "[100:00]"), 600)["pass"])   # beyond a 10-minute meeting

    def test_deterministic_and_pure(self):
        a = LR.detect(CODE_SWITCH_TX)
        self.assertEqual(a, LR.detect(CODE_SWITCH_TX))

    def test_opencc_conversion_flips_the_route(self):
        try:
            from opencc import OpenCC
        except ImportError:
            self.skipTest("opencc not installed")
        conv = OpenCC("t2s").convert(ZH_TW_TX)
        self.assertEqual(LR.classify(conv), "zh-CN")

    def test_script_tables_rederive_from_stdlib_codecs(self):
        simp, trad = gen_script_tables.derive()
        self.assertEqual(simp, T.SIMP_ONLY)
        self.assertEqual(trad, T.TRAD_ONLY)
        self.assertFalse(set(T.SIMP_ONLY) & set(T.TRAD_ONLY))
        for c in "著於后台里面干么":
            self.assertNotIn(c, T.SIMP_ONLY + T.TRAD_ONLY)

    def test_script_stats(self):
        s = LR.script_stats("这个会议很重要")
        self.assertGreater(s["simp_only"], 3)
        self.assertEqual(s["trad_only"], 0)
        t = LR.script_stats("這個會議很重要")
        self.assertGreater(t["trad_only"], 3)
        self.assertEqual(t["simp_only"], 0)


class PromptTests(unittest.TestCase):
    def test_every_language_has_prompt_title_plan_guard_grammar(self):
        for lang in LR.LANGS:
            for table in (LR.PROMPTS, LR.TITLE_PROMPTS, LR.PLAN_LABEL, LR.TITLE_GRAMMAR, LR.TITLE_LIMITS, LR.TITLE_SOFT_MAX, LR.META_GUARD):
                self.assertIn(lang, table)
            re.compile(LR.META_GUARD[lang])

    def test_rendering_places_transcript_and_outline(self):
        for lang, tx in (("en", EN_TX), ("zh-TW", ZH_TW_TX), ("zh-CN", ZH_CN_TX)):
            p = LR.summary_prompt(lang, tx)
            self.assertNotIn("{tx}", p)
            self.assertTrue(p.endswith(tx))
            self.assertEqual(p.count(tx), 1)
            t = LR.title_prompt(lang, "- A: x")
            self.assertNotIn("{outline}", t)
            self.assertTrue(t.endswith("- A: x"))

    def test_prompt_language_matches_target(self):
        self.assertIn("English", LR.PROMPT_EN)
        self.assertIn("at most 4,500 characters (about 650 to 750 words) per part", LR.PROMPT_EN)
        self.assertNotIn("1500 to 1900", LR.PROMPT_EN)
        self.assertIn("1500 至 1900", LR.PROMPT_ZH_TW)
        self.assertIn("1500 至 1900", LR.PROMPT_ZH_CN)
        self.assertNotRegex(LR.PROMPT_EN.split("{tx}")[0], r"[\u4e00-\u9fff]{2}")
        self.assertEqual(LR.detect(LR.PROMPT_ZH_TW.replace("{tx}", "")).lang, "zh-TW")
        self.assertEqual(LR.detect(LR.PROMPT_ZH_CN.replace("{tx}", "")).lang, "zh-CN")
        self.assertIn("简体中文", LR.PROMPT_ZH_CN)
        self.assertIn("繁體中文", LR.PROMPT_ZH_TW)

    def test_prompts_carry_the_same_contract(self):
        # the numeric contract is identical in every language: 2000-char cap, 3-6 topics, anchors
        for lang, p in LR.PROMPTS.items():
            for needle in ("3", "6"):
                self.assertIn(needle, p, lang)
            self.assertRegex(p, r"\[(?:m:ss|分:秒)\]", lang)
            self.assertIn("{tx}", p)

    def test_unsupported_language_raises(self):
        with self.assertRaises(ValueError):
            LR.summary_prompt("fr", "x")
        with self.assertRaises(ValueError):
            LR.title_prompt("ja", "x")

    def test_route_bundle(self):
        r = LR.route(ZH_CN_TX)
        self.assertEqual(r["lang"], "zh-CN")
        self.assertIn("简体中文", r["summary_prompt"])
        self.assertEqual(r["title_limits"], LR.TITLE_LIMITS["zh-CN"])
        self.assertEqual(LR.route(EN_TX)["lang"], "en")

    @unittest.skipUnless(os.path.exists(os.path.join(BUNDLE, "summary_prompt.txt")), "Prime6 release prompt bundle not present")
    def test_zh_tw_is_release_prompt(self):
        def rd(n):
            with open(os.path.join(BUNDLE, n), encoding="utf-8") as f:
                return f.read().rstrip("\n")
        self.assertEqual(LR.PROMPT_ZH_TW, rd("summary_prompt.txt"))
        self.assertEqual(LR.TITLE_ZH_TW, rd("title_prompt.txt"))

    def test_split_plan_and_title_outline(self):
        raw = "# 計畫：預算（0:00–5:00）；人事（5:00–9:00）\n" + ZH_SUMMARY
        plan, body = LR.split_plan(raw)
        self.assertTrue(plan.startswith("# 計畫："))
        self.assertEqual(body, ZH_SUMMARY.strip("\n"))
        plan_en, body_en = LR.split_plan("# Plan: Budget (0:00-5:00); Staffing (5:00-9:00)\n" + EN_SUMMARY)
        self.assertTrue(plan_en.startswith("# Plan:"))
        self.assertNotIn("Plan:", body_en)
        self.assertIn("- 預算討論：團隊先檢視了第三季的預算分配與超支原因", LR.title_outline("zh-TW", ZH_SUMMARY))
        self.assertIn("- Budget: The team reviewed the third quarter budget", LR.title_outline("en", EN_SUMMARY))

    def test_first_sentence_never_splits_inside_numbers_versions_or_abbreviations(self):
        def en(sentence):
            return LR.title_outline("en", f"## Topic\n{sentence} [0:30] Second sentence follows. [0:40]\n")
        self.assertEqual(en("Q3 revenue grew 12.5% to $4.2M."), "- Topic: Q3 revenue grew 12.5% to $4.2M.")
        self.assertEqual(en("Prime6 v2.1 ships Friday."), "- Topic: Prime6 v2.1 ships Friday.")
        self.assertEqual(en("Dr. Lee presented the plan."), "- Topic: Dr. Lee presented the plan.")
        self.assertEqual(en("The U.S. office opens at 9 a.m. today, e.g. on Monday."), "- Topic: The U.S. office opens at 9 a.m. today, e.g. on Monday.")
        self.assertEqual(en("Acme Inc. and J. Smith signed."), "- Topic: Acme Inc. and J. Smith signed.")
        self.assertEqual(en("What changed?"), "- Topic: What changed?")
        self.assertEqual(en("Great news!"), "- Topic: Great news!")
        self.assertEqual(LR.first_sentence("Version 3.14 shipped. More.", "en"), "Version 3.14 shipped.")
        for text, first in (("大家同意！下一句。", "大家同意！"), ("為什麼延後？因為缺人。", "為什麼延後？"), ("版本 2.1 已發布。其他。[0:30]", "版本 2.1 已發布")):
            self.assertEqual(LR.first_sentence(text, "zh-TW"), first)
        self.assertEqual(LR.title_outline("zh-TW", "## 預算\n要不要延後？大家討論。[0:30]\n"), "- 預算：要不要延後？")
        self.assertEqual(LR.split_sentences("Done. [0:10] More text. [0:20]"), ["Done. [0:10]", "More text. [0:20]"])

    def test_clean_title(self):
        self.assertEqual(LR.clean_title("「預算 與 人事」\n第二行", "zh-TW"), "預算與人事")
        self.assertEqual(LR.clean_title('\n"Budget and staffing"\nmore', "en"), "Budget and staffing")


class GateTests(unittest.TestCase):
    def _ok(self, lang, prose, title):
        r = G.score_unit(lang, prose, title, duration_s=600)
        self.assertTrue(r["pass"], r["failed"] and {k: r["checks"][k] for k in r["failed"]})
        return r

    def test_clean_summaries_pass(self):
        self._ok("zh-TW", ZH_SUMMARY, "第三季預算與人事安排")
        self._ok("zh-CN", ZH_CN_SUMMARY, "第三季度预算与人事安排")
        self._ok("en", EN_SUMMARY, "Third quarter budget and staffing")

    def test_zh_cn_summary_in_traditional_script_fails_fidelity(self):
        r = G.score_unit("zh-CN", ZH_SUMMARY, "第三季度预算", duration_s=600)
        self.assertIn("language_fidelity", r["failed"])
        self.assertGreater(r["checks"]["language_fidelity"]["trad_leak_share"], 0.1)

    def test_zh_tw_summary_with_simplified_drift_fails(self):
        r = G.score_unit("zh-TW", ZH_CN_SUMMARY, "第三季預算", duration_s=600)
        self.assertIn("language_fidelity", r["failed"])

    def test_single_simplified_char_below_threshold_passes(self):
        text = ZH_CN_SUMMARY + "\n".join("## 補充\n" + "這是繁體中文的補充說明內容很長。[1:00]" * 3 for _ in range(1))
        self.assertLessEqual(G.check_language("zh-CN", text)["trad_leak_share"], 1)           # sanity: key exists
        drift = ZH_SUMMARY * 10 + "这"                                                           # 1 simplified-only char in a Traditional text
        self.assertTrue(G.check_language("zh-TW", drift)["pass"])
        self.assertFalse(G.check_language("zh-TW", ZH_SUMMARY * 10 + "这个会议" * 10)["pass"])

    def test_zh_tw_output_on_english_meeting_fails(self):
        # the Issue #11 defect: Prime6 emits zh-TW for an English transcript
        r = G.score_unit("en", ZH_SUMMARY, "第三季預算與人事安排", duration_s=600)
        self.assertIn("language_fidelity", r["failed"])
        self.assertIn("title", r["failed"])
        self.assertEqual(r["checks"]["language_fidelity"]["detected"], "zh-TW")

    def test_english_summary_allows_few_cjk_names_but_not_prose(self):
        self.assertTrue(G.check_language("en", EN_SUMMARY * 3 + " Meeting with 王小明 and 李美玲.")["pass"])
        mixed = EN_SUMMARY + "我們也討論了採購流程與人員安排，" * 6
        self.assertFalse(G.check_language("en", mixed)["pass"])

    def test_length_crit2_excludes_anchors(self):
        body = "字" * 1990 + "[12:34]" * 20
        self.assertTrue(G.check_length(body)["pass"])
        self.assertEqual(G.check_length(body)["chars"], 1990)
        self.assertFalse(G.check_length("字" * 2001)["pass"])
        self.assertTrue(G.check_length("字" * 2001, n_parts=2)["pass"])
        self.assertFalse(G.check_length("")["pass"])

    def test_length_cap_per_language(self):
        self.assertEqual(G.CAP_CHARS_PER_PART, {"zh-TW": 2000, "zh-CN": 2000, "en": 4500})
        en = "w" * 4500
        self.assertTrue(G.check_length(en, lang="en")["pass"])
        self.assertFalse(G.check_length(en + "w", lang="en")["pass"])
        self.assertTrue(G.check_length(en + "w", n_parts=2, lang="en")["pass"])
        self.assertFalse(G.check_length("字" * 2001, lang="zh-TW")["pass"])
        self.assertFalse(G.check_length("字" * 2001, lang="zh-CN")["pass"])
        self.assertTrue(G.check_length("字" * 2000, lang="zh-CN")["pass"])
        self.assertFalse(G.check_length(en, lang="zh-TW")["pass"])                         # the 4500 cap is English only
        self.assertFalse(G.check_length("字" * 2001)["pass"])                              # lang=None: legacy 2000 cap
        # anchors stay excluded for English too
        self.assertEqual(G.check_length("w" * 4400 + "[1:02:03]" * 30, lang="en")["chars"], 4400)
        # ML07G floor (informational): zh ceiling 1500, en ceiling 3375, both bounded by 0.07 x transcript chars
        self.assertEqual(G.check_length("字" * 10, tx_chars=100000, lang="zh-TW")["min_floor_chars"], 1500)
        self.assertEqual(G.check_length("w" * 10, tx_chars=100000, lang="en")["min_floor_chars"], 3375)
        self.assertAlmostEqual(G.check_length("w" * 10, tx_chars=10000, lang="en")["min_floor_chars"], 700)
        self.assertTrue(G.check_length("w" * 10, tx_chars=100000, lang="en")["below_floor"])

    def test_score_unit_uses_english_cap(self):
        long_en = EN_SUMMARY * 14                                                         # ~ 4900 chars; topics fail too, length is the point
        self.assertGreater(G.clen(long_en), 4500)
        self.assertIn("length", G.score_unit("en", long_en, "Budget and staffing", duration_s=600)["failed"])
        mid = EN_SUMMARY * 6                                                              # between 2000 and 4500 chars
        self.assertTrue(2000 < G.clen(mid) <= 4500, G.clen(mid))
        self.assertTrue(G.score_unit("en", mid, "Budget and staffing", duration_s=600)["checks"]["length"]["pass"])

    def test_topics_crit7_and_no_lists(self):
        mk = lambda n: "".join(f"## T{i}\n一個完整的句子描述了這個主題。[0:{i:02d}]\n" for i in range(n))
        self.assertFalse(G.check_topics(mk(2))["pass"])
        self.assertTrue(G.check_topics(mk(3))["pass"])
        self.assertTrue(G.check_topics(mk(6))["pass"])
        self.assertFalse(G.check_topics(mk(7))["pass"])
        self.assertTrue(G.check_topics(mk(12), n_parts=2)["pass"])
        self.assertFalse(G.check_topics(mk(4) + "- 待辦：寄出報告\n")["pass"])

    def test_anchor_validity(self):
        self.assertTrue(G.check_anchors(ZH_SUMMARY, 600)["pass"])
        self.assertFalse(G.check_anchors(ZH_SUMMARY, 300)["pass"])                         # [5:20] beyond a 5-min meeting
        bad_sec = ZH_SUMMARY.replace("[0:30]", "[0:75]")
        self.assertGreaterEqual(G.check_anchors(bad_sec, 600)["malformed"], 1)
        self.assertGreaterEqual(G.check_anchors(ZH_SUMMARY.replace("[1:10]", "[1:1]"), 600)["malformed"], 1)
        self.assertTrue(G.check_anchors(ZH_SUMMARY.replace("[7:00]", "[1:07:00]"), 5000)["pass"])
        none = re.sub(r"\[[\d:]+\]", "", ZH_SUMMARY)
        self.assertFalse(G.check_anchors(none, 600)["pass"])
        self.assertLess(G.check_anchors(ZH_SUMMARY.replace("[0:30]", "").replace("[1:10]", "").replace("[5:20]", ""), 600)["anchored_share"], 0.9)

    def test_sentences_do_not_split_inside_abbreviations_and_keep_short_anchored_tails(self):
        text = "The U.S. team and Dr. Lee met at 9 a.m. to review Acme Inc. plans, e.g. staffing. [0:40] The team agreed to proceed. [0:50]"
        self.assertEqual(len(G.sentences(text)), 2)
        self.assertEqual(len(G.sentences("Q3 revenue grew 12.5% to $4.2M. [0:10] Prime6 v2.1 ships on Friday. [0:20]")), 2)
        # an anchored fragment shorter than 8 characters is merged into the previous sentence, never dropped
        tails = "The committee reviewed the whole budget today. [0:40] Fine. [0:50]\n## T\n同意。[1:10]\nok\n"
        units = G.sentences(tails)
        self.assertEqual(re.findall(r"\[[\d:]+\]", " ".join(units)), ["[0:40]", "[0:50]", "[1:10]"])
        self.assertEqual(len(units), 2)                                                       # unanchored "ok" is dropped
        self.assertEqual(G.check_anchors("## T\nThe committee reviewed the whole budget today. [0:40] Fine. [0:50]", 600)["anchors"], 2)
        self.assertEqual(G.check_anchors("## T\nThe committee reviewed the whole budget today. [0:40] Fine. [0:50]", 600)["anchored_share"], 1.0)

    def test_sentence_splitter(self):
        s = G.sentences("The manager asked to finish soon, i.e. today. [6:00] Dr. Lee agreed with the plan. [7:00]")
        self.assertEqual(len(s), 2)
        self.assertTrue(all(x.endswith("]") for x in s))
        self.assertEqual(len(G.sentences(ZH_SUMMARY)), 5)

    def test_title_single_line_and_grammar(self):
        ok = G.check_title("第三季預算與人事安排", "zh-TW")
        self.assertTrue(ok["pass"])
        for bad in ("第三季預算\n人事安排", "", "「第三季預算」與人事", "第三季預算 # 人事", "預算[0:30]檢討", "三季",
                    "第" * 31, "計畫：第三季預算與人事", "標題：第三季預算與人事"):
            self.assertFalse(G.check_title(bad, "zh-TW")["pass"], repr(bad))
        self.assertTrue(G.check_title("Third quarter budget and staffing", "en")["pass"])
        self.assertTrue(G.check_title("Plan for the third quarter budget", "en")["pass"])    # "Plan" is a legitimate English word
        for bad in ("Budget\nand staffing", "Plan: budget and staffing", "Budget 與人事", "word " * 13, "Bud"):
            self.assertFalse(G.check_title(bad, "en")["pass"], repr(bad))
        self.assertTrue(G.check_title("第三季度预算与人事安排", "zh-CN")["pass"])
        self.assertFalse(G.check_title("第三季預算與人事安排", "zh-CN")["pass"])             # Traditional title for a zh-CN meeting
        self.assertFalse(G.check_title("第三季度预算与人事安排", "zh-TW")["pass"])

    def test_title_forbidden_set_is_shared_by_grammar_clean_title_and_check(self):
        for lang, grammar in LR.TITLE_GRAMMAR.items():
            for ch in ('\\n', '\\r', '#', '\\[', '\\]', '"', "“", "”", "「", "」"):
                self.assertIn(ch, grammar, (lang, ch))
        filler = {"en": "Budget and staffing review", "zh-TW": "第三季預算與人事", "zh-CN": "第三季度预算与人事"}
        for lang, base in filler.items():
            for ch in ('"', "“", "”", "「", "」", "#", "[", "]", "\r", "\n"):
                self.assertFalse(G.check_title(base + ch + base, lang)["pass"], (lang, repr(ch)))
            dirty = f'「“{base}”」\r\n*[x]#"second line'
            cleaned = LR.clean_title(dirty, lang)
            self.assertIsNone(LR.TITLE_FORBIDDEN_RE.search(cleaned), (lang, cleaned))
            self.assertTrue(cleaned.startswith(base.replace(" ", "")) or cleaned.startswith(base), (lang, cleaned))
        self.assertEqual(LR.clean_title("“Budget”\r\nmore", "en"), "Budget")

    def test_bleed(self):
        self.assertTrue(G.check_bleed(ZH_SUMMARY, "zh-TW")["pass"])
        self.assertFalse(G.check_bleed("# 計畫：預算（0:00–5:00）\n" + ZH_SUMMARY, "zh-TW")["pass"])
        self.assertFalse(G.check_bleed(ZH_SUMMARY + "備註：以上摘要字數符合要求。", "zh-TW")["pass"])
        self.assertFalse(G.check_bleed(ZH_CN_SUMMARY + "备注：以上摘要字数符合要求。", "zh-CN")["pass"])
        self.assertFalse(G.check_bleed(EN_SUMMARY + "\nNote: word count is within the limit.", "en")["pass"])
        self.assertFalse(G.check_bleed(EN_SUMMARY + "<turn|>", "en")["pass"])
        self.assertFalse(G.check_bleed("# Plan: A (0:00-1:00)\n" + EN_SUMMARY, "en")["pass"])
        self.assertFalse(G.check_bleed(ZH_SUMMARY + "逐字稿：", "zh-TW")["pass"])

    def test_aggregate_and_paired(self):
        good = G.score_unit("zh-TW", ZH_SUMMARY, "第三季預算與人事安排", duration_s=600); good["id"] = "a"
        bad = G.score_unit("zh-TW", ZH_CN_SUMMARY, "第三季預算", duration_s=600); bad["id"] = "b"
        agg = G.aggregate([good, bad])
        self.assertEqual(agg["zh-TW"]["pass"], 1)
        # a full three-language run (every language present) passes against itself; judge margins apply on top
        rows, man = self._full_run()
        twins = G.twin_pairs(man)
        res = G.paired(rows, rows, twins=twins)
        self.assertTrue(res["gate_pass"], res)
        ni = G.paired(rows, rows, {"contr_share_pts": 9.0}, {"contr_share_pts": 5.0}, twins=twins)
        self.assertFalse(ni["contradiction"]["ok"]); self.assertFalse(ni["gate_pass"])
        ni = G.paired(rows, rows, {"contr_share_pts": 7.9}, {"contr_share_pts": 5.0}, d3_new=0.60, d3_ref=0.62, twins=twins)
        self.assertTrue(ni["gate_pass"])
        self.assertFalse(G.paired(rows, rows, d3_new=0.58, d3_ref=0.62, twins=twins)["gate_pass"])
        regressed = [dict(r) for r in rows]
        regressed[0]["pass"] = False
        worse = G.paired(regressed, rows, twins=twins)
        self.assertFalse(worse["gate_pass"])
        self.assertEqual(worse["regressions"], [rows[0]["id"]])

    # ---- P1-4: the paired gate must never pass vacuously ------------------------------------------------------------------
    def _full_run(self, lengthen=None):
        """Rows of run_scores on the 17 manifest meetings with clean demo candidates (`lengthen` = ref_id whose prose is too long)."""
        man = _jl(MANIFEST)
        demo = {"zh-TW": (ZH_SUMMARY, "第三季預算與人事安排"), "zh-CN": (ZH_CN_SUMMARY, "第三季度预算与人事安排"), "en": (EN_SUMMARY, "Third quarter budget and staffing")}
        with tempfile.TemporaryDirectory() as d:
            for m in man["meetings"]:
                p, t = demo[m["lang"]]
                if m["ref_id"] == lengthen:
                    p = p + ("這是一個很長的補充句子用來超過長度上限。[7:00]" * 120 if m["lang"] != "en" else "This is a long filler sentence. [7:00] " * 150)
                G._jdump({"prose": p, "title": t}, os.path.join(d, m["ref_id"] + ".json"), ensure_ascii=False)
            rows = G.run_scores(man, d)
        return rows, man

    def test_paired_fails_on_missing_candidate_rows(self):
        rows, man = self._full_run()
        twins = G.twin_pairs(man)
        self.assertTrue(G.paired(rows, rows, twins=twins)["gate_pass"])
        dropped = [r for r in rows if r["id"] != "en_ami_is1009c"]
        res = G.paired(dropped, rows, twins=twins)
        self.assertEqual(res["missing_candidate_rows"], ["en_ami_is1009c"]); self.assertFalse(res["gate_pass"])
        flagged = [dict(r, missing=True, **{"pass": False}) if r["id"] == "en_ami_is1009c" else r for r in rows]
        self.assertFalse(G.paired(flagged, rows, twins=twins)["gate_pass"])
        self.assertFalse(G.paired([], rows, twins=twins)["gate_pass"])
        self.assertFalse(G.paired(rows + [dict(rows[0], id="zhtw_other")], rows, twins=twins)["gate_pass"])    # other meetings

    def test_paired_requires_all_languages(self):
        rows, man = self._full_run()
        for lang in ("en", "zh-TW", "zh-CN"):
            keep = [r for r in rows if r["lang"] != lang]
            res = G.paired(keep, keep, twins=[] if lang != "zh-CN" else G.twin_pairs(man))
            self.assertIn(lang, res["languages_missing"]); self.assertFalse(res["pass_rate_ok"]); self.assertFalse(res["gate_pass"])

    def test_paired_twin_rule_zh_cn_not_worse_than_zh_tw(self):
        rows, man = self._full_run(lengthen="zhcn_alimeeting_R1019_M4011")
        cn = next(r for r in rows if r["id"] == "zhcn_alimeeting_R1019_M4011")
        self.assertIn("length", cn["failed"])
        res = G.paired(rows, rows, twins=G.twin_pairs(man))                     # no regression vs itself, but the twin passes
        self.assertEqual(res["twin_check"]["worse_than_twin"], [{"zh-CN": cn["id"], "twin": "zhtw_alimeeting_R1019_M4011", "worse_on": ["length"]}])
        self.assertFalse(res["gate_pass"])
        derived = G.twin_pairs(None, rows)                                      # without a manifest: twins from the ids
        self.assertIn(("zhcn_alimeeting_R1019_M4011", "zhtw_alimeeting_R1019_M4011"), derived)
        self.assertFalse(G.paired(rows, rows)["gate_pass"])
        self.assertTrue(G.twin_check(rows, [("zhcn_unknown", "zhtw_unknown")])["missing"])
        self.assertFalse(G.twin_check(rows, [])["ok"])                          # no pairs at all is not a pass

    def test_paired_one_sided_judges_fail_and_require_judges(self):
        rows, man = self._full_run()
        twins = G.twin_pairs(man)
        self.assertFalse(G.paired(rows, rows, {"contr_share_pts": 1.0}, None, twins=twins)["gate_pass"])
        self.assertFalse(G.paired(rows, rows, d3_new=0.6, twins=twins)["gate_pass"])
        self.assertTrue(G.paired(rows, rows, twins=twins)["gate_pass"])
        self.assertFalse(G.paired(rows, rows, twins=twins, require_judges=True)["gate_pass"])

    def test_paired_cli_d3_flags(self):
        rows, man = self._full_run()
        with tempfile.TemporaryDirectory() as d:
            n, r, d3 = os.path.join(d, "new.json"), os.path.join(d, "ref.json"), os.path.join(d, "d3.json")
            G._jdump({"rows": rows}, n); G._jdump({"rows": rows}, r); G._jdump({"correct": 0.62}, d3)

            def run(*extra):
                old = sys.argv
                sys.argv = ["gate", "paired", "--new", n, "--ref", r, "--manifest", MANIFEST, *extra]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        G.main()
                except SystemExit as e:
                    return e.code
                finally:
                    sys.argv = old
            self.assertEqual(run(), 0)
            self.assertEqual(run("--d3-new", "0.60", "--d3-ref", "0.62"), 0)
            self.assertEqual(run("--d3-new", "0.50", "--d3-ref", d3), 1)                  # ref read from a qa_score_d3 OUT_JSON
            self.assertEqual(run("--d3-new", "0.60"), 1)                                   # one-sided
            self.assertEqual(run("--require-judges"), 1)

    def test_pack_hooks_and_run_scores(self):
        man = _jl(MANIFEST)
        with tempfile.TemporaryDirectory() as d:
            cand = os.path.join(d, "cand"); os.makedirs(cand)
            demo = {"zh-TW": (ZH_SUMMARY, "第三季預算與人事安排"), "zh-CN": (ZH_CN_SUMMARY, "第三季度预算与人事安排"), "en": (EN_SUMMARY, "Third quarter budget and staffing")}
            for m in man["meetings"]:
                p, t = demo[m["lang"]]
                G._jdump({"prose": "# 計畫：A（0:00–1:00）\n" + p if m["lang"] == "zh-TW" else p, "title": t}, os.path.join(cand, m["ref_id"] + ".json"), ensure_ascii=False)
            rows = G.run_scores(man, cand)
            self.assertEqual(len(rows), len(man["meetings"]))
            self.assertTrue(all(r["pass"] for r in rows if r["lang"] != "zh-TW"))
            self.assertTrue(all("bleed" in r["failed"] for r in rows if r["lang"] == "zh-TW"))   # plan line left in prose
            h = G.pack_hydrogen(man, cand, os.path.join(d, "h"))
            self.assertEqual(set(h), {"en", "zh-TW", "zh-CN"})
            rep = _jl(h["en"]["report"])
            self.assertTrue(all(set(r) == {"id", "sentence"} for r in rep["rows"]))
            self.assertEqual(h["en"]["meetings"], man["counts"]["en"])
            d3, todo = G.pack_d3(man, cand, os.path.join(d, "d3"))
            self.assertEqual({j["lang"] for j in d3["jobs"]}, {"en", "zh-TW", "zh-CN"})
            self.assertEqual(len(todo), len(man["meetings"]))                                      # no QA files yet
            one = _jl(os.path.join(d, "d3", "cand_zh-TW", man["meetings"][0]["ref_id"] + ".json")) if man["meetings"][0]["lang"] == "zh-TW" else None
            if one:
                self.assertNotIn("計畫", one["prose"])

    def test_opencc_length_changing_fallback_counts_repeated_characters(self):
        self.assertEqual(G._leaks_from_conversion("裡裡裡", "里里"), 3)            # multiset: every repeated Traditional char counts (a set said 1)
        self.assertEqual(G._leaks_from_conversion("裡面的人", "里面的人"), 1)       # same length: position-wise
        self.assertEqual(G._leaks_from_conversion("人人", "人人"), 0)

    def test_judge_stats(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.json")
            G._jdump({"rows": [{"sentence": "a" * 100, "verdict": "supported"}, {"sentence": "b" * 100, "verdict": "contradicted"},
                                {"sentence": "c" * 100, "verdict": "unsupported"}, {"sentence": "d" * 100, "verdict": "error"}]}, p)
            s = G.judge_stats(p)
            self.assertEqual(s["units"], 3)
            self.assertAlmostEqual(s["contr_share_pts"], 100 / 3)
            self.assertEqual(s["unparsed"], 1)


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _jl(MANIFEST)

    def test_enough_references_per_language(self):
        c = self.m["counts"]
        self.assertGreaterEqual(c["en"], 4)
        self.assertGreaterEqual(c["zh-CN"], 4)
        langs = [x["lang"] for x in self.m["meetings"]]
        self.assertEqual(langs.count("en"), c["en"])
        self.assertEqual(langs.count("zh-CN"), c["zh-CN"])
        self.assertEqual(langs.count("zh-TW"), c["zh-TW_control"])
        self.assertEqual(len(langs), c["meetings_total"])

    def test_unique_ids_and_twins(self):
        ids = [x["ref_id"] for x in self.m["meetings"]]
        self.assertEqual(len(ids), len(set(ids)))
        byid = {x["ref_id"]: x for x in self.m["meetings"]}
        for x in self.m["meetings"]:
            if x["lang"] == "zh-CN":
                tw = byid[x["twin"]]
                self.assertEqual(tw["lang"], "zh-TW")
                self.assertEqual(tw["source_id"], x["source_id"])

    def test_no_frozen_or_eval_or_ivod_ids(self):
        ex = self.m["exclusion"]
        self.assertEqual(ex["frozen_dirs_names_only"], ["v6test", "v8test"])
        self.assertEqual(ex["eval_split_regex"], BM.EVAL_SPLIT_RE.pattern)
        evalre = re.compile(ex["eval_split_regex"])
        for x in self.m["meetings"]:
            self.assertFalse(x["source_id"].startswith("ivod_"), x["source_id"])
            for sp in x.get("training_splits", []):
                self.assertIsNone(evalre.search(sp), f"{x['ref_id']} appears in eval/dev split {sp}")
        self.assertEqual(BM.verify_disjoint(self.m, set()), [])

    def test_a_leaked_eval_split_is_detected(self):
        for leak in ("split_v5test_a.json", "split_ali20.json", "split_msdev.json"):
            leaked = copy.deepcopy(self.m)
            leaked["meetings"][0]["training_splits"].append(leak)
            self.assertEqual(BM.verify_disjoint(leaked, set()), [leaked["meetings"][0]["ref_id"]], leak)
            evalre = re.compile(leaked["exclusion"]["eval_split_regex"])
            self.assertTrue(any(evalre.search(sp) for sp in leaked["meetings"][0]["training_splits"]))

    def test_router_agrees_with_manifest_language(self):
        for x in self.m["meetings"]:
            if x.get("router_lang"):
                self.assertEqual(x["router_lang"], x["lang"], x["ref_id"])

    def test_every_meeting_has_pinned_source(self):
        for x in self.m["meetings"]:
            if x.get("source_path"):
                self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", x["source_sha256"]))
                self.assertFalse(re.search(r"v6test|v8test", x["source_path"]))
            else:
                self.assertEqual(x["corpus"], "ami")

    def test_verify_disjoint_detects_overlap(self):
        self.assertEqual(BM.verify_disjoint(self.m, set()), [])
        victim = self.m["meetings"][0]["source_id"]
        self.assertTrue(BM.verify_disjoint(self.m, {victim}))
        fake = {"meetings": [{"ref_id": "x", "source_id": "ivod_123"}]}
        self.assertEqual(BM.verify_disjoint(fake, set()), ["x"])

    @unittest.skipUnless(os.path.isdir(os.path.join(DATA_ROOT, "alimeeting")), "AIW data root not present")
    def test_live_rebuild_matches_and_is_disjoint(self):
        manifest, excluded = BM.build(DATA_ROOT)
        self.assertEqual(BM.verify_disjoint(manifest, excluded), [])
        self.assertEqual([x["ref_id"] for x in manifest["meetings"]], [x["ref_id"] for x in self.m["meetings"]])
        self.assertEqual(manifest["exclusion"]["frozen_ids_sha256"], self.m["exclusion"]["frozen_ids_sha256"])


class AmiAdapterTests(unittest.TestCase):
    def test_xml_words_to_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            for spk, words in (("A", [("0.0", "0.4", "hello"), ("0.5", "0.9", "there"), ("75.0", "75.3", "bye")]), ("B", [("2.0", "2.5", "hi")])):
                ws = "".join(f'<w nite:id="x.{i}" starttime="{s}" endtime="{e}">{t}</w>' for i, (s, e, t) in enumerate(words))
                ws += '<w nite:id="p" punc="true" starttime="0.9" endtime="0.9">.</w>'
                _w(os.path.join(d, f"IS9999a.{spk}.words.xml"),
                   f'<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">{ws}</nite:root>')
            tx = AA.build("IS9999a", words_dir=d)
        lines = tx.strip().split("\n")
        self.assertEqual(lines, ["[0:00] S1: hello there", "[0:02] S2: hi", "[1:15] S1: bye"])
        self.assertEqual(LR.classify(tx * 5), "en")

    def test_words_glob_is_case_insensitive_and_ties_keep_source_order(self):
        with tempfile.TemporaryDirectory() as d:
            ws = '<w starttime="1.0" endtime="1.2">zebra</w><w starttime="1.0" endtime="1.2">apple</w><w starttime="1.3" endtime="1.5">mango</w>'
            _w(os.path.join(d, "IS9999A.A.words.xml"), f'<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">{ws}</nite:root>')
            for name in ("is9999a", "IS9999a", "Is9999A"):
                self.assertEqual(AA.build(name, words_dir=d), "[0:01] S1: zebra apple mango\n")   # not alphabetical: apple zebra mango
            with self.assertRaises(FileNotFoundError):
                AA.build("IS9999b", words_dir=d)
        rows = [(2.0, 2.1, "A", "b"), (2.0, 2.1, "A", "a"), (1.0, 1.1, "A", "z")]
        self.assertEqual(AA.turns(rows, gap=5.0)[0][2], "z b a")

    def test_segments_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "seg.jsonl")
            rows = [{"meeting_id": "ES2008c", "speaker_id": "FEE1", "begin_time": 3.2, "end_time": 5.0, "text": "okay  let's start"},
                    {"meeting_id": "ES2008c", "speaker_id": "MEE2", "begin_time": 70.0, "end_time": 72.0, "text": "sounds good"},
                    {"meeting_id": "OTHER", "speaker_id": "X", "begin_time": 1.0, "end_time": 2.0, "text": "ignored"}]
            _w(p, "\n".join(json.dumps(r) for r in rows))
            tx = AA.build("es2008c", segments=p)
            self.assertEqual(tx, "[0:03] S1: okay let's start\n[1:10] S2: sounds good\n")
            with self.assertRaises(FileNotFoundError):
                AA.build("NOPE", segments=p)

    def test_fmt_ts(self):
        self.assertEqual(AA.fmt_ts(0), "[0:00]")
        self.assertEqual(AA.fmt_ts(3599.9), "[59:59]")
        self.assertEqual(AA.fmt_ts(3600), "[60:00]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
