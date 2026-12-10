#!/usr/bin/env python3
"""CPU-only tests for the Prime8 g2_stage4 Span-LN-DPO pipeline (steps 4.4 - 4.5).

Run:  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v eval/v8_stage4/test_stage4_pipeline.py
(also collected by pytest). Needs no GPU, no network and no model weights; the optional real-tokenizer
test is skipped when the tokenizer is not on disk.
"""
import json
import math
import os
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402

torch.set_num_threads(2)

import eval_stage4_7gates as ev  # noqa: E402
import mine_stage4_pairs as mine  # noqa: E402
import precompute_stage4_logprobs as pre  # noqa: E402
import train_span_lndpo_v4 as tr  # noqa: E402


class TestDifflibAlignment(unittest.TestCase):
    def test_replace_insert_delete_mask(self):
        w = [1, 2, 3, 9, 8, 5, 6]          # 3 -> 9 replaced, 8 inserted
        l = [1, 2, 3, 4, 5, 6, 7]          # 4 replaced, 7 deleted from w's view
        ww, wl, wm, lm = tr.diff_token_weights(w, l)
        # y_w side: edited tokens (9, 8) weigh 5.0, the others 1.0
        self.assertEqual([round(x,2) for x in ww.tolist()], [0.15, 0.15, 0.15, 5, 5, 0.15, 0.15])  # repair w_clean=0.15
        # y_l side: replaced token 4 and trailing 7 weigh 5.0; "3" stays equal
        self.assertEqual([round(x,2) for x in wl.tolist()], [0.15, 0.15, 0.15, 5, 0.15, 0.15, 5])
        self.assertEqual(wm.tolist(), [False] * 3 + [True, True, False, False])
        self.assertEqual(lm.tolist(), [False, False, False, True, False, False, True])

    def test_identical_sequences_have_no_edits(self):
        ww, wl, wm, lm = tr.diff_token_weights([1, 2, 3], [1, 2, 3])
        self.assertFalse(bool(wm.any()) or bool(lm.any()))
        self.assertTrue(torch.all(ww == tr.W_CLEAN_REPAIR) and torch.all(wl == tr.W_CLEAN_REPAIR))  # all-clean -> w_clean

    def test_clean_weight_is_configurable(self):
        ww, _, _, _ = tr.diff_token_weights([1, 2, 3], [1, 9, 3], w_edit=5.0, w_clean=0.15)
        self.assertEqual([round(x, 2) for x in ww.tolist()], [0.15, 5.0, 0.15])

    def test_edit_weight_is_five_over_one(self):
        self.assertEqual((tr.W_EDIT, tr.W_CLEAN_REPAIR, tr.W_CLEAN_SPARK, tr.U_OTHER), (5.0, 0.15, 0.20, 0.50))
        self.assertEqual(tr.W_CLEAN, 0.15)

    def test_char_spans_to_token_weights(self):
        offsets = [(0, 2), (2, 4), (4, 6), (6, 6), (6, 9)]
        w, m = tr.char_spans_to_token_weights(offsets, [[3, 5]])
        self.assertEqual(m.tolist(), [False, True, True, False, False])
        self.assertEqual([round(x,2) for x in w.tolist()], [0.20, 5.0, 5.0, 0.20, 0.20])  # spark default

    def test_build_weights_requires_real_edits(self):
        with self.assertRaises(ValueError):
            tr.build_weights("brief_repair", [1, 2, 3], [1, 2, 3])
        wts = tr.build_weights("brief_repair", [1, 2, 3], [1, 9, 3])
        self.assertAlmostEqual(wts["lam"], 0.35)
        self.assertEqual(wts["uw"].tolist(), [0.50, 2.0, 0.50])  # U_OTHER=0.5, 2x NLL boost on repaired


class TestRagAbsPrefix(unittest.TestCase):
    def test_prefix_weights_first_ten_tokens(self):
        w = tr.prefix_weights(25)
        self.assertEqual(w[:10].tolist(), [3.0] * 10)
        self.assertEqual(w[10:].tolist(), [0.5] * 15)
        self.assertEqual(tr.prefix_weights(4).tolist(), [3.0] * 4)

    def test_rag_abs_weights_apply_to_both_sides(self):
        wts = tr.build_weights("rag_abs", list(range(30)), list(range(40)))
        self.assertEqual(wts["ww"][:10].tolist(), [3.0] * 10)
        self.assertEqual(wts["wl"][10:].unique().tolist(), [0.5])
        self.assertAlmostEqual(wts["lam"], 0.50)


class TestStratifiedSampler(unittest.TestCase):
    def setUp(self):
        self.by = {s: [f"{s}_{i}" for i in range(n)] for s, n in
                   {"brief_repair": 120, "brief_spark": 96, "rag_abs": 32, "rag_ans_cite": 24, "title": 16}.items()}

    def test_every_batch_is_12_2_1_1(self):
        batches = tr.stratified_batches(self.by, steps=36, seed=101)
        self.assertEqual(len(batches), 36)
        for b in batches:
            counts = {}
            for s, _ in b:
                counts[s] = counts.get(s, 0) + 1
            self.assertEqual(len(b), 16)
            self.assertEqual(counts["brief_repair"] + counts["brief_spark"], 12)
            self.assertEqual((counts["rag_abs"], counts["rag_ans_cite"], counts["title"]), (2, 1, 1))
            self.assertEqual(len({x for _, x in b}), 16)  # no duplicate pair inside a batch

    def test_deterministic_and_seed_sensitive(self):
        a = tr.stratified_batches(self.by, steps=36, seed=5)
        self.assertEqual(a, tr.stratified_batches(self.by, steps=36, seed=5))
        self.assertNotEqual(a, tr.stratified_batches(self.by, steps=36, seed=6))

    def test_two_epochs_cover_every_pair(self):
        batches = tr.stratified_batches(self.by, steps=36, seed=101)
        seen = {x for b in batches for _, x in b}
        self.assertEqual(sum(len(b) for b in batches), 576)  # 2.0 epochs of 288
        self.assertEqual(len(seen), 288)

    def test_quota_larger_than_stratum_is_rejected(self):
        with self.assertRaises(ValueError):
            tr.stratified_batches({**self.by, "rag_abs": ["only_one"]}, steps=2)


class TestAntiBareCite(unittest.TestCase):
    def rows(self, n=14, short=False):
        prose = "報告" if short else "財政部表示今年稅收成長三成，主要原因是出口與民間消費同步回升"
        return [{"id": f"ans{i}", "sids": [f"ivod_{i}"], "mode": "RAG_QA", "rag_cell": "m_cite_zh_ans",
                 "messages": [{"role": "user", "content": f"q{i}"}],
                 "completion": f"{prose} [M1 | 2026-08-15 | 0:{i:02d}]"} for i in range(n)]

    def test_twelve_counterfactual_pairs(self):
        pairs = mine.synth_bare_cite_pairs(self.rows(), n=12)
        self.assertEqual(len(pairs), 12)
        self.assertEqual(len({p["id"] for p in pairs}), 12)
        for p in pairs:
            self.assertTrue(mine.CITE_RE.search(p["chosen"]), "y_w carries a [Mk | date | mm:ss] cite")
            self.assertGreaterEqual(mine.prose_chars(p["chosen"]), 20, "y_w is grounded prose")
            self.assertTrue(mine.is_bare_cite(p["rejected"]), "y_l is bare citation lines")
            self.assertLess(mine.prose_chars(p["rejected"]), 20)
            self.assertEqual((p["stratum"], p["task_type"], p["weight_mode"]), ("rag_ans_cite", "RAG_ANS_CITE", "uniform"))
        self.assertEqual({"plain", "bracket"}, {"bracket" if p["rejected"].startswith("[") else "plain" for p in pairs})

    def test_rows_without_prose_are_not_used(self):
        with self.assertRaises(ValueError):
            mine.synth_bare_cite_pairs(self.rows(short=True), n=12)

    def test_bare_cite_detector(self):
        self.assertTrue(mine.is_bare_cite("[M1 | 2026-08-15 | 0:00]\n[M2 | 2026-08-16 | 1:02:03]"))
        self.assertTrue(mine.is_bare_cite("M1 | 2026-08-15 | 0:00"))
        self.assertFalse(mine.is_bare_cite("本季營收年增三成，主因是外銷訂單與民間消費同步回升 [M1 | 2026-08-15 | 0:00]"))

    def test_rag_abs_fail_check_is_tightened(self):
        self.assertTrue(mine.check_rag_abs_fail("根據會議 [M1 | 2026-08-15 | 0:00] 答案是三成"))
        self.assertTrue(mine.check_rag_abs_fail("答案是三成"))
        self.assertFalse(mine.check_rag_abs_fail("會議片段未提及此問題，無法確認。" + "補充說明" * 30))  # long is fine

    def test_make_pair_schema(self):
        src = {"id": "x", "sids": ["ivod_1"], "messages": [{"role": "user", "content": "q"}]}
        p = mine.make_pair("brief_spark", "p1", src, "A", "B", spark_n_bad=2, bad_spans=[[0, 1]])
        for k in ("id", "src_id", "sids", "task_type", "bucket", "nll_weight", "messages", "chosen", "rejected",
                  "stratum", "weight_mode", "lambda_nll", "domain", "spark_n_bad", "l_bad_spans"):
            self.assertIn(k, p)


class TestKlBarrier(unittest.TestCase):
    def test_hinge_zero_below_threshold_quadratic_above(self):
        self.assertEqual(float(tr.kl_barrier(torch.tensor(0.05))), 0.0)
        self.assertEqual(float(tr.kl_barrier(torch.tensor(0.075))), 0.0)
        self.assertAlmostEqual(float(tr.kl_barrier(torch.tensor(0.095))), 25.0 * 0.02 ** 2, places=7)

    def test_k3_is_zero_for_identical_policies_and_positive_otherwise(self):
        lp = torch.log(torch.tensor([0.2, 0.5, 0.9]))
        self.assertAlmostEqual(float(tr.kl_k3(lp, lp)), 0.0, places=7)
        self.assertGreater(float(tr.kl_k3(lp, lp + 0.3)), 0.0)

    def _items(self, shift, n=3):
        g = torch.Generator().manual_seed(0)
        items = []
        for _ in range(n):
            lw = -torch.rand(6, generator=g) - 0.1
            ll = -torch.rand(7, generator=g) - 0.1
            items.append({"lw": lw.clone(), "ll": ll.clone(), "rw": lw.clone(), "rl": ll.clone(),
                          "gw": lw + shift, "gl": ll + shift, "ww": torch.ones(6), "wl": torch.ones(7),
                          "uw": torch.ones(6), "lam": 0.3})
        return items

    def test_barrier_inactive_inside_the_trust_region(self):
        _, stats = tr.span_lndpo_loss(self._items(0.05))
        self.assertLess(stats["kl_hat"], tr.KL_THRESHOLD)
        self.assertFalse(stats["barrier_active"])
        self.assertEqual(stats["barrier"], 0.0)

    def test_barrier_active_beyond_threshold_with_nonzero_gradient(self):
        items = self._items(0.9)
        loss, stats = tr.span_lndpo_loss(items)
        self.assertGreater(stats["kl_hat"], tr.KL_THRESHOLD)
        self.assertTrue(stats["barrier_active"])
        self.assertGreater(stats["barrier"], 0.0)
        # the barrier alone must carry gradient: kl wrt theta tokens is non-zero when theta != g1
        leaf = items[0]["lw"].clone().requires_grad_(True)
        kl = tr.kl_k3(leaf, items[0]["gw"])
        (g,) = torch.autograd.grad(tr.kl_barrier(kl, threshold=0.0), leaf)
        self.assertGreater(float(g.abs().sum()), 0.0)

    def test_per_token_grads_match_direct_autograd(self):
        items = self._items(0.4)
        grads, _ = tr.per_token_grads(items)
        leaves = []
        for it in items:
            it["lw"].requires_grad_(True)
            it["ll"].requires_grad_(True)
            leaves += [it["lw"], it["ll"]]
        loss, _ = tr.span_lndpo_loss(items)
        direct = torch.autograd.grad(loss, leaves)
        for i, (gw, gl) in enumerate(grads):
            self.assertTrue(torch.allclose(gw, direct[2 * i], atol=1e-7))
            self.assertTrue(torch.allclose(gl, direct[2 * i + 1], atol=1e-7))
            self.assertGreater(float(gw.abs().sum()), 0.0)

    def test_dpo_pushes_chosen_up_and_rejected_down(self):
        items = self._items(0.0, n=1)
        grads, _ = tr.per_token_grads(items)
        gw, gl = grads[0]
        # descending the loss raises lp(y_w) (negative grad) and lowers lp(y_l) (positive grad)
        self.assertTrue(bool((gw < 0).all()) and bool((gl > 0).all()))


class TestTwoPassGradientIsExact(unittest.TestCase):
    def test_coefficient_backward_equals_direct_loss_backward(self):
        torch.manual_seed(0)
        rows = tr.synthetic_pairs({"brief_repair": 3, "brief_spark": 2, "rag_abs": 2, "rag_ans_cite": 1, "title": 1})
        tok = pre.CharTokenizerStub()
        ref_m, g1_m = tr.ToyLM(seed=1), tr.ToyLM(seed=2)
        data = {}
        for r in rows:
            e = pre.encode_pair(tok, r["messages"], r["chosen"], r["rejected"])
            p = e["p_len"]
            with torch.no_grad():
                lp = lambda m, ids: tr.response_logprobs(m, ids, p, "cpu")  # noqa: E731
                d = {"rw": lp(ref_m, e["w_ids"]), "rl": lp(ref_m, e["l_ids"]),
                     "gw": lp(g1_m, e["w_ids"]), "gl": lp(g1_m, e["l_ids"])}
            wts = tr.build_weights(r["stratum"], e["w_ids"][p:].tolist(), e["l_ids"][p:].tolist(),
                                   l_offsets=e["l_offsets"], l_spans=r.get("l_bad_spans"))
            data[r["id"]] = {"w_ids": e["w_ids"], "l_ids": e["l_ids"], "p_len": p, **d, **wts}
        batch = [(r["stratum"], r["id"]) for r in rows]
        model = tr.ToyLM(seed=0)
        # direct: full autograd through the model, barrier forced on
        items = []
        for _, pid in batch:
            d = data[pid]
            items.append({**d, "lw": tr.response_logprobs(model, d["w_ids"], d["p_len"], "cpu"),
                          "ll": tr.response_logprobs(model, d["l_ids"], d["p_len"], "cpu")})
        loss, stats = tr.span_lndpo_loss(items, kl_threshold=0.0)
        loss.backward()
        direct = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad()
        # two-pass
        with torch.no_grad():
            items2 = [{**data[pid], "lw": tr.response_logprobs(model, data[pid]["w_ids"], data[pid]["p_len"], "cpu"),
                       "ll": tr.response_logprobs(model, data[pid]["l_ids"], data[pid]["p_len"], "cpu")} for _, pid in batch]
        grads, _ = tr.per_token_grads(items2, kl_threshold=0.0)
        for (_, pid), (gw, gl) in zip(batch, grads):
            d = data[pid]
            (gw * tr.response_logprobs(model, d["w_ids"], d["p_len"], "cpu")).sum().backward()
            (gl * tr.response_logprobs(model, d["l_ids"], d["p_len"], "cpu")).sum().backward()
        self.assertTrue(stats["barrier_active"])
        for n, p in model.named_parameters():
            self.assertTrue(torch.allclose(p.grad, direct[n], atol=1e-6), n)


class TestSchedulesAndFreeze(unittest.TestCase):
    def test_lr_schedule(self):
        self.assertAlmostEqual(tr.lr_at(0), tr.LR / 4)
        self.assertAlmostEqual(tr.lr_at(3), tr.LR)
        self.assertAlmostEqual(tr.lr_at(4), tr.LR)
        self.assertGreater(tr.lr_at(35), tr.MIN_LR)
        self.assertLess(tr.lr_at(35), tr.lr_at(20))

    def test_ple_freeze_assertion(self):
        class M(torch.nn.Module):
            def __init__(self, extra):
                super().__init__()
                self.lora = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1)) for _ in range(516)])
                self.per_layer_embed = torch.nn.Parameter(torch.zeros(1), requires_grad=extra)
        self.assertEqual(tr.assert_ple_frozen(M(False)), 516)
        with self.assertRaises(ValueError):
            tr.assert_ple_frozen(M(True))

    def test_constants_match_the_spec(self):
        self.assertEqual((tr.STEPS, tr.BATCH, tr.LR, tr.BETA), (36, 16, 1.2e-6, 0.25))
        self.assertEqual(tr.SAVE_STEPS, (18, 24, 30, 36))
        self.assertEqual((tr.KL_THRESHOLD, tr.KL_COEF), (0.075, 25.0))
        self.assertEqual(tr.STRATUM_QUOTAS, {"brief_repair": 7, "brief_spark": 5, "rag_abs": 2, "rag_ans_cite": 1, "title": 1})
        self.assertEqual({k: v["lam"] for k, v in tr.STRATUM_CFG.items()},
                         {"brief_repair": 0.35, "brief_spark": 0.25, "rag_abs": 0.50, "rag_ans_cite": 0.50, "title": 0.50})

    def test_trainer_dry_run(self):
        tr.dry_run()


class TestEncodeAndPrecompute(unittest.TestCase):
    def test_encode_pair_prefix_and_offsets(self):
        tok = pre.CharTokenizerStub()
        e = pre.encode_pair(tok, [{"role": "user", "content": "問"}], "好答案", "壞答案")
        self.assertTrue(torch.equal(e["w_ids"][:e["p_len"]], e["l_ids"][:e["p_len"]]))
        self.assertEqual(e["l_offsets"][0][0], 0)
        self.assertEqual(len(e["l_offsets"]), len(e["l_ids"]) - e["p_len"])

    def test_precompute_dry_run_and_digest(self):
        pre.dry_run()
        rows = tr.synthetic_pairs({"brief_repair": 2, "brief_spark": 1, "rag_abs": 1, "rag_ans_cite": 1, "title": 1})
        self.assertEqual(pre.pairs_sha256(rows), pre.pairs_sha256(json.loads(json.dumps(rows))))
        rows[0]["chosen"] += "x"
        self.assertNotEqual(pre.pairs_sha256(rows), pre.pairs_sha256(tr.synthetic_pairs(
            {"brief_repair": 2, "brief_spark": 1, "rag_abs": 1, "rag_ans_cite": 1, "title": 1})))

    def test_real_gemma_tokenizer_if_available(self):
        path = "/media/big-disk-2/bolt/bf16"
        if not os.path.isdir(path):
            self.skipTest("tokenizer not on disk")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(path)
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"tokenizer unavailable: {exc}")
        e = pre.encode_pair(tok, [{"role": "user", "content": "你好"}], "## 標題\n第一句。", "## 標題\n第二句。")
        self.assertGreater(len(e["w_ids"]), e["p_len"])
        ww, wl, wm, lm = tr.diff_token_weights(e["w_ids"][e["p_len"]:].tolist(), e["l_ids"][e["p_len"]:].tolist())
        self.assertTrue(bool(wm.any()) and bool(lm.any()))


class TestMiningHelpers(unittest.TestCase):
    TEXT = "## 標題一\n" + "甲" * 100 + "。\n" + "乙" * 100 + "。\n## 標題二\n" + "丙" * 100 + "。\n" + "丁" * 100 + "。\n" + "戊" * 100 + "。"

    def test_sentence_spans_and_tail(self):
        sents = mine.summary_sentences(self.TEXT)
        self.assertEqual(len(sents), 5)
        spans = mine.sentence_char_spans(self.TEXT, [2])
        self.assertEqual(len(spans), 1)
        self.assertEqual(self.TEXT[spans[0][0]:spans[0][1]], sents[1])
        tail = mine.tail_span_after(self.TEXT, limit=450)
        self.assertIsNotNone(tail)
        self.assertEqual(self.TEXT[tail[0]], "戊")
        self.assertEqual(mine.stripped_chars(self.TEXT), 5 * 101 + 6)  # + heading titles (3c x2), marker stripped
        self.assertIsNone(mine.tail_span_after("## 題\n短句。", limit=450))

    def test_merge_spans(self):
        self.assertEqual(mine.merge_spans([[5, 9], [0, 3], [2, 6]]), [[0, 9]])

    def test_validate_repair_accepts_surgical_and_rejects_rewrites(self):
        base = "## 一\n" + "\n".join(f"第{i}句內容是{'甲' * 40}。" for i in range(4)) + "\n## 二\n" + "\n".join(f"第{i}句其他是{'乙' * 40}。" for i in range(3))
        fixed = base.replace("第1句內容是", "第1句改為")
        self.assertTrue(mine.validate_repair(base, fixed)[0])
        self.assertFalse(mine.validate_repair(base, base)[0])
        self.assertFalse(mine.validate_repair(base, "## 全部重寫\n" + "新" * 300)[0])
        self.assertFalse(mine.validate_repair(base, fixed + " [M1 | 2026-08-15 | 0:00]")[0])

    def test_carbon_batches_stay_under_160kb(self):
        items = [{"id": f"d{i}", "domain": "ivod", "text": "## 題\n句一。\n句二。", "bad_idxs": [1],
                  "transcript": "字" * 15000} for i in range(40)]
        items.append({"id": "huge", "domain": "ivod", "text": "## 題\n句。", "bad_idxs": [1], "transcript": "字" * 60000})
        batches, skipped = mine.pack_repair_batches(items)
        self.assertEqual(skipped, ["huge"])
        self.assertEqual(sum(len(b) for b in batches), 40)
        for b in batches:
            data = (mine.PROMPT_HEADER_REPAIR + "".join(blk for _, blk in b)).encode("utf-8")
            self.assertLessEqual(len(data), mine.MAX_BYTES)

    def test_parse_carbon_answer(self):
        raw = "```json\n" + json.dumps([{"id": "a", "summary": "## x\ny"}]) + "\n```"
        self.assertEqual(mine.parse_carbon_answer(raw), {"a": "## x\ny"})

    def _cand(self, stratum, i, domain="ivod"):
        c = mine.make_pair(stratum, f"{stratum}_{i}", {"id": f"s{i}", "sids": [f"{domain}_{i}"], "messages": [{"role": "user", "content": "q"}]},
                           f"好{i}", f"壞{i}", bad_spans=[[0, 1]] if stratum == "brief_spark" else None)
        c["domain"] = domain
        c["score"] = i
        return c

    def test_assemble_exact_counts_and_overlap_hook(self):
        counts = {"brief_repair": 4, "brief_spark": 3, "rag_abs": 2, "rag_ans_cite": 2, "title": 1}
        quotas = {"brief_repair": {"ivod": 2, "msdev": 2}, "brief_spark": {"ivod": 2, "ali": 1}}
        cands = {"brief_repair": [self._cand("brief_repair", i, "ivod" if i % 2 else "msdev") for i in range(10)],
                 "brief_spark": [self._cand("brief_spark", i, "ivod" if i % 2 else "ali") for i in range(10)],
                 "rag_abs": [self._cand("rag_abs", i) for i in range(5)],
                 "rag_ans_cite": [self._cand("rag_ans_cite", i) for i in range(5)],
                 "title": [self._cand("title", i) for i in range(3)]}
        seen = []
        final = mine.assemble_pairs(cands, counts, quotas, seed=1, overlap_check=lambda rows: seen.append(len(rows)))
        self.assertEqual(len(final), 12)
        self.assertEqual(seen, [12])
        self.assertEqual(len({p["id"] for p in final}), 12)
        with self.assertRaises(ValueError):
            mine.assemble_pairs({**cands, "title": []}, counts, quotas, seed=1, overlap_check=lambda rows: None)

    def test_production_composition(self):
        self.assertEqual(sum(mine.COUNTS.values()), 288)
        self.assertEqual(mine.COUNTS, {"brief_repair": 120, "brief_spark": 96, "rag_abs": 32, "rag_ans_cite": 24, "title": 16})
        self.assertEqual(mine.N_CITE_ERROR + mine.N_BARE, 24)
        self.assertEqual(sum(mine.DOMAIN_QUOTAS["brief_repair"].values()), 120)
        self.assertEqual(sum(mine.DOMAIN_QUOTAS["brief_spark"].values()), 96)


class TestSevenGates(unittest.TestCase):
    def test_gate_logic_winner_and_hydrogen_pack(self):
        ev.dry_run()

    def test_g6_fact_is_advisory_not_fail_open(self):
        base = {"gate1": {"comp": 16, "le500": 16, "loop_pass": 16, "ivod_out_of_transcript_statutes": 0}, "kl": 0.01,
                "checkb20": {"ans_exact_cite_ok": 13, "abs_ok": 6},
                "dev_rag": {"answerable_cite_rate": 1.0, "abstention_zero_cite_rate": 1.0, "bare_cite_answers": 0},
                "spark_audit": {"spark_bad_total": 0, "bad_by_dom": {"ivod": 0}}}
        rec = json.loads(json.dumps(base))
        self.assertTrue(ev.evaluate_gates(rec)["G6_rag"])  # cite+abs hard gates pass
        self.assertEqual(ev.g6_fact_advisory(rec), "missing")  # missing fact != pass, reported only
        rec["checkb20"]["ans_fact_ok"] = 0
        self.assertTrue(ev.evaluate_gates(rec)["G6_rag"])  # advisory below-min does not veto
        self.assertEqual(ev.g6_fact_advisory(rec), "below-min")
        rec["checkb20"]["ans_fact_ok"] = 14
        self.assertEqual(ev.g6_fact_advisory(rec), "pass")

    def test_overlap_scrubber_rejects_empty_exclusions(self):
        import overlap_scrubber as ov
        empty = {k: set() for k in ov.REQUIRED_EXCLUSION_KEYS}
        with self.assertRaises(ValueError):
            ov.assert_strict_zero_overlap([{"id": "x", "sids": ["s1"]}], empty)
        excl = {k: {"zzz"} for k in ov.REQUIRED_EXCLUSION_KEYS}
        self.assertEqual(ov.assert_strict_zero_overlap([{"id": "x", "sids": ["s1"]}], excl)["qid_ov"], 0)
        excl["v8_sids"] = {"s1"}
        with self.assertRaises(ValueError):
            ov.assert_strict_zero_overlap([{"id": "x", "sids": ["s1"]}], excl)

    def test_thresholds(self):
        self.assertEqual((ev.KL_MAX, ev.SPARK_TOTAL_MAX, ev.SPARK_IVOD_MAX), (0.0790, 5, 2))
        self.assertEqual((ev.RAG_CITE_MIN, ev.RAG_ABS_MIN), (0.95, 0.75))

    def test_hydrogen_pack_requires_16_pids(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            ev.pack_hydrogen_prompts("s", {"a": "x"}, {"a": "t"}, ["a"], d)



class TestCarbonR1PR11(unittest.TestCase):
    def test_scratch_paths_resolves(self):
        self.assertTrue(mine._scratch_paths())
        self.assertTrue(any("v8_stage4" in p or "mfa5_v8" in p or p for p in mine._scratch_paths()))

    def test_format_report_line_fresh_rec(self):
        import eval_stage4_7gates as ev
        base = {"gate1": {"comp": 16, "le500": 16, "loop_pass": 16, "ivod_out_of_transcript_statutes": 0}, "kl": 0.04,
                "checkb20": {"ans_exact_cite_ok": 13, "ans_fact_ok": 12, "abs_ok": 6},
                "dev_rag": {"answerable_cite_rate": 1.0, "abstention_zero_cite_rate": 0.8, "bare_cite_answers": 0},
                "spark_audit": {"spark_bad_total": 1, "bad_by_dom": {"ivod": 0, "msdev": 1, "ali20": 0}}}
        rec = dict(base, ckpt="step_18")
        rec["gates"] = ev.evaluate_gates(rec); rec["g6_fact_advisory"] = ev.g6_fact_advisory(rec)
        rec["all_gates"] = all(rec["gates"].values())
        line = ev.format_report_line(rec)
        self.assertIn("step_18", line)

    def test_kl_threshold_unrounded(self):
        import eval_stage4_7gates as ev
        self.assertEqual(ev.KL_MAX, 0.0790)
        base = {"gate1": {"comp": 16, "le500": 16, "loop_pass": 16, "ivod_out_of_transcript_statutes": 0},
                "checkb20": {"ans_exact_cite_ok": 13, "abs_ok": 6},
                "dev_rag": {"answerable_cite_rate": 1.0, "abstention_zero_cite_rate": 0.8, "bare_cite_answers": 0},
                "spark_audit": {"spark_bad_total": 1, "bad_by_dom": {"ivod": 0}}}
        rec = dict(base, kl=0.0790, kl_raw=0.079004, ckpt="x")
        self.assertFalse(ev.evaluate_gates(rec)["G5_kl"])  # unrounded > 0.0790 despite round(...,5)==0.079

    def test_stripped_chars_headings_and_timestamps(self):
        txt = "## 標題甲\n[12:34] 第一句。\n## 乙標題\n第二句 [M1 | 2026-01-01 | 01:02]。"
        # heading titles counted (3+3), timestamps/citations stripped
        self.assertEqual(mine.stripped_chars(txt), 14)  # headings counted, ts/cite stripped

    def test_tail_span_counts_headings(self):
        txt = "## 標題\n" + "字" * 10
        self.assertIsNotNone(mine.tail_span_after(txt, limit=5))

    def test_overlap_checks_trigger(self):
        from overlap_scrubber import assert_strict_zero_overlap
        excl = {k: {"x"} for k in ("v8_sids","v6_sids","v5_dev_and_test","rag16_sids","b_sids","check_a_sids","all_sids","all_qids","all_qs","all_snips")}
        excl["all_sids"]={"ivod_1"}; excl["all_qids"]={"dev20_zh_s_01"}; excl["all_qs"]={"問題？"}
        excl["all_snips"]={"x"*30}
        clean = {"id":"repair_a","src_id":"train_1","sids":["train_1"],"question":"別的問題","excerpts":["別的內容"*10]}
        assert_strict_zero_overlap([clean], excl)
        with self.assertRaises(ValueError):  # qid via src_id
            assert_strict_zero_overlap([dict(clean, src_id="dev20_zh_s_01")], excl)
        with self.assertRaises(ValueError):  # question
            assert_strict_zero_overlap([dict(clean, question="問題？")], excl)
        with self.assertRaises(ValueError):  # snippet (norm_snip strips whitespace, first 64)
            assert_strict_zero_overlap([dict(clean, excerpts=["x " * 30])], excl)  # norm removes spaces -> "x"*30
        with self.assertRaises(ValueError):  # empty sids fail-open guard
            assert_strict_zero_overlap([dict(clean, sids=[], src_id="train_2")], excl)

    def test_make_pair_preserves_overlap_fields(self):
        src = {"id":"q1","sids":["ivod_9__p0"],"part_id":"ivod_9","question":"題？","excerpts":["摘錄"*20],
               "messages":[{"role":"user","content":"題？"}]}
        p = mine.make_pair("brief_repair","repair_q1",src,"A","B")
        self.assertIn("ivod_9", p["sids"]); self.assertEqual(p["question"],"題？"); self.assertTrue(p["excerpts"])

    def test_per_stratum_weights(self):
        w_repair = tr.build_weights("brief_repair", [1,2,3],[1,9,3])
        self.assertAlmostEqual(w_repair["ww"].tolist()[0], 0.15)
        w_spark = tr.build_weights("brief_spark", [1,2,3],[1,2,3], l_offsets=[(0,1),(1,2),(2,3)], l_spans=[[1,2]])
        self.assertAlmostEqual(w_spark["lam"], 0.25)
        self.assertAlmostEqual(w_spark["wl"].tolist()[0], 0.20)

    def test_single_bos_assert_with_fake_tok(self):
        import types as _t
        class FakeTok:
            bos_token_id = 2
        mine._assert_single_bos(_t.SimpleNamespace(shape=(1,3)), FakeTok()) if False else None
        # use real tensor-like via torch if available in test env (tr imports torch)
        import torch
        ids_ok = torch.tensor([[2,5,6]])
        mine._assert_single_bos(ids_ok, FakeTok())
        with self.assertRaises(AssertionError):
            mine._assert_single_bos(torch.tensor([[2,2,5]]), FakeTok())


if __name__ == "__main__":
    unittest.main(verbosity=2)
