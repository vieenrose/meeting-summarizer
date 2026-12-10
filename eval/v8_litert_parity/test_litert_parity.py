"""Prime8 LiteRT parity harness tests (unittest; pytest collects them too).

Unit tests (no model, CPU, seconds): vocab extraction, C-API upload, per-mode config / guard isolation, scorer edge
cases, server helpers, `--dry-run`. They need libmfa_parity.so (build_shim.sh) and skip cleanly without it.

Live smoke (bounded, 2 CPU threads, `nice`, port 8865, clean teardown): set PARITY_SMOKE=1 (default when the d4e .tflite and
the lib exist; PARITY_SMOKE=0 disables). Never touches ports 8831..8834, 8851, 8871.

  /home/luigi/.venvs/vllm/bin/python -m unittest -v eval/v8_litert_parity/test_litert_parity.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import types
import unittest
from ctypes import create_string_buffer, byref
import ctypes as C

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mfa_capi as M  # noqa: E402
import mfa_vocab as V  # noqa: E402
import parity_scoring as PS  # noqa: E402

LIB = os.environ.get("MFA_PARITY_LIB", M.DEFAULT_LIB)
TFLITE = os.path.expanduser("~/.cache/v8_day4e/model_split_lm_v8_d4e.tflite")
WCACHE = os.path.expanduser("~/.cache/v8_day4e/split8lm_v8_d4e.wcache")
WORK, TOK = "/media/big-disk-2/bolt/tmp/ltwork_sft5cC1", "/dev/shm/g0m_rco"
LITERT_DIR = "/home/luigi/.venvs/litertlm/lib/python3.12/site-packages/litert_lm"
PROD_PORTS = (8831, 8832, 8833, 8834, 8851, 8871)
HAVE_LIB = os.path.isfile(LIB)


# ----------------------------------------------------------------------------------------------- stubs
class _Added:
    def __init__(self, special): self.special = special


class StubTok:
    """Gemma-like SentencePiece stand-in: 0 <pad>(special) 1 <eos>(special) 2 '▁你' 3 '好' 4 '<0xE4>' 5 '<0x0A>' 6 '##' 7 '<0x41>'."""
    toks = ["<pad>", "<eos>", "▁你", "好", "<0xE4>", "<0x0A>", "##", "<0x41>"]
    added_tokens_decoder = {0: _Added(True), 1: _Added(True), 7: _Added(True)}  # 7 = byte-looking but special

    def __len__(self): return len(self.toks)
    def convert_ids_to_tokens(self, i): return self.toks[i]
    def decode(self, ids, skip_special_tokens=False): return "".join(self.toks[i].replace("▁", " ") for i in ids)


# ----------------------------------------------------------------------------------------------- vocab extraction
class TestVocabExtraction(unittest.TestCase):
    def test_flags_and_texts_follow_parity_readme(self):
        p, t, f = V.export_vocab(StubTok())
        self.assertEqual(f, [V.SPECIAL, V.SPECIAL, 0, 0, V.BYTE_FALLBACK, V.BYTE_FALLBACK, 0, V.SPECIAL])
        self.assertEqual(t[2], " 你".encode())                 # '▁' -> space
        self.assertEqual(t[4], b"\xe4")                        # byte fallback: the raw byte, not '<0xE4>'
        self.assertEqual(t[5], b"\n")
        self.assertEqual(t[7], b"<0x41>")                      # special wins over byte pattern (flags & 2 never set)
        self.assertEqual(p[3], "好".encode())

    def test_padding_to_engine_vocab_and_guard(self):
        p, t, f = V.export_vocab(StubTok(), vocab_size=12)
        self.assertEqual((len(p), len(t), len(f)), (12, 12, 12))
        self.assertEqual((p[-1], t[-1], f[-1]), (b"", b"", 0))
        with self.assertRaises(ValueError):
            V.export_vocab(StubTok(), vocab_size=4)

    def test_deterministic_fingerprint(self):
        a, b = V.export_vocab(StubTok()), V.export_vocab(StubTok())
        self.assertEqual(V.fingerprint(*a), V.fingerprint(*b))
        flipped = (a[0], a[1], [x ^ 1 for x in a[2]])
        self.assertNotEqual(V.fingerprint(*a), V.fingerprint(*flipped))

    @unittest.skipUnless(os.path.isdir(TOK), "Gemma-4 tokenizer dir not present")
    def test_real_gemma_tokenizer(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers missing")
        tok = AutoTokenizer.from_pretrained(TOK)
        p, t, f = V.export_vocab(tok)
        n_byte = sum(1 for x in f if x & V.BYTE_FALLBACK)
        n_spec = sum(1 for x in f if x & V.SPECIAL)
        self.assertEqual(n_byte, 256)
        self.assertEqual(n_spec, sum(1 for v in tok.added_tokens_decoder.values() if v.special))
        self.assertTrue(all(len(t[i]) == 1 for i in range(len(f)) if f[i] & V.BYTE_FALLBACK))
        self.assertEqual(V.fingerprint(p, t, f), V.fingerprint(*V.export_vocab(tok)))


# ----------------------------------------------------------------------------------------------- C API (no model)
@unittest.skipUnless(HAVE_LIB, "libmfa_parity.so not built (build_shim.sh)")
class TestCApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = M.Lib(LIB)

    def test_vocab_upload_roundtrip(self):
        p, t, f = V.export_vocab(StubTok())
        with M.VocabOnly(self.lib, p, t, f) as vt:
            for i in range(len(p)):
                info = vt.info(i)
                self.assertEqual(info["special"], bool(f[i] & 1), i)
                self.assertEqual(info["byte"], bool(f[i] & 2), i)
                self.assertEqual(info["text"], t[i], i)

    def test_upload_keeps_nul_and_invalid_utf8(self):
        with M.VocabOnly(self.lib, [b"a\x00b", b"\xff"], [b"a\x00b", b"\xff"], [0, 2]) as vt:
            self.assertEqual(vt.info(0)["text"], b"a\x00b")
            self.assertEqual(vt.info(1), {"special": False, "byte": True, "text": b"\xff"})

    def test_config_isolation_per_mode(self):
        b = self.lib.describe(M.MODE_BRIEF, True)
        self.assertEqual((b["v3_enabled"], b["brief_v3_breakers"], b["max_h2"], b["ramp_start"], b["ramp_end"],
                          b["hard_stop"], b["dup_ngram"], b["dry_mult_x1000"], b["dry_last_n"]),
                         (1, 1, 3, 446, 488, 496, 5, 800, 128))
        for mode in (M.MODE_TITLE, M.MODE_RAG):  # make_brief500_v3_config() must never leak into TITLE/RAG
            c = self.lib.describe(mode, True)
            self.assertEqual((c["v3_enabled"], c["brief_v3_breakers"], c["dry_mult_x1000"]), (0, 0, 0), M.MODE_NAMES[mode])
        legacy = self.lib.describe(M.MODE_BRIEF, False)
        self.assertEqual((legacy["v3_enabled"], legacy["brief_v3_breakers"]), (0, 0))
        self.assertEqual(self.lib.describe(M.MODE_TITLE)["title_max_tokens"], 35)

    def _cjk_vocab(self):
        chars = list("會議討論預算審查計畫補助教育交通環境")
        pieces = [c.encode() for c in chars] + [b"##", b"\n"]
        return M.VocabOnly(self.lib, pieces)

    def test_dry_only_in_brief_mode(self):
        import numpy as np
        with self._cjk_vocab() as vt:
            seq = [0, 1, 2, 3, 0, 1, 2]  # a b c d a b c: DRY (>=2) penalises the continuation 'd'
            changed = {}
            for mode in (M.MODE_BRIEF, M.MODE_TITLE, M.MODE_RAG):
                with M.Guard(vt, mode) as g:
                    for t in seq:
                        g.on_token(t)
                    lg = np.zeros(len(seq) + 12, np.float32)[:vt.n].copy()
                    changed[mode] = g.apply(lg)
            self.assertGreater(changed[M.MODE_BRIEF], 0)
            self.assertEqual(changed[M.MODE_TITLE], 0)
            self.assertEqual(changed[M.MODE_RAG], 0)

    def test_sampler_mirror_reproducible_and_topk64(self):
        import numpy as np
        lg = np.linspace(-2, 3, 200, dtype=np.float32) ** 2  # deterministic logits
        a = self.lib.sample_draws(lg, temp=0.8, top_k=40, top_p=0.95, seed=1234, n=64)
        b = self.lib.sample_draws(lg, temp=0.8, top_k=40, top_p=0.95, seed=1234, n=64)
        self.assertEqual(a, b)  # exact reproducibility at temp=0.8/top_k=40/top_p=0.95
        c = self.lib.sample_draws(lg, temp=0.8, top_k=40, top_p=0.95, seed=99, n=64)
        self.assertNotEqual(a, c)
        # top_k<=0 must behave exactly as Engine's top_k=64 fallback (not whole vocab)
        d = self.lib.sample_draws(lg, temp=0.8, top_k=0, top_p=0.95, seed=1234, n=64)
        e = self.lib.sample_draws(lg, temp=0.8, top_k=64, top_p=0.95, seed=1234, n=64)
        self.assertEqual(d, e)

    def test_describe_unknown_mode_rejected(self):
        with self.assertRaises(RuntimeError):
            self.lib.describe(7)

    def test_guard_new_requires_text_pieces_for_v3(self):
        p, t_, f = V.export_vocab(StubTok())
        with M.VocabOnly(self.lib, p, t_, f) as vt:
            # Re-upload pieces only (texts=None) -> text_set cleared; v3 guard must refuse, not silently no-op.
            pp, pl = M._bytes_arrays(p)
            self.assertEqual(self.lib.L.mfap_vt_set(vt.h, vt.n, pp, pl, None, None, None), 0)
            with self.assertRaises(RuntimeError):
                M.Guard(vt, M.MODE_BRIEF, True)

    def test_vt_info_nul_terminated_with_tight_cap(self):
        p, t_, f = V.export_vocab(StubTok())
        with M.VocabOnly(self.lib, p, t_, f) as vt:
            buf = create_string_buffer(64)
            n = self.lib.L.mfap_vt_info(vt.h, 3, byref(C.c_int()), buf, len(t_[3]))  # cap == len
            self.assertEqual(n, len(t_[3]))
            self.assertEqual(buf.raw[len(t_[3]) - 1], 0)  # NUL terminator within cap

    def test_effective_max_new(self):
        with self._cjk_vocab() as vt:
            self.assertEqual(M.Guard(vt, M.MODE_TITLE).effective_max_new(), 35)
            self.assertEqual(M.Guard(vt, M.MODE_BRIEF, max_new=200).effective_max_new(), 200)


@unittest.skipUnless(os.environ.get("MFA_PARITY_FIXTURE_BIN") and os.path.isfile(os.environ["MFA_PARITY_FIXTURE_BIN"]),
                     "softcap0 fixture binary not built (run_softcap0_parity.sh)")
class TestSoftcap0ParityFixture(unittest.TestCase):
    """CPU mock-LiteRT fixture: mfap_generate(softcap=0) vs Engine::generate, in the cases a real model is not
    needed for. STOPTOKEN_PARITY/DEFAULT_STOPS/SETSTOPS_* are the P1-1 stop-set assertions (the harness must
    decode with the engine's stops when the caller passes none, emit the stop token like the engine, and let
    mfap_set_stops override it); SOFTCAP0_PARITY is P1-3 with the P1-2 sampler at temp 0.8/top_k 40/top_p 0.95."""

    CHECKS = ["SOFTCAP0_PARITY", "STOPTOKEN_PARITY", "DEFAULT_STOPS", "SETSTOPS_OVERRIDE",
              "SETSTOPS_RESTORE_DEFAULT", "CALLER_STOPS_WIN", "SOFTCAP30_PARITY", "SOFTCAP30_NEG_INF_PARITY"]

    def test_mfap_generate_softcap0_equals_engine_generate(self):
        r = subprocess.run([os.environ["MFA_PARITY_FIXTURE_BIN"]], capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name in self.CHECKS:
            self.assertIn(name + " PASS", r.stdout, f"{name} did not pass:\n{r.stdout}")
        self.assertNotIn(" FAIL ", r.stdout)
        self.assertIn("SOFTCAP0_FIXTURE OK", r.stdout)


# ----------------------------------------------------------------------------------------------- scorers
def _bc(compliant=True, chars=200, viol=()):
    return types.SimpleNamespace(compliant=compliant, stripped_chars=chars, violations=list(viol))


def stub_scorers(brief=None, statutes=0, rag=None):
    brief = brief or (lambda t: _bc(True, len(t)))
    return PS.Scorers(
        validate_brief=brief, validate_title=lambda t: None,
        statute_audit=lambda s, tx: {"count": statutes if "第" in s else 0, "out_of_transcript_statutes": []},
        build_title_prompt=lambda tx: types.SimpleNamespace(prompt=tx), build_brief_prompt=lambda tx: types.SimpleNamespace(prompt=tx),
        score_rag=rag or _real_rag_scorer())


def _real_rag_scorer():
    ar = os.path.join(HERE, "..", "v8_day4", "askengine_reward.py")
    if not os.path.isfile(ar):
        return lambda row, resp: {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("ar_t", ar)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return lambda row, resp: m.score_response(row, resp, eos=True)


class TestScorers(unittest.TestCase):
    def test_brief_gate_pass_and_each_failure(self):
        tx = {"ivod_1__p0": "x", "moneyshow_1__p0": "y"}
        ok = PS.brief_gate({"ivod_1__p0": "a" * 400, "moneyshow_1__p0": "b" * 300}, tx, stub_scorers(),
                           {"ivod_1__p0": 410, "moneyshow_1__p0": 310})
        self.assertTrue(ok["pass"])
        self.assertEqual(ok["mean_abs_delta_chars"], 10)
        over = PS.brief_gate({"ivod_1__p0": "a" * 501}, {"ivod_1__p0": "x"}, stub_scorers())
        self.assertFalse(over["gates"]["le500_all"])
        bad = PS.brief_gate({"ivod_1__p0": "第9條"}, {"ivod_1__p0": "x"}, stub_scorers(statutes=1))
        self.assertFalse(bad["gates"]["statutes_zero"])
        self.assertEqual(bad["out_of_transcript_statutes_ivod"], 1)
        nc = PS.brief_gate({"ivod_1__p0": "a"}, {"ivod_1__p0": "x"}, stub_scorers(brief=lambda t: _bc(False, 10, ["h"])))
        self.assertFalse(nc["gates"]["compliance_all"])
        drift = PS.brief_gate({"ivod_1__p0": "a" * 200}, {"ivod_1__p0": "x"}, stub_scorers(), {"ivod_1__p0": 400})
        self.assertFalse(drift["gates"]["length_delta_ok"])
        self.assertEqual(drift["mean_delta_chars"], -200)

    def test_brief_gate_empty_never_passes(self):
        self.assertFalse(PS.brief_gate({}, {}, stub_scorers())["pass"])

    def test_title_gate_edge_cases(self):
        g = PS.title_gate({"a": "公司法修正案審查", "b": "標題：預算案\n## 摘要", "c": "", "d": "字" * 21,
                           "e": "Title: Budget review", "f": "「預算案」"}, stub_scorers())
        r = g["rows"]
        self.assertTrue(r["a"]["single_line"] and not r["a"]["bleed"])
        self.assertFalse(r["b"]["single_line"])
        self.assertTrue(r["b"]["bleed"])
        self.assertFalse(r["c"]["single_line"])             # empty is not a valid single line
        self.assertEqual(r["d"]["cjk_chars"], 21)
        self.assertEqual(r["e"]["sanitized"], "Budget review")
        self.assertEqual(r["f"]["sanitized"], "預算案")
        self.assertFalse(g["pass"])
        self.assertTrue(PS.title_gate({"a": "預算審查"}, stub_scorers())["pass"])
        self.assertFalse(PS.title_gate({}, stub_scorers())["pass"])

    def test_sanitize_and_bleed(self):
        self.assertEqual(PS.sanitize_title("  會議: 預算案  \n多餘"), "預算案")
        self.assertTrue(PS.has_title_bleed("標題 [12:30]"))
        self.assertFalse(PS.has_title_bleed("預算案"))

    def _q(self):
        return [
            {"id": "a1", "lang": "zh-Hant", "gold_indices": [1], "gold_facts": ["十億"], "excerpts": ["[[1]] x"]},
            {"id": "ab1", "lang": "zh-Hant", "gold_indices": [], "gold_facts": [], "excerpts": ["[[1]] x"]},
            {"id": "en1", "lang": "en", "gold_indices": [2], "gold_facts": ["ten"], "excerpts": ["[[2]] y"]},
            {"id": "en_ab", "lang": "en", "gold_indices": [], "gold_facts": [], "excerpts": ["[[1]] z"]},
        ]

    def test_rag_gate_passes_on_clean_answers(self):
        g = PS.rag_gate(self._q(), {"a1": "十億元 [[1]]。", "ab1": "會議記錄中沒有提到", "en1": "It is ten [[2]].",
                                    "en_ab": "The meeting does not mention this."}, stub_scorers())
        self.assertTrue(g["pass"], g["gates"])
        self.assertEqual((g["abs_ok"], g["abs_total"], g["en_ok"], g["en_total"]), (2, 2, 2, 2))

    def test_rag_gate_flags_each_defect(self):
        base = {"a1": "十億元 [[1]]。", "ab1": "會議記錄中沒有提到", "en1": "It is ten [[2]].",
                "en_ab": "The meeting does not mention this."}
        for name, key, val, gate in [
            ("single-bracket cite", "a1", "十億元 [1]。", "cites_exact_all"),
            ("extra distractor cite", "a1", "十億元 [[1]] [[3]]。", "cites_exact_all"),
            ("abstention with cite", "ab1", "會議記錄中沒有提到 [[1]]", "abstention_all"),
            ("abstention phrase missing", "ab1", "不知道", "abstention_all"),
            ("EN answer with CJK", "en1", "It is ten 十 [[2]].", "en_all"),
            ("timestamp leak", "a1", "十億元 [[1]] 12:40", "zero_ts_bleed_malformed"),
            ("heading bleed", "a1", "## 十億元 [[1]]", "zero_ts_bleed_malformed"),
            ("loop", "a1", ("十億元重複內容測試一二。" * 6) + "[[1]]", "zero_loops"),
        ]:
            g = PS.rag_gate(self._q(), dict(base, **{key: val}), stub_scorers())
            self.assertFalse(g["gates"][gate], name)
            self.assertFalse(g["pass"], name)

    def test_rag_gate_single_bucket_subset(self):
        g = PS.rag_gate(self._q()[:1], {"a1": "十億元 [[1]]。"}, stub_scorers(), require_all_buckets=False)
        self.assertTrue(g["gates"]["abstention_all"] and g["gates"]["en_all"], g["gates"])
        self.assertTrue(g["pass"], g["gates"])
        g2 = PS.rag_gate(self._q()[:1], {"a1": "十億元 [[1]]。"}, stub_scorers(), require_all_buckets=True)
        self.assertFalse(g2["pass"])

    def test_upload_args_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            M._upload_args([b"a"], [b"a", b"b"], [0])


    def test_rag_fact_overlap_is_advisory_only(self):
        # 14 answerable, correct cites everywhere, fact_overlap>=0.5 on only 12/14 -> still PASS (advisory, kappa 0.649)
        def scorer(row, resp):
            import re as _re
            cites = [int(x) for x in _re.findall(r"\[\[(\d+)\]\]", resp)]
            qi = resp.split(":")[0]
            return {"cites_double": cites, "cites_single": [], "has_escaped": False, "has_ts": False,
                    "has_bleed": False, "has_loop": False,
                    "fact_overlap": 0.0 if qi in ("q12", "q13") else 1.0}
        qs = [{"id": f"q{i}", "lang": "zh-Hant", "gold_indices": [1], "gold_facts": ["x"], "excerpts": ["e"]}
              for i in range(14)]
        resp = {f"q{i}": f"q{i}: answer [[1]]" for i in range(14)}
        sc = stub_scorers(rag=scorer)
        g = PS.rag_gate(qs, resp, sc, require_all_buckets=False)  # subset: only answerable bucket present
        self.assertEqual(g["ans_fact_ok"], 12)
        self.assertEqual(g["fact_advisory"], "pass")
        self.assertNotIn("fact_overlap_all", g["gates"])
        self.assertTrue(g["pass"], g["gates"])
        # EN decoupling: EN answer with exact cite but fact_overlap 0 still counts en_ok
        qs_en = [{"id": "en1", "lang": "en", "gold_indices": [1], "gold_facts": ["x"], "excerpts": ["e"]}]
        def scorer_en(row, resp2):
            return {"cites_double": [1], "cites_single": [], "has_escaped": False, "has_ts": False,
                    "has_bleed": False, "has_loop": False, "fact_overlap": 0.0}
        g2 = PS.rag_gate(qs_en, {"en1": "answer [[1]]"}, stub_scorers(rag=scorer_en), require_all_buckets=False)
        self.assertTrue(g2["gates"]["en_all"], g2["gates"])

    def test_rag_empty_response(self):
        g = PS.rag_gate(self._q()[:1], {"a1": ""}, stub_scorers())
        self.assertFalse(g["pass"])

    def test_transcript_path_and_domains(self):
        self.assertTrue(PS.transcript_path("/d", "ivod_1__p0").endswith("/q12/transcripts/ivod_1__p0.txt"))
        self.assertEqual([PS.dom_of(p) for p in ("moneyshow_1__p0", "alimeeting_R1__p0", "ivod_1__p0")], ["msdev", "ali20", "ivod"])
        self.assertEqual(len(PS.OFFICIAL_PIDS), 16)

    def test_load_scorers_reports_missing_sources(self):
        with self.assertRaises(FileNotFoundError) as cm:
            PS.load_scorers("/nonexistent/root", "/nonexistent/dry.py")
        self.assertIn("qa_score_v8", str(cm.exception))


# ----------------------------------------------------------------------------------------------- server + CLI
class TestServerAndCli(unittest.TestCase):
    def test_detect_mode(self):
        sys.path.insert(0, HERE)
        import lt_server_v8_guardv3 as S
        d = S.detect_mode
        self.assertEqual(d({"task_mode": "summary_brief_500"}, ""), M.MODE_BRIEF)
        self.assertEqual(d({"mode": "TITLE"}, ""), M.MODE_TITLE)
        self.assertEqual(d({"task_mode": "AskEngine"}, ""), M.MODE_RAG)
        self.assertEqual(d({}, "x [任務: 精簡執行簡報500字]"), M.MODE_BRIEF)
        self.assertEqual(d({}, "只輸出標題"), M.MODE_TITLE)
        self.assertEqual(d({}, "[任務: 全場會議標題"), M.MODE_TITLE)
        self.assertEqual(d({}, "任何其他問題"), M.MODE_RAG)         # unknown -> unguarded RAG, never BRIEF
        with self.assertRaises(ValueError):
            d({"task_mode": "bogus"}, "")

    def test_reserved_ports_refused(self):
        import lt_server_v8_guardv3 as S
        for port in PROD_PORTS:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                S.parse_args(["--work", "w", "--tok", "t", "--port", str(port)])
        self.assertEqual(S.parse_args(["--work", "w", "--tok", "t"]).port, 8865)

    def test_dry_run_missing_inputs_is_clean(self):
        import eval_prime8_litert_parity as E
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = E.main(["--dry-run", "--ref-json", "/nonexistent/ref.json", "--data", "/nonexistent", "--rag", "/nonexistent/r.json",
                         "--ref-root", "/nonexistent", "--dry-mfa-v3", "/nonexistent/d.py"])
        rep = json.loads(buf.getvalue())
        self.assertEqual(rc, 0)
        self.assertEqual(rep["mode"], "dry-run")
        self.assertGreaterEqual(len(rep["inputs_missing"]), 3)
        self.assertIn("skipped", rep["self_check"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(E.main(["--dry-run", "--strict-inputs", "--ref-json", "/nonexistent/ref.json", "--data", "/nonexistent",
                                     "--rag", "/nonexistent/r.json"]), 2)

    def test_dry_run_refuses_reserved_port(self):
        import eval_prime8_litert_parity as E
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            E.main(["--dry-run", "--port", "8871"])

    def test_build_script_refuses_more_than_two_jobs(self):
        r = subprocess.run([os.path.join(HERE, "build_shim.sh"), "--jobs", "8"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("-j2", r.stderr)


# ----------------------------------------------------------------------------------------------- live smoke (2 threads)
def _smoke_enabled():
    return os.environ.get("PARITY_SMOKE", "1") != "0" and HAVE_LIB and all(os.path.exists(p) for p in (TFLITE, WCACHE, WORK, TOK))


def _port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@unittest.skipUnless(_smoke_enabled(), "live smoke disabled / model files missing")
class TestLiveSmoke(unittest.TestCase):
    """In-process engine (contract, vocab upload, BRIEF<->RAG switching, determinism) then HTTP server round trip."""
    BRIEF_CHARS = 1500

    @classmethod
    def setUpClass(cls):
        os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MFA_PREFILL="512", MFA_NO_PIN="1", MFA_NO_REUSE="1")
        os.environ["LD_LIBRARY_PATH"] = LITERT_DIR + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        try:
            os.nice(19)
        except OSError:
            pass
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(TOK)
        cls.eos = cls.tok.eos_token_id
        cls.stops = sorted({cls.eos, cls.tok.convert_tokens_to_ids("<turn|>")})
        cls.sc = PS.load_scorers()
        tx = open(PS.transcript_path(PS.DEFAULT_DATA, "ivod_11483__p0"), encoding="utf-8").read()[:cls.BRIEF_CHARS]
        cls.brief_prompt = cls.sc.build_brief_prompt(tx).prompt
        cls.rag = json.load(open(os.path.join(HERE, "..", "v8_day4", "dev_rag_20.json"), encoding="utf-8"))
        cls.lib = M.Lib(LIB)

    def _ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _gen(self, eng, mode, messages, max_new):
        out, st = eng.generate(mode, self._ids(messages), max_new=max_new, eos=self.eos, stops=self.stops, softcap=30.0)
        return self.tok.decode(out, skip_special_tokens=True), st

    def test_1_engine_contract_vocab_and_isolation(self):
        with M.Engine(self.lib, WORK, TFLITE, threads=2, cache=WCACHE) as eng:
            self.assertFalse(eng.text_set)
            msg = [{"role": "user", "content": self.brief_prompt}]
            with self.assertRaises(M.ContractError):            # BRIEF v3 before set_vocab_text_pieces()
                self._gen(eng, M.MODE_BRIEF, msg, 8)
            with self.assertRaises(M.ContractError):            # TITLE needs the pieces too
                self._gen(eng, M.MODE_TITLE, msg, 8)
            self.stops = sorted(set(self.stops) | set(eng.get_stops()))
            self.assertTrue(set(eng.get_stops()) <= set(self.stops), "harness stops must be a superset of engine stops")
            pieces, texts, flags = V.export_vocab(self.tok, eng.vocab)
            eng.set_vocab_text_pieces(pieces, texts, flags)
            self.assertTrue(eng.text_set)
            b1, st1 = self._gen(eng, M.MODE_BRIEF, msg, 512)
            self.assertEqual((st1.mode, st1.v3_enabled, st1.softcap_applied), (0, 1, 1))
            bc = self.sc.validate_brief(b1)
            print(f"\n[smoke] BRIEF v3: {bc.stripped_chars} stripped chars, compliant={bc.compliant}, stop={st1.reason.decode()}, "
                  f"prefill {st1.prefill_s:.1f}s decode {st1.decode_s:.1f}s ({st1.generated} tok)")
            self.assertTrue(b1.strip())
            self.assertLessEqual(bc.stripped_chars, 500)
            # one answerable zh, one abstention, one EN (answerable) from CheckB_20
            sample = [next(q for q in self.rag if q["lang"] != "en" and q["gold_indices"]),
                      next(q for q in self.rag if not q["gold_indices"]),
                      next(q for q in self.rag if q["lang"] == "en" and q["gold_indices"])]
            resp = {}
            for q in sample:
                m = [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]}]
                resp[q["id"]], st = self._gen(eng, M.MODE_RAG, m, 320)
                self.assertEqual((st.mode, st.v3_enabled), (2, 0))      # v3 never on for RAG
                print(f"[smoke] RAG {q['id']}: {resp[q['id']][:60]!r}")
            g = PS.rag_gate(sample, resp, self.sc)
            print(f"[smoke] RAG sample: cites_exact {g['ans_exact_cite_ok']}/{g['ans_total']} abstain {g['abs_ok']}/{g['abs_total']} "
                  f"en {g['en_ok']}/{g['en_total']} loops {g['loops']}")
            self.assertEqual(g["loops"], 0)
            self.assertEqual(g["ts_leaks"] + g["bleed"] + g["malformed_cite"], 0)
            title, stt = self._gen(eng, M.MODE_TITLE, [{"role": "user", "content": self.cls_title_prompt()}], 48)
            self.assertEqual((stt.mode, stt.v3_enabled), (1, 0))
            self.assertNotIn("\n", title.strip())
            b2, st2 = self._gen(eng, M.MODE_BRIEF, msg, 512)     # BRIEF again after RAG/TITLE: no state/config bleed
            self.assertEqual(b1, b2, "BRIEF output changed after RAG/TITLE requests on the same engine")
            print(f"[smoke] BRIEF -> RAG -> TITLE -> BRIEF: identical output ({len(b2)} chars), TITLE={title.strip()!r}")

    @classmethod
    def cls_title_prompt(cls):
        tx = open(PS.transcript_path(PS.DEFAULT_DATA, "ivod_11483__p0"), encoding="utf-8").read()[:cls.BRIEF_CHARS]
        return cls.sc.build_title_prompt(tx).prompt

    def test_2_http_server_roundtrip_and_clean_teardown(self):
        import eval_prime8_litert_parity as E
        port = 8865
        self.assertTrue(_port_free(port), "test port 8865 already in use")
        self._prod_ports_preexisting = tuple(p for p in PROD_PORTS if not _port_free(p))
        a = types.SimpleNamespace(port=port, threads=2, work=WORK, tflite=TFLITE, wcache=WCACHE, tok=TOK, lib=LIB, litert_dir=LITERT_DIR,
                                  server_python=sys.executable, softcap=30.0, server_log=os.path.join(os.environ.get("TMPDIR", "/tmp"), "parity_smoke_srv.log"))
        proc, url = E.spawn_server(a)
        try:
            h = E.wait_health(url, proc, timeout=300)
            self.assertTrue(h["vocab_text_set"])
            seen = []
            for mode, body in [
                ("SUMMARY_BRIEF_500", {"messages": [{"role": "user", "content": self.brief_prompt}], "max_tokens": 512}),
                ("RAG_QA", {"messages": [{"role": "system", "content": self.rag[0]["system"]}, {"role": "user", "content": self.rag[0]["user"]}], "max_tokens": 64}),
                ("SUMMARY_BRIEF_500", {"messages": [{"role": "user", "content": self.brief_prompt}], "max_tokens": 512}),
            ]:
                r = E.post(url, dict(body, task_mode=mode))
                seen.append((r["_meta"]["mode"], r["_meta"]["guard_v3"], r["choices"][0]["message"]["content"]))
            self.assertEqual([(m, g) for m, g, _ in seen], [("SUMMARY_BRIEF_500", True), ("RAG_QA", False), ("SUMMARY_BRIEF_500", True)])
            self.assertEqual(seen[0][2], seen[2][2])
            print(f"\n[smoke] HTTP :8865 BRIEF(v3 on) -> RAG(v3 off) -> BRIEF(v3 on) OK, vocab_fp={h['vocab_fp']}")
        finally:
            import signal
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
        self.assertTrue(_port_free(port), "server did not release port 8865")
        for p in getattr(self, "_prod_ports_preexisting", PROD_PORTS):
            self.assertFalse(_port_free(p), f"production port {p} lost its server")
        print("[smoke] teardown clean: 8865 released, production ports 8831..8834/8851/8871 still served")


if __name__ == "__main__":
    unittest.main(verbosity=2)
