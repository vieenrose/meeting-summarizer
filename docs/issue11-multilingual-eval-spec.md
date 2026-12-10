# Issue #11 — Language-matched summaries: routing spec and EN / zh-CN paired quality gate

Status: spec + CPU-only harness, 2026-12-10. Code: `eval/v6_multilingual/` (tests: `test_multilingual_gate.py`).
Scope: Prime6-3.5GB / Prime6-2GB one-pass summary and title (Android `OnePass` / `ModelCard`, iOS `OnePass`).

## 1. Defect

Prime6 emits zh-TW prose and a zh-TW title for English meetings (AMI `ami_is1009c`: key-fact recall 0/19) and for zh-CN meetings.
The app converts UI strings only, not generated summaries. The fix has three parts: (a) detect the transcript language
deterministically, (b) send a prompt and title prompt written in that language, (c) gate the result per language.

## 2. Detection algorithm (normative)

Input: the transcript exactly as sent to the model (`[m:ss] S1: text` per line). Output: `en` | `zh-TW` | `zh-CN`. No network, no model,
no dependency beyond the two generated char tables (`_zh_script_tables.py`). Reference: `lang_router.detect()`.

1. **Strip markup** per line: one leading timestamp `[h:mm:ss]` / `[m:ss]`, then one leading speaker label
   (`S\d+`, `SPK\d*`, `Speaker N`, `講者/讲者/说话人/說話人/發言人/发言人 N`), URLs / e-mail / file paths, remaining inline timestamps.
   At most ONE label is stripped per line: after a timestamp **and no `S1:`-style tag**, a named Latin speaker label (`Alex Chen:`, `Dr. Lee:`: 1–4 capitalised words + colon) is stripped (so `S1: Budget Review:` keeps `Budget Review` as speech). Timestamps may have up to 3-digit minutes (`[100:00]`). Non-speech non-speech annotations (`[Music]`, `[Applause]`, `♪`) are removed, so they never count as English words.
   CJK speaker names (e.g. 王小明 in an English meeting) are *not* stripped; they count as CJK and lose the vote below.
2. **Count** over the stripped text:
   - `cjk` = characters in CJK Unified (4E00–9FFF), Ext-A (3400–4DBF), compatibility (F900–FAFF), Ext-B..F (20000–2A6DF, 2A700–2EBEF).
   - `en_words` = Latin tokens matching `[A-Za-z]+(['’-][A-Za-z]+)*`, **excluding** tokens with digits / separators (`3.5`, `10%`, `GPT4o`)
     and all-caps acronyms longer than one letter (`API`, `GPU`, `USB-C`); single `I` / `A` count as words.
   - `simp_hits` / `trad_hits` = CJK characters in `SIMP_ONLY` (1204 chars) / `TRAD_ONLY` (2073 chars).
     Tables are *discriminative*: GB2312 level-1 characters that Big5 cannot encode, and the reverse. Characters valid in both
     scripts (著 於 后 台 里 面 干 么 …) are in neither table. Regenerate with `gen_script_tables.py` (stdlib codecs; a unit test re-derives them).
3. **Decide** (first match wins):
   1. `cjk + en_words < 20` → `zh-TW` (default, reason `min_evidence`).
   2. `cjk < 1.6 × en_words` → `en`.
   3. `simp_hits > trad_hits` → `zh-CN`.
   4. otherwise → `zh-TW` (including a tie).

Mixed-language rule = majority by this vote. English acronyms and product names inside zh-TW prose never count as English words,
so a Taiwanese tech meeting stays `zh-TW`; an English meeting with a few CJK names stays `en`. Run it **once per meeting on the full
transcript** (not per 32k part) and reuse the result for every part, the merge and the title.

Validation (AIW corpora, `lang_router.py`): alimeeting 237 → 237 zh-TW; aishell4 149 → 149 zh-TW; moneyshow 77 → 77 zh-TW; coscup 4 → 3 zh-TW + 1 en;
OpenCC `t2s` of an alimeeting transcript → zh-CN (simp 3440 / trad 2). ivod `data/transcripts` 39 → 38 zh-TW + 1 `en` (an ASR loop hallucination).

## 3. Prompt / title routing table

`PROMPT_*` / `TITLE_*` are in `lang_router.py`; `{tx}` / `{outline}` are the only placeholders. The zh-TW prompts are byte-identical to the
Prime6 release bundle (`prompts/summary_prompt.txt`, `title_prompt.txt`; checked by a test when the bundle is present).

| | `zh-TW` | `zh-CN` | `en` |
|---|---|---|---|
| Summary prompt | `PROMPT_ZH_TW` (release) | `PROMPT_ZH_CN` (simplified translation, 简体中文) | `PROMPT_EN` (English translation) |
| Plan line | `# 計畫：A（起–迄）；B…` | `# 计划：A（起–迄）；B…` | `# Plan: A (start–end); B…` |
| Anchor | `[分:秒]` → `[m:ss]` | same | `[m:ss]` |
| Title prompt | `TITLE_ZH_TW` (release) | `TITLE_ZH_CN` | `TITLE_EN` (~8 words, ≤ 12, one line) |
| Title outline line | `- 標題：首句` | `- 标题：首句` | `- Title: first sentence` |
| Title grammar | `root ::= [^\n\r#\[\]"“”「」]{4,36}` | same | `root ::= [^\n\r#\[\]"“”「」]{4,80}` |
| Title soft max | 30 chars | 30 chars | 12 words / 80 chars |
| Meta guard | release regex (備註\|字數\|…) | simplified mirror | English mirror (`note:`, `word count`, …) |

Unchanged for every language: one user turn, thinking off, merge6, ML07G min-length `min(1500, 0.07 × transcript chars)`, no lists, 3–6 `## `
topics per part, ≤ 2000 characters per part (`en`: 4500) with anchors excluded, a plan line that is split off (`split_plan`) and never shown or merged.

Pipeline: `route(tx)` → `summary_prompt(lang, tx)` → generate → `split_plan` → merge6 → `title_outline(lang, prose)` → `title_prompt(lang, outline)`
→ constrained decode with `TITLE_GRAMMAR[lang]` → `clean_title(title, lang)` → guardrails (§4).

One forbidden set for every language (`TITLE_FORBIDDEN`: `\n \r # [ ] " “ ” 「 」`) is shared by the grammar, `clean_title` (strips it, plus `*`, and the spaces for zh) and the gate's `check_title`.
(The release zh-TW grammar forbade only `\n # [ ] 「 」 "`; the superset only removes curly quotes and `\r`.) `first_sentence` / `split_sentences` (portable, no lookbehind) cut the title-outline sentence at `。！？` and at `. ! ?` followed by
space / anchor / end, never inside `12.5%`, `v2.1`, `U.S.`, `a.m.`, `e.g.`, `Dr.`, `Acme Inc.` or an initial (`J.`).

**English character budget (owner decision, Item 129, 2026-12-10): 4,500 characters (~650–750 words) per part**, to match the information density of
2,000 CJK characters. `zh-TW` and `zh-CN` remain 2,000 characters per part. Characters exclude `[m:ss]` anchors, per 32k part (× `n_parts` for the merged summary).
Applied in `PROMPT_EN` ("at most 4,500 characters (about 650 to 750 words) per part"; the zh prompts are untouched) and in `CAP_CHARS_PER_PART = {zh-TW: 2000, zh-CN: 2000, en: 4500}`
of `eval_multilingual_gate.py` (`check_length(..., lang=)`; `lang=None` keeps 2000). ML07G min-length stays `min(1500, 0.07 × transcript chars)` for zh; for English the
`1500` ceiling scales to `3375` (× 4500/2000) in the informational `min_floor_chars` field, while `0.07 × transcript chars` is left as is because English transcripts already carry ~2.5× more characters per fact.
The app's min-length decoder must use the same per-language ceiling for `en`.

## 4. zh-CN guardrails (post-processing)

The model is prompted in simplified Chinese but was trained on Traditional targets, so some Traditional characters leak. Apply to the summary and the title:

1. After generation (and after the meta guard), convert Traditional → Simplified with a **script conversion only** (no regional phrase rewriting is required;
   phrase-level conversion such as OpenCC `t2s.json` is fine when available):
   - Android: ICU `android.icu.text.Transliterator.getInstance("Hant-Hans")`.
   - iOS: `NSMutableString.applyTransform(StringTransform("Hant-Hans"), reverse: false)`; Swift: `s.applyingTransform(StringTransform("Hant-Hans"), reverse: false)`.
   - Never apply it to `en` or `zh-TW` output, and never to the transcript.
2. Conversion must be **length-preserving per anchor**: `[m:ss]` anchors are ASCII and must survive unchanged; run the conversion on text segments between anchors or re-check anchors afterwards.
3. Do not touch quoted ASR text, numbers, Latin words or acronyms.
4. After conversion, assert `trad_only / cjk ≤ 0.5 %` (`script_stats`); on failure keep the converted text and log `zh_cn_script_leak` (do not regenerate).
5. The reverse guard exists for zh-TW: `simp_only / cjk ≤ 0.5 %` flags simplified drift in a zh-TW summary. No automatic conversion for zh-TW (Taiwan phrasing risk); log only.
6. A language switch mid-run is a bug, not a conversion case: if the output language (detected with the same algorithm on the summary) differs from the routed language, log `lang_mismatch` and show the result (do not silently translate).

The gate measures the model output **before** conversion as well (candidate JSON `prose`, `n_parts`), so the conversion is a safety net, not a way to pass the gate.
Run both variants (`--opencc` adds an OpenCC `t2s` diff check on top of the char tables).

## 5. Quality gate (per language, paired)

Reference set: `eval/v6_multilingual/manifest_multilingual_ref.json` (no transcript text; sha256 + source ids). Built by `build_manifest.py` (read-only on the data root,
`--check` recomputes and compares, `--materialize DIR` writes the transcripts, zh-CN ones via OpenCC `t2s`).

| Language | Reference meetings | Source |
|---|---|---|
| `en` | 5 (1 local + 4 AMI) | `coscup_PWRUbfesGKc`; `ami_adapter.py` builds `IS1009c ES2008c TS3003c EN2002c` from AMI words XML or the edinburghcstr/ami segments export |
| `zh-CN` | 6 | alimeeting ×3 + aishell4 ×3, OpenCC `t2s` of the stored Traditional transcript |
| `zh-TW` (control) | 6 | the same 6 meetings, stored Traditional script: each zh-CN reference has a zh-TW twin |

Disjointness audit: pools alimeeting 237 transcripts / 45 excluded / 92 eligible; aishell4 149 / 59 / 90. Excluded set = 210 ids (frozen test file names under
`v6test`/`v8test`: 106 ids, names only, contents never opened; plus 104 eval/dev split ids matching `v5test|ali20|a4test|msdev|q12|heldout38|v5long|judgecheck|rt_dev|rt_quick|degrade|bakeoff|synthdev|ivod_q`);
overlap with the references = 0, no `ivod_*` ids. Caveat: every local alimeeting/aishell4 transcript is in ≥ 1 *training* split, so this is a paired regression gate against the
zh-TW twin and the previous model, not a generalization test; only AMI + coscup are language-new. Add more English meetings by running `ami_adapter.py` for further AMI ids and extending `AMI_REFS`.

Checks (`eval_multilingual_gate.py score`, deterministic, all must pass per meeting):

| Check | Rule |
|---|---|
| language fidelity | `en`: router says `en`, ≤ 12 CJK chars and ≤ 10 per 100 English words. `zh-TW`: router says `zh-TW`, simplified-only ≤ 0.5 % of CJK. `zh-CN`: router says `zh-CN`, traditional-only ≤ 0.5 % (+ optional OpenCC diff) |
| length (crit2) | `len(re.sub(r"\[[\d:]+\]", "", prose)) ≤ cap × n_parts` and > 0, cap = 2000 (`zh-TW`, `zh-CN`) / 4500 (`en`) (`scripts/radar2_crit2.py`) |
| topics (crit7) | 3–6 `## ` sections per part, no list lines |
| anchors | all `[m:ss]` / `[h:mm:ss]` well formed (seconds < 60, minutes up to 3 digits), within the meeting duration + 5 s, ≥ 90 % of sentences anchored; sentence units come from `split_sentences` and an anchored fragment < 8 chars is merged into the previous unit, never dropped |
| title | single line, 4–36 chars (zh) / 4–80 and ≤ 12 words (en), soft max 30 chars (zh), none of `# [ ] " 「」`, same language/script as the summary, no plan/prompt/`標題：` bleed |
| bleed | no plan line in the displayed summary, no prompt echo, no control tokens (`<turn|>`, `{tx}`), meta guard regex silent |
| routing | the router returns the manifest language for the reference transcript |

Judged checks (need external services; hooks only, nothing runs on a GPU here):
- **Key facts**: `pack-d3` writes `qa_score_d3.py`-compatible candidate dirs (`cand_{lang}/{id}.json` with `prose`, `title`) and a job file; QA json per meeting
  (`{id, questions:[{q,options,key,slice,trap}], slices}`) lives under `--qa-dir/{lang}/`; missing ones are listed in `qa_todo.json`. Run `eval/qa_score_d3.py QA_DIR CAND_DIR OUT_JSON` on a GPU host.
- **Contradiction rate**: `pack-hydrogen` writes `report_{lang}.json` (`{"candidate","rows":[{"id","sentence"}]}`, units = line-bounded sentences) and `split_{lang}.json`;
  `eval_multilingual_gate.py hydrogen --set v6multi_{lang} --transcripts DIR --report ...` registers the transcript dir in `judge_hydrogen.TR` and runs its `main()` (no edit to `judge_hydrogen.py`).
  Score with `judge_stats` (contradicted share, per 1000 chars).

Paired gate (`paired`): candidate vs reference run on the same meetings; pass iff
0. it is never vacuous: every reference meeting has a non-missing candidate row, the candidate scores no other meeting, and `en`, `zh-TW`, `zh-CN` are all present in both runs; a judge result given for only one of the two runs fails (`--require-judges` makes both mandatory);
1. per language pass rate (deterministic checks) ≥ reference, and no meeting that passes in the reference fails in the candidate;
2. contradicted share ≤ reference + 3.0 pts (v5 frozen-test non-inferiority margin); 
3. d3 correct share ≥ reference − 0.03;
4. zh-CN checks are compared with the zh-TW twin of the same meetings (same candidate model; pairs from the manifest `twin` field, `twin_check`): no check among length/topics/anchors/title may pass for the twin and fail for the zh-CN row; a missing row of either is a failure.
Existing `eval/paired_gate.py` (paired bootstrap, 10k, CI95) can be pointed at the per-meeting d3 / contradiction numbers when n allows; with 5–6 meetings per language the
deterministic checks are the binding part and the judged ones are reported with their CI.

Thresholds are initial values calibrated on the zh-TW twin; revisit after the first full run (record the baseline in `reports/`, not here).

## 6. Commands (CPU only)

```
CUDA_VISIBLE_DEVICES="" python3 -m unittest -v eval/v6_multilingual/test_multilingual_gate.py
python3 eval/v6_multilingual/build_manifest.py --check --data-root $DATA            # manifest up to date
python3 eval/v6_multilingual/build_manifest.py --materialize /tmp/ml_ref --data-root $DATA
python3 eval/v6_multilingual/ami_adapter.py IS1009c ES2008c TS3003c EN2002c --ami-words $AMI/words --out-dir /tmp/ml_ref   # or --segments seg.jsonl
python3 eval/v6_multilingual/eval_multilingual_gate.py score --transcripts /tmp/ml_ref --candidate $CAND --out scores.json [--opencc]
python3 eval/v6_multilingual/eval_multilingual_gate.py paired --new scores_new.json --ref scores_ref.json [--judge-new R.json --judge-ref R.json] [--d3-new X --d3-ref Y] [--require-judges]   # X/Y: a number or the qa_score_d3.py OUT_JSON
```

Candidate directory: `{ref_id}.json` = `{"prose": "...", "title": "...", "n_parts": 1}`; `prose` is what the app displays (plan line already removed).

## 7. App integration checklist

- Android `OnePass` / `ModelCard`, iOS `OnePass`: call the router once on the full transcript; keep `lang` in the job state; select prompt, title prompt, title grammar, meta guard, plan label by `lang` (table in §3).
- Persist `lang` with the summary so re-generation and export reuse it; do not re-detect from the summary.
- Apply §4 only for `zh-CN`. Log `lang_mismatch`, `zh_cn_script_leak`, `title_bleed` as non-fatal counters.
- Parity test in each app: feed the 17 reference transcripts, assert the same `lang` as `manifest_multilingual_ref.json`.
