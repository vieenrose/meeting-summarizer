# Meeting Summarization Reference Benchmark: MiniCPM5-15B-A2.5B & Olala-v1.0-summarise vs Prime6-3.5GB

**Date:** 2026-12-09 · **Hardware:** Google Colab L4 24GB (larger GPUs were unavailable at provisioning; L4 fallback) · **Dev sets:** msdev (10 parts), q12 (24 parts), ali20 (20 parts) = 54 parts / 43 meetings · **`data/v6test/` never touched** (verified in the input archive listing and on the runtime: 54 transcripts, 0 v6test paths)

## Executive summary

- **MiniCPM5-15B-A2.5B** (GGUF Q8_0, llama.cpp, **no-thinking** mode) is a viable general-model baseline on this task: 54/54 parts generated, strong format compliance (topics 3–6 in 46/54, median 5), near-perfect timestamp anchoring validity, zh-TW dominant (0 simplified-marker parts on msdev/ali20 by strict set; q12 shows simplified drift ~16 chars/part), no repetition loops (max 12-gram repeat ≤6). Weaknesses: over-length (mean 1898 chars, 21/54 >2000, q12 mean 2186), anchor-format drift on ali20 (only 20.5% of anchors use `[m:ss]` colon form; 37% underscore `[m_ss]`, 42% dot `[m.ss]`), and its **thinking mode is unusable on long zh prompts** (reasoning-only drafting exceeds 4096- and 8192-token caps without emitting a final answer on msdev canary parts).
- **Olala-v1.0-summarise** (BF16 GGUF via OVH llama.cpp fork) **fails this prompt/task in both modes**: official `medium` reasoning mode produced empty finals on 4/6 canary parts (reasoning loops hitting the 4096 cap; the 2 completed finals cover only the first ~2.5 minutes with hallucinated details), and `disabled` mode (full 54 run) degenerates into structural repetition loops (max 12-gram repeat up to 705, median summary only 401 chars, 23/54 parts <300 chars, 41/54 finish=length). Its English summarization training does not transfer to zh-TW anchored-topic format without fine-tuning.
- **Coverage & Hydrogen faithfulness (§2, §6–§7):** Under the Radar2 evaluation protocol (`qa_score_d3.py --pe 0.3` and Gemini 4 Hydrogen judging, `minor -> supported`), **MiniCPM5-15B-A2.5B** (`no_thinking`) matches **Prime6-3.5GB** on QA coverage (`d3 = 0.6956` vs `0.6980`, `msdev 0.6466 / q12 0.7386 / ali20 0.7015`) with near-zero unsupported rate (`0.05%` vs `0.14%`), but has substantially higher contradiction rates (**`21.46%` units / `3.08/1k` chars / `324` chars/contr** vs **`7.64%` / `2.23/1k` / `449` chars/contr** for Prime6-3.5GB). **Olala-v1.0-summarise** (`disabled`) collapses across both axes (**`22.43%` contr / `5.61/1k` chars / `178` chars/contr**, **`24.97%` unsupported**, **`d3 = 0.0828`** with `91.3%` abstention and `8/43` zero-unit stub meetings).

## 1. Setup and modes tested

| | MiniCPM5-15B-A2.5B | Olala-v1.0-summarise |
|---|---|---|
| Weights served | `openbmb/MiniCPM5-15B-A2.5B-GGUF` **Q8_0** (15.97 GB) — BF16 (30 GB) does not fit L4 24 GB; approved GGUF fallback for the L4 | Official safetensors → **BF16 GGUF** (12.65 GiB) converted with OVH fork `convert_hf_to_gguf.py --outtype bf16` (quantized GGUF on CUDA risks NaN per fork docs; Q4_K_M never used) |
| Runtime | Upstream llama.cpp (latest main), `llama-server -ngl 99 -fa on --min-p 0 -c 49152 -np 1 --jinja` | OVHai-LLM/llama.cpp fork `olala-master`, `llama-server -ngl 99 -fa 1 -c 49152 -np 1` (fused MAMBA3_MIMO/GEODESIC kernels) |
| Prompt | Exact `PROMPT_PROSE_RD` (no plan line) with `rd_len` target scaling, verbatim from the earlier Olala Colab evaluation script | Same prompt |
| Modes canaried (6 parts: 2/set) | thinking (`enable_thinking=true`, T1.0/top_p0.95/min_p0/rep_pen1.05, max 8192) vs **no_thinking** (`enable_thinking=false`, T0.7/top_p0.80/top_k20/min_p0/presence_penalty1.5, max 2500) | `medium` (T0.8/top_p0.9/top_k40, max 4096, official) vs `disabled`/`none` (same sampling, max 2500) |
| Mode run full (54) | **no_thinking** (thinking stuck in reasoning at both caps on msdev canary; no_thinking 5/6 valid, crit7 6/6) | **disabled** (canary winner: valid 5/6 vs medium 2/6 with 4 empties) |
| Speed on L4 | 57.6 tok/s decode mean (median 58.0), 40.6 s/part mean, 36.5 min total generation | disabled: 54.4 tok/s mean, 50.8 s/part, 45.7 min total; medium canary 54.5 tok/s, 78.0 s/part |
| VRAM | Q8_0 weights ~16 GB + KV (49k ctx) within 23 GB | BF16 12.65 GiB (llama-bench: pp512 1933 t/s, tg128 73 t/s) |

Colab session (L4, 2.73 CU/h): provisioned 08:46Z, keepalive heartbeat verified within 12 s, **torn down immediately after inference** (11:00Z, session released, ~5.9 CU spent). No local training GPU was touched during inference.

Canary evidence (6 parts × modes):
- MiniCPM5 thinking: msdev parts consumed 4096 tokens (75 s) and at 8192 cap (148 s) entirely in `<think>` drafting/revising (reasoning text inspected: legit planning prose, but never reaches final). → thinking mode infeasible for this prompt at practical caps; no_thinking adopted.
- Olala medium: 4/6 empty finals (4096 cap in analysis channel); completed finals hallucinate beyond minute ~2:30 (see §5).
- Olala disabled: finals emitted but with structural loops (see §5).

## 2. Main comparison vs Prime6-3.5GB baseline

Radar2 Hydrogen (`contr%`, `contr/1k chars`, `chars/contr`, `unsupported%`) and d3 coverage baselines are from `reports/v5_contr_hydroW/radar2_metrics.json` (251 Hydrogen replies; `d3` = `qa_score_d3.py` 3-set mean correct-rate, see §6). Candidate columns show completed `qa_score_d3.py` (§6) and Gemini 4 Hydrogen (§7) 3-set means alongside local deterministic format metrics.

| Model | Contr. % | Contr/1k | Chars/Contr ↑ | Unsupport. % | d3 (3-set) | Det.: chars/part (mean) | crit2 ≤2000 | crit7 topics 3–6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prime6-3.5GB** (baseline) | **7.64%** | **2.23** | **449** | **0.14%** | **0.6980** | — | — | — |
| Prime4 | 9.04% | 2.90 | 345 | 0.12% | 0.6940 | — | — | — |
| Google Gemma 4 E4B Mobile | 9.17% | 2.79 | 358 | 0.29% | 0.6197 | — | — | — |
| Prime6-2GB (2.50 bpw) | 14.37% | 4.44 | 225 | 0.56% | 0.6145 | — | — | — |
| Nvidia Nemotron 3.5 Bolt 4GB | 14.49% | 3.22 | 310 | 1.21% | 0.5930 | — | — | — |
| **MiniCPM5-15B-A2.5B** Q8_0 no_think | 21.46% | 3.08 | 324 | 0.05% | 0.6956 | 1898 (median 1780) | 33/54 | 46/54 |
| **Olala-v1.0-summarise** BF16 disabled | 22.43% | 5.61 | 178 | 24.97% | 0.0828 | 773 (median 401) | 45/54* | 32/54 |

\* Olala crit2 passes trivially on stub/loop outputs (<2000 chars); interpret with chars/emptiness metrics.

## 3. Per-domain deterministic breakdown

### MiniCPM5 (no_thinking, n=54)
| Set | n | chars mean | crit2 | crit7 | anchors/part | valid-anchor rate | colon-proper anchors | zh ratio | simp/part | unsup-numbers/part† |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msdev | 10 | 1536 | 9 | 9 | 31 | 1.00 | 99.3% | 0.87‡ | 0.2‡ | 0.7 |
| q12 | 24 | 2186 | 10 | 19 | 42 (scorer) | 1.00 | 82.1% | 0.83‡ | 16.4‡ | 23.9 |
| ali20 | 20 | 1734 | 14 | 18 | 132 | 1.00 | 20.5% | 0.87‡ | 0.6‡ | 0.2 |
| **All** | 54 | 1898 | 33 | 46 | 73 | 1.00 | 44.4% colon / 28.3% `_` / 27.3% `.` | 0.833 | 5.4 (strict set) | 10.8 |

‡ zh/simp here: anchor-stripped zh ratio (scorer) and expanded-pair simp counts (§5). † Unsupported-number counts are inflated by underscore/dot anchor variants (numbers inside `[2:09_33]`/`[7.34]` anchors are not matched as citations by colon-only regexes); treat q12/ali20 values as format artifacts, not hallucinated figures — see §5. No input truncation (0/54), no stuck reasoning, 0 empty; finish: stop 34 / length 20 (length-capped parts are the over-long q12/ali20 summaries).

### Olala (disabled, n=54; medium canary n=6 in §5)
| Set | n | chars mean | crit2 | crit7 | anchors/part | valid-anchor rate | zh ratio | simp/part‡ | finish length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msdev | 10 | 1328 | 6 | 6 | 17 | 0.80 | — | 18.0 | — |
| q12 | 24 | 722 | 21 | 15 | 18 | 0.04 | — | 33.8 | — |
| ali20 | 20 | 558 | 18 | 11 | 21 | 0.60 | — | 19.9 | — |
| **All** | 54 | 773 (median 401) | 45 | 32 | 19 | 0.389 | 0.766 | 2.1 strict / 18–34 expanded | 41/54 |

Olala repetition: dup-sentence ratio mean 0.375, max 12-gram repeat up to 705 (vs MiniCPM5 ≤6); 23/54 parts <300 chars (headings-only stubs); 18/54 parts with >6 `##` headings (loop-generated topic lists).

## 4. Inference speed / VRAM / mode summary
See §1 table. Both models served via llama.cpp on the same L4; decode ~54–58 tok/s. MiniCPM5 total generation 36.5 min for 54 parts; Olala disabled 45.7 min. No prompt truncation was needed at ctx 49152 for either model (longest prompts ~27k tokens MiniCPM5 / ~31k Olala est.).

## 5. Qualitative error analysis

**MiniCPM5 (no_thinking)**
- *Format:* Topic sections + 決定/待辦 present in 39/36 of 54; q12 long parts drift to bullet lists under topics (still anchored). Length overshoot is the main format failure (21/54 >2000 chars; max 3933 on a q12 part whose target range tops at ~2300).
- *Anchoring:* msdev near-perfect `[m:ss]` (99.3%); q12 mixes `[h:mm:ss]` with `[h:mm_ss]` (82.1% colon); ali20 heavily uses `[m_ss]`/`[m.ss]` (only 20.5% colon) — content anchors resolve to real transcript times (valid rate 1.00 under separator-insensitive matching), but downstream colon-only citers (judge_prose_d3 excerpt resolver) will mark many ali20 sentences uncited. This is a format-compliance defect vs Prime6-3.5GB, whose training enforces `[分:秒]`.
- *Language:* zh-TW dominant; simplified-character drift concentrated in q12 (16.4 simp chars/part expanded pairs vs 194.8 trad; msdev 0.2, ali20 0.6). Occasional ASR-error copying (homophone proper-noun errors from transcripts, e.g. 國發基金→國花基金 in one q12 part) — Hydrogen protocol counts faithful ASR copying as supported.
- *Numbers:* After anchor-format artifacts are accounted for, unsupported figures are rare (msdev 0.7/part, ali20 0.2/part by scorer). q12's high raw count (23.9/part) traces to underscore anchors `[2:09_33]`, not invented statistics (spot-checked).
- *Repetition:* none (max 12-gram ≤6, dup-sent ~0).

**Olala (disabled full; medium canary)**
- *Repetition loops (dominant failure):* Disabled mode repeatedly emits `## 主題N` heading ladders with near-identical sentences until the token cap (e.g. msdev canary part: 主題一…主題二十五+ all "外資空單…金融股仍強勢"), or bare template stubs (`## 主題名稱` … `## 決定 - -` repeated; 26–57 chars_no_cit). 41/54 finish=length.
- *Medium reasoning loops:* 4/6 canary finals empty (analysis channel consumes 4096 cap). The 2 completed medium finals are format-compliant on the surface (5 topics, anchors, 決定/待辦) but cover only the first ~2.5 min of a ~30 min program with fabricated specifics (invented company claims/stock picks not in transcript) — worse than empty for faithfulness scoring.
- *Anchoring:* When anchors appear they are colon-form (100%), but density/validity collapses on q12 (valid rate 0.04 by ±60 s matching; anchors largely missing or misplaced) and many parts have no resolvable citations.
- *Language:* Mixed zh-TW/zh-CN (expanded-pair simp 18–34/part all sets) with occasional English gloss insertions in disabled smoke outputs.
- *Numbers:* Scorer unsupported-number total 1883 is dominated by loop text and anchor artifacts; spot checks show invented/echoed figures inside loop repetitions rather than grounded reporting.

## 6. d3 coverage scoring

Scored with `eval/qa_score_d3.py --pe 0.3` (judge `d3-turbo-NVFP4`, local GPU) across all 43 complete meetings (`filtered_qa/`, merged `NL` candidates, 577 total non-trap questions, `0` unparsed). Note on protocol: the task description named `judge_prose_d3.py`, but the Radar2 `d3` constants (`Prime6-3.5GB`: `msdev 0.677`, `q12 0.682`, `ali20 0.735` → **`0.6980`** 3-set mean) are *coverage correct-rates* from `qa_score_d3.py`; `judge_prose_d3.py` is a sentence-level supported/contradicted/unsupported judge (different metric). This report uses `qa_score_d3.py` for direct comparability with the `Prime6-3.5GB` baseline; the prior Olala Colab pipeline (`run_colab_olala.sh` Phase F) used the same.

| Arm / Set | Meetings `n` | Questions `q` | Correct | Wrong | Abstain | Net | By third (1st / 2nd / 3rd) | Trap false | Unparsed |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Prime6-3.5GB** (baseline, 3-set) | — | — | **0.6980** | — | — | — | `msdev 0.677 / q12 0.682 / ali20 0.735` | — | — |
| MiniCPM5 — `msdev` | 10 | 133 | 0.6466 | 0.0000 | 0.3534 | 0.6466 | `0.7246 / 0.6000 / 0.5172` | 0.0000 (`0` traps) | 0 |
| MiniCPM5 — `q12` | 13 | 176 | 0.7386 | 0.0114 | 0.2500 | 0.7348 | `0.8090 / 0.7045 / 0.6279` | 0.0000 (`0` traps) | 0 |
| MiniCPM5 — `ali20` | 20 | 268 | 0.7015 | 0.0187 | 0.2799 | 0.6953 | `0.7815 / 0.6970 / 0.5904` | 0.0000 (`0` traps) | 0 |
| **MiniCPM5 — 3-set mean** | **43** | **577** | **0.6956** | **0.0100** | **0.2944** | **0.6922** | — | **0.0000** | **0** |
| Olala — `msdev` | 10 | 133 | 0.0226 | 0.0000 | 0.9774 | 0.0226 | `0.0145 / 0.0286 / 0.0345` | 0.0000 (`0` traps) | 0 |
| Olala — `q12` | 13 | 176 | 0.1364 | 0.0057 | 0.8580 | 0.1345 | `0.1798 / 0.0227 / 0.1628` | 0.0000 (`0` traps) | 0 |
| Olala — `ali20` | 20 | 268 | 0.0896 | 0.0075 | 0.9030 | 0.0871 | `0.1176 / 0.0606 / 0.0723` | 0.0000 (`0` traps) | 0 |
| **Olala — 3-set mean** | **43** | **577** | **0.0828** | **0.0044** | **0.9128** | **0.0814** | — | **0.0000** | **0** |

## 7. Hydrogen contradiction judging (Radar2 protocol)

Completed `92/92` chunks (`2,785` units written, `0` missing) via the Gemini Web task bridge (`Gemini 4 Hydrogen`, `verdicts.jsonl`), aggregated with a local helper (`finalize_metrics.py`, not committed) using the `minor -> supported` mapping matching `radar2_metrics.py` / `judge_hydrogen.py`. Units were extracted via `judge_prose_tx.sentences` (`SPLIT_SEMI/CITE`) on merged raw prose:
- **MiniCPM5 (`no_thinking`):** `43/43` meetings judged (`0` zero-unit meetings; `1,717` total units).
- **Olala (`disabled`):** `35/43` meetings judged (`1,068` total units) + **`8` zero-unit meetings** where Olala emitted heading-only/empty stubs (`4` `msdev`: `moneyshow_20260703`, `moneyshow_20260709`, `moneyshow_20260722`, `moneyshow_20260824`; `4` `ali20`: `alimeeting_R0014_M0092`, `alimeeting_R0020_M0184`, `alimeeting_R1019_M1954`, `alimeeting_R2108_M3199`).

| Arm / Scope | Meetings judged | Units | Chars | Contr. | Contr. % | Contr/1k | Chars/Contr ↑ | Unsup. % | `minor` raw | `anchor_ok` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prime6-3.5GB** (3-set mean) | — | — | — | — | **7.64%** | **2.23** | **449** | **0.14%** | — | — |
| MiniCPM5 — `msdev` | 10/10 | 245 | 16,411 | 57 | 23.27% | 3.47 | 288 | 0.00% | 38 | 96.3% |
| MiniCPM5 — `q12` | 13/13 | 840 | 63,299 | 158 | 18.81% | 2.50 | 401 | 0.00% | 58 | 94.6% |
| MiniCPM5 — `ali20` | 20/20 | 632 | 42,978 | 141 | 22.31% | 3.28 | 305 | 0.16% | 95 | 92.1% |
| **MiniCPM5 — 3-set mean (Radar2)** | **43/43** | **1,717** | **122,688** | **356** | **21.46%** | **3.08** | **324** | **0.05%** | **191** | **93.9%** *(pooled)* |
| MiniCPM5 — Overall pooled | 43/43 | 1,717 | 122,688 | 356 | 20.73% | 2.90 | 345 | 0.06% | 191 | 93.9% |
| Olala — `msdev` | 6/10 | 245 | 11,591 | 94 | 38.37% | 8.11 | 123 | 9.39% | 65 | 68.6% |
| Olala — `q12` | 13/13 | 500 | 16,105 | 78 | 15.60% | 4.84 | 206 | 29.60% | 34 | 49.2% |
| Olala — `ali20` | 16/20 | 323 | 11,098 | 43 | 13.31% | 3.87 | 258 | 35.91% | 41 | 51.7% |
| **Olala — 3-set mean (Radar2)** | **35/43** | **1,068** | **38,794** | **215** | **22.43%** | **5.61** | **178** | **24.97%** | **140** | **54.4%** *(pooled)* |
| Olala — Overall pooled | 35/43 | 1,068 | 38,794 | 215 | 20.13% | 5.54 | 180 | 26.87% | 140 | 54.4% |

## 8. Artifacts and reproducibility

Committed with this report (lightweight aggregates only):
- [`reports/minicpm5_olala_benchmark/final_metrics.json`](../reports/minicpm5_olala_benchmark/final_metrics.json): Hydrogen contradiction/unsupported metrics and `qa_score_d3.py` coverage per set and 3-set mean, for both candidates.
- [`reports/minicpm5_olala_benchmark/deterministic_metrics_all.json`](../reports/minicpm5_olala_benchmark/deterministic_metrics_all.json): per-part deterministic format metrics (chars, topic count, anchors, repetition, finish reason, ...) for `minicpm5/no_thinking`, `olala/disabled` and the `olala/medium` canary.

Not committed (large or scratch-only): per-part raw generations incl. reasoning traces, the 92 Hydrogen dispatch chunks and `verdicts.jsonl` (2,785 verdicts), the six per-arm/set `qa_score_d3.py` outputs, and Colab job logs.

Baseline numbers for `Prime6-3.5GB`, `Prime4`, `Google Gemma 4 E4B Mobile`, `Prime6-2GB` and `Nvidia Nemotron 3.5 Bolt 4GB` come from [`reports/radar2_report.md`](../reports/radar2_report.md) and `reports/v5_contr_hydroW/radar2_metrics.json`.

Constraints honored: no `data/v6test/` access anywhere; no local GPU used during Colab inference; the Colab session was released before scoring (§1); `qa_score_d3.py` ran on a local GPU that was otherwise idle.
