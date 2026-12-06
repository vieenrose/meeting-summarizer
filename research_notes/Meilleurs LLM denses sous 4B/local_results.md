# Local results: dense models under 4B on long meeting summarization

Collected 2026-11-06 from the project memory files only (`~/.claude/projects/-home-luigi-meeting-summarizer/memory/`). No web search. I did not re-check the numbers against `reports/` or `runs/`, so every figure is what the memory says. Paths in the Source column are memory files.

## Main conclusions

- **There is no single ranking.** The groups below differ in pipeline, judge, unit scored or dev set. Compare inside a group only.
- **The best measured under-4B result is Gemma-4-E4B OPD1 (agent, fine-tuned): about 8-12 % contradicted, coverage 0.68-0.97 depending on judge and domain, 2.97 GB warm on the Reno7.** E4B's real parameter count is not in memory and it may sit at the 4B limit (see Scope).
- **The clearly-under-4B leader is Gemma-4-E2B OPD1:** about 12-19 % contradicted, 1.26 GB warm.
- **Best one-pass result:** LFM3-1.7B p500f1 at 31/26/40 % contradicted (MS-dev/q12/ali20). The zero-shot LFM3 score of 18 % on MS-dev has not had a copy check.
- **The K2-Horizon-0.9B result is strong but was never tested on MS-dev with the same setup.** It reached 10-13 % on h38 (notes/minutes, Q8), and the user dropped K2 after dense human-gold coverage came in at 0.31-0.44.

## Scope and conventions

- **Parameters:** these are the nominal name unless marked "body", because memory holds few real counts.
  - E2B and E4B counts are not in memory. **E4B may be at or over the 4B limit; check before treating it as "under 4B".**
  - Qwen3.5-4B and Bonsai-4B are also at the limit, and are kept as boundary references.
- **Excluded:**
  - Over 4B or not dense: Qwen3.8-27B, Gemma-31B/26B/12B, Bolt-74B, Bonsai-9B, LFM2.5-8B-A1B, Edge0.
  - They appear only as references where noted.
- **Domains:** triples are always written **MS-dev / q12 / ali20**. Some source memories use another order; I reordered them and flag this where it matters.
  - MS-dev: 10 MoneyShow episodes, about 18k-token prompt, human gold.
  - q12: IVOD, `split_rt_quick12`, 13 sessions despite its name, long (50-64k tokens for one-pass).
  - ali20: 20 AliMeeting sessions.
  - h38: 38 held-out IVOD sessions.
- **Judges:**
  - G31 = Gemma-4-31B.
  - Haiku = Claude Haiku CLI at low effort.
  - GLM = glm-5.3-flash.
  - "n/s" = the memory does not name the judge. Most n/s evals of that period used the :8700 judge, which is probably G31, but that is my inference.
- **Phone memory:** peak RSS unless stated. "file" means a file size, not RSS, and "-" means not in memory.

## A. Agent pipeline (reading agent, windowed notes), recent harness

### A1. Three-domain comparison, Haiku judge (the most comparable group)

DEPLOY4K-type harness, contradiction per sentence against the transcript.

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted MS/q12/ali | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-E4B OPD1 | ~4B nominal | FT | Agent 4k, LiteRT | MS/q12/ali | Haiku nj25 | 11/10/12 | MS 0.68 | 2.97 GB warm, 3.01 cold (Reno7) | 2026-10-17 | lfm3-1.7b-screen, lfm3-onepass-ft, mobile-fused-engine |
| Gemma-4-E2B OPD1 | ~2B nominal | FT | Agent 4k, LiteRT | MS/q12/ali | Haiku nj25 | 18/14/12 | - | 1.26 GB warm, 1.48 cold (Reno7) | 2026-10-17 | lfm3-1.7b-screen, mobile-fused-engine |
| LFM3-1.7B QAD Q4_0 | 1.7B | ZS | Agent 4k, llama.cpp | MS/q12/ali | Haiku nj25 | 22/20/29 | - | - | 2026-10-29 | lfm3-1.7b-screen |
| LFM3-1.7B sft1 | 1.7B | FT | Agent | MS/q12/ali | Haiku (implied) | 22/28/30 | - | - | 2026-10-30 | lfm3-1.7b-screen |
| LFM3-1.7B opd1 | 1.7B | FT | Agent | MS/q12/ali | Haiku (implied) | 32/24/27 | - | - | 2026-10-30 | lfm3-1.7b-screen |
| LFM3-1.7B sft2 | 1.7B | FT | Agent | MS/q12/ali | Haiku (implied) | 33/23/29 | - | - | 2026-10-30 | lfm3-1.7b-screen |
| Bolt-E4B BF16 Q4_0 | ~4B nominal | ZS | Agent, GGUF | MS/q12/ali | lfm3_eval protocol (Haiku implied) | 10/13/16 | - | - | 2026-10-30 | bolt-e4b-ft |
| Bolt-E4B LiteRT int4 b32 | ~4B nominal | ZS | Agent 4k, LiteRT CPU | MS/q12/ali | as above | 14/11/15 | - | - | 2026-10-31 | bolt-e4b-ft |
| Bolt-E4B LoRA SFT | ~4B nominal | FT | Agent | MS/q12/ali | as above | 20/21/17 | - | - | 2026-11-01 | bolt-e4b-ft |

- **LFM3 fine-tuning:** no gain over zero-shot, with about half the notes.
- **Bolt-E4B:** closed by the user on 2026-11-01. SFT degraded it, and OPD1 stays.

### A2. OPD1 in its own report (judge not named)

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted MS/q12/ali | Coverage MS/q12/ali | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-E4B OPD1 | ~4B nominal | FT | Agent + S5 conversion | MS/q12/ali | n/s | 11.7/9.2/7.8 | 0.76/0.97/0.91 | 2.97 GB warm | 2026-10-17 | opd-onpolicy-distill |
| Gemma-4-E2B OPD1 | ~2B nominal | FT | Agent + S5 conversion | MS/q12/ali | n/s | 19.2/13.9/13.8 | 0.74/0.98/0.88 | 1.26 GB warm | 2026-10-17 | opd-onpolicy-distill |

OPD1 still fails the stop criterion on MS-dev contradiction (both models) and on E2B MS-dev coverage (ft-loop-stop-criterion: coverage at least 0.75, contradiction at most 10 % E4B / 15 % E2B). OPD round 2 was null, and OPD1 was kept.

### A3. q12 and h38 screens, 2026-10 (n/s or G31 judge, scores notes or minutes)

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-E4B v1 | ~4B nominal | FT | Agent 4k, forked engine | q12 | G31 | 11 % notes | 0.93 | 2.97 GB warm | 2026-10-04 | mobile-fused-engine |
| E4B v8strict | ~4B nominal | FT | Agent 4k | q12 | G31 (implied) | 11 | 0.94 | same | 2026-10-04 | mobile-fused-engine |
| E4B v9 | ~4B nominal | FT | Agent 4k | q12 | as above | 9 | 0.88 | same | 2026-10-04 | mobile-fused-engine |
| E4B DPO1 / DPO2 | ~4B nominal | FT | Agent 4k | q12 | as above | 9 / 10 | 0.88 / 0.85 | same | 2026-10-05 | mobile-fused-engine |
| E4B LoRA soups d1h / d2h | ~4B nominal | FT | Agent 4k | q12 | as above | 9 / 9 | 0.90 / 0.91 | same | 2026-10-05 | mobile-fused-engine |
| E4B GRPO r6 / r12 | ~4B nominal | FT | Agent 4k | q12 | as above | 10 / 10 | 0.89 / 0.88 | same | 2026-10-06 | mobile-fused-engine |
| Gemma-4-E2B v11 Q4_0 | ~2B nominal | FT | Agent 4k | q12 | n/s | 16 | 0.82 | - | 2026-10-05 | contradiction-root-causes |
| Qwen3.5-2B LoRA | 2B | FT | Agent 4k | q12 | n/s | 19 (unsupported 10) | 0.94 | - | 2026-10-05 | edge-compat-2b-screen |
| LFM2.5-2.6B LoRA (template fixed) | 2.6B | FT | Agent 4k | q12, n=12 | n/s | 26 (unsupported 10) | 0.84 | - | 2026-10-05 | edge-compat-2b-screen |
| Gemma 3 270M arm a, GGUF | 270M (~100M body) | FT | Agent 4k | q12 | n/s | 56 | 0.72 | ~291 MB file (Q8_0) | 2026-10-07 | g3-270m-smoke-test |
| Gemma 3 270M a8q, LiteRT int8 QAT | 270M | FT | Agent 4k | q12 | n/s | 58 | 0.64 | 290 MB file | 2026-10-07 | g3-270m-smoke-test |
| K2-Horizon-0.9B trad, Q8_0 | 0.9B | FT | Agent 4k | q12 | n/s | 28 | 0.82 | - | 2026-10-07 | k2-horizon-plan |
| K2 CPT + SFT, Q8_0 | 0.9B | FT | Agent 4k | q12 | n/s | 25 | 0.89 | - | 2026-10-07 | k2-horizon-plan |
| K2 CPT, Q8_0 | 0.9B | FT | Agent 4k | h38 | n/s | 29 | 0.87 | - | 2026-10-07 | k2-horizon-plan |
| K2 dpo-big, Q8_0 | 0.9B | FT | Agent 4k | h38 | n/s | 16 | 0.90 | - | 2026-10-07 | k2-horizon-plan |
| K2 dpo-big, LiteRT int4 QAT | 0.9B | FT | Agent 4k | h38 | n/s | 23 | 0.92 | - | 2026-10-08 | k2-horizon-plan |
| K2 r16 N, Q8 (published) | 0.9B | FT | Agent 4k | h38 | n/s | 13, rerun 10-12 | 0.92, rerun 0.89 | 821 MB file (a different K2 checkpoint, MLX 4-bit) | 2026-10-11 | k2-horizon-plan |
| MiniCPM5-1B LoRA | 1B | FT | Agent | IVOD-38 | n/s | 50 minutes, 24 prose | 0.68 | - | 2026-10-01 | small-students-2026-10-01 |
| Granite-4.0-350M | 350M | FT | Agent | IVOD-38 | n/s | 59 minutes | 0.26 | - | 2026-10-01 | small-students-2026-10-01 |

- **Verdicts:**
  - E4B v9, DPO, soups and GRPO were all rejected for coverage below the 0.92 bar, and v1 stayed.
  - Qwen3.5-2B and LFM2.5-2.6B were both rejected, and the route was closed.
  - The 270M is a smoke-test model only and is never to be presented as deployable.
  - MiniCPM5-1B and Granite-350M were judged not usable.
- **K2 is superseded:** the user dropped it on 2026-10-13 (k2-dropped). Against human gold on dense content, K2 notes reached 0.31-0.44 versus about 0.58 for E2B/E4B.

### A4. Gemma-4-E2B Q4_0 line and bake-off (G31 judge, 2026-09)

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| E2B QAT Q4_0, harness v0 | ~2B nominal | ZS | Agent | 10 held-out IVOD | G31 | notes 17, minutes 21 | 0.77 | - | 2026-09-29 | realtime-agent-direction |
| E2B, harness v3x | ~2B nominal | ZS | Agent | 10 held-out | G31 | minutes 18 | 0.91 | - | 2026-09-29 | realtime-agent-direction |
| E2B FT ep0, v3x | ~2B nominal | FT | Agent | 10 held-out | G31 | notes 17, minutes 19 | 0.93 | - | 2026-09-29 | realtime-agent-direction |
| E2B FT ep0, deployment config, 8k | ~2B nominal | FT | Agent 8k | 38 held-out | G31 | minutes 18 | 0.92 | GGUF RSS not stored | 2026-09-30 | realtime-agent-direction |
| E2B v8 Q4_0 | ~2B nominal | FT | Agent | IVOD-38 | n/s | minutes 18 | 0.94 | - | 2026-10-01 | quant-check-no-qat |
| E2B v8 f16 | ~2B nominal | FT | Agent | IVOD-38 | n/s | minutes 24 | 0.92 | - | 2026-10-01 | quant-check-no-qat |
| MiniCPM5-2B | 2B | ZS | Agent | 10 held-out | G31 | not stored | 0.33 | - | 2026-09-29 | realtime-agent-direction |
| Qwen3.5-2B | 2B | ZS | Agent | 10 held-out | G31 | not stored | 0.29 | - | 2026-09-29 | realtime-agent-direction |
| LFM2.5 candidates | 1.2-2.6B | ZS | Agent | 10 held-out | G31 | not stored | at most 0.12 | - | 2026-09-29 | realtime-agent-direction |

Live phone test (Reno7, llama.cpp, 8k): a 2 h 08 meeting ran at 1x with median lag 67 s.

### A5. E2B/E4B "RC" stages, MS-dev only (G31 judge)

These runs score coverage and recall only, with no contradiction rate. They show that the list cap, not the model, was the limit.

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| E4B RC, notes only | ~4B nominal | FT | Agent notes | MS-dev | G31 | - | 0.80 | - | 2026-10-14 | dense-list-cap-ceiling |
| E2B RC, notes only | ~2B nominal | FT | Agent notes | MS-dev | G31 | - | 0.76 | - | 2026-10-14 | dense-list-cap-ceiling |
| E4B RC, list cap 30, no overview | ~4B nominal | FT | Agent + code list | MS-dev | G31 | 1 % vs notes (not vs transcript) | 0.75 | - | 2026-10-14 | dense-list-cap-ceiling |
| E4B RC, deployed cap 12 | ~4B nominal | FT | Agent + code list | MS-dev | G31 | - | 0.46 | - | 2026-10-14 | dense-list-cap-ceiling |

### A6. Share of all statements by error class (IVOD-38)

From `contradiction_types.py`. These shares come from a separate report, and I did not add them up because other small classes exist.

| Model | Binding | Attribution | Outcome inversion |
|---|---|---|---|
| Gemma E2B v8 | 4.8 | 4.1 | 3.9 |
| Qwen3.5-0.8B | 13.1 | 6.5 | 6.0 |
| MiniCPM5-1B | 19.8 | 13.1 | 6.1 |
| LFM2.5 (size not stated, screen limited to at most 1.2B) | 20.5 | 8.3 | 7.6 |
| Gemma-3-1B | 20.5 | 11.5 | 6.3 |
| Hunyuan-0.5B | 18.4 | 11.0 | 8.4 |
| Reference: Qwen3.8-27B teacher | 2.4 | 2.9 | 2.2 |

Source: contradiction-root-causes (2026-10-02). Binding errors shrink with model capacity.

## B. One-pass pipeline (whole transcript in a single prompt)

### B1. LFM3 and Bonsai on MS-dev, list-style output

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| LFM3-1.7B QAD Q4_0 | 1.7B | ZS | One-pass, 20k ctx | MS-dev | Haiku | 18 % (14.5/session) | 0.70 | 2.24 GB VmHWM (A53, llama.cpp fork, KV q4_0) | 2026-11-02 | lfm3-onepass-ft |
| Bonsai 2B | 2B ternary | ZS | One-pass | MS-dev | Haiku | 20 | 0.69 | - | 2026-11-02 | lfm3-onepass-ft |
| Bonsai 2B | 2B ternary | ZS | One-pass, 256k | MS-dev | GLM | 19-20 (unsupported 20-25) | 0.76 | - | 2026-10-25 | bonsai2-onepass-cpu |
| Bonsai 4B | 4B ternary | ZS | One-pass, 256k | MS-dev | GLM | 19-20 (unsupported 20-25) | 0.70 | - | 2026-10-25 | bonsai2-onepass-cpu |

- **Agent comparators for these rows:** E4B OPD1 reached 11 % / 0.68 under Haiku and 11 % / 0.73 under GLM.
- **Bonsai on long meetings:** q12 (50-64k tokens) coverage was 0.43 versus 0.96 for E4B OPD. The memory does not say which Bonsai size this is.
- **Bonsai verdict:** the user called it not competitive. Judging stopped before ali20.
- **LFM3 one-pass timing on the A53:** 33 min total for 18.3k tokens (prefill 12.3 tok/s, decode 4.0 tok/s).

### B2. LFM3 one-pass prose training rounds (Haiku, `judge_prose_tx`)

Contradiction rate per sentence on final prose of about 500 tokens. This is a harder task than B1 and a different output format, so do not compare it directly with B1 or section A.

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| p500f1 Q4_0 | 1.7B | FT | One-pass prose | MS/q12/ali | Haiku, retrieve-uncited | **31/26/40** (supported 47/49/49, order unclear) | - | ~2.24 GB expected, measured on the ZS build only | 2026-11-05 | lfm3-onepass-ft |
| p500c0 | 1.7B | FT | One-pass prose | dev (order unclear) | same round | 47/47/48 | - | - | 2026-11-05 | lfm3-onepass-ft |
| p500a (154 rows) | 1.7B | FT | One-pass prose | selection, 12 sessions, ms/ali/ivod | Haiku | ms 48, ali 36, ivod 41 | - | - | 2026-11-03 | lfm3-more-data |
| p500b (324 rows) | 1.7B | FT | One-pass prose | selection | Haiku | ms 49, ali 55, ivod 79 | - | - | 2026-11-03 | lfm3-more-data |
| p500c (379 rows) | 1.7B | FT | One-pass prose | selection | Haiku | ms 46, ali 61, ivod 49 (ep0 34/53/46) | - | - | 2026-11-04 | lfm3-more-data |
| QAD Q4_0 | 1.7B | ZS | One-pass prose | selection | Haiku | ms 33, ali 35, ivod 29; **39-90 % uncited** | - | - | 2026-11-03 | lfm3-more-data |
| Zero-shot real summaries (9 of 40) | 1.7B | ZS | One-pass, 500F prompt | synth-dev | n/s | 28-32 | - | - | 2026-11-06 | lfm3-zero-shot-copies |
| Zero-shot copies (31 of 40) | 1.7B | ZS | One-pass, 500F prompt | synth-dev | n/s | 14-16, **artifact** | - | - | 2026-11-06 | lfm3-zero-shot-copies |
| p500f1 | 1.7B | FT | One-pass, 500F prompt | synth-dev | n/s | 31, 0/40 copies | - | - | 2026-11-06 | lfm3-zero-shot-copies |

- **Selection-split sweep (contradicted sentences over 12 sessions, not a percentage):**
  - p500f1 Q4_0: 89.
  - p500f1 BF16: 86.
  - 4-epoch run: 91/101/93.
  - On-policy DPO: 101.
- **p500f1 stays best.** The user said to stop DPO on 2026-11-06. An SFT run on synthetic targets (`lfm3_s2k`) was the next job, and memory holds no result for it.
- **Teacher reference (Qwen3.8-27B, 500F prompt):** 7/11/15 (MS/q12/ali).

## C. Map-reduce and older pipelines

### C1. Map-reduce, IVOD held-out (G31 judge, 2026-09)

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Contradicted | Coverage | Phone memory | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| MiniCPM5-2B SFT | 2B | FT | Map-reduce prose | 38 IVOD | G31, transcript | notes 16-17, prose 30 | 0.60 (gold-notes judge) | - | 2026-09-27/28 | v2-sft-run |
| MiniCPM5-2B evidence-first | 2B | FT | Map only | 38 IVOD | G31, 25 notes/session | 15 | - | - | 2026-09-28 | v2-sft-run |
| MiniCPM5-2B extractive | 2B | FT | Map only | 38 IVOD | G31, nj25 | 9 (gold 6) | - | - | 2026-09-29 | v2-sft-run |
| Gemma-4-E2B SFT | ~2B nominal | FT | Map only | 38 IVOD | G31 | 17 | - | - | 2026-09-28 | v2-sft-run |
| E4B reduce on MiniCPM5 notes + guard | ~4B + 2B | FT | Mixed map-reduce | 38 IVOD | G31 | 25 prose | 0.54 | - | 2026-09-29 | v2-sft-run |

The Gemma-4-E2B prose table from 2026-09-24/25 (coverage 0.23-0.54, errors/session) came from the old `judge_prose`, which judged against gold notes. The memory itself says that judge was wrong (2026-09-27), so **do not use those error counts.**

### C2. 2026-08 faith and inversion scale (not a contradiction rate)

Faith is a 0-5 judge score, invert is the share of meetings with an inversion. The sets mix English and clean Chinese. phone-reading-agent-plan calls the old 36-meeting set **not representative**.

| Model | Params | ZS/FT | Pipeline | Dev | Judge | Faith / invert | Cover | Memory (not on phone) | Date | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.8B (body 752M or 619M, see Discrepancies) | ZS assumed, memory does not say | Map-reduce 8k | n=20 | Gemma-4 | 4.60 / 5 % | 4.75 | 785 MB, RPi4 | 2026-08 | lfm25-base-family-decision |
| LFM2.5-350M notes_x5 | 346M body | FT | Windowed reduce 8k (memory also says "single-pass baseline") | n=20 | Gemma-4 | 2.90 / 55 % | - | 504 MB @16k, RPi4 | 2026-08-04 | lfm25-base-family-decision |
| LFM2.5-230M base | 162.6M body | ZS | Windowed reduce 4k (memory also says "single-pass baseline") | n=20 | Gemma-4 | 2.65 / 45 % | - | 417 MB @16k, RPi4 | 2026-08-04 | lfm25-base-family-decision |
| LFM2.5-230M records | 162.6M body | FT | Extract, compose | n=15 | Gemma-4-26B | 1.80 / 93 % | 1.93 | 417 MB | 2026-08-07 | lfm25-base-family-decision |
| LFM2.5-350M, 1.2B | 346M, 1,271M body | FT | Extract, compose | sweep | same | 1.88 / 81 %, 2.62 / 75 % | - | 504, 988 MB | 2026-08-07 | lfm25-base-family-decision |
| Qwen3.5-0.8B | 0.8B | ZS | Agent 8k | n=16 | Gemma-4-26B | 2.31 / 62 % | 2.06 | - | 2026-08-08 | reading-agent-validated |
| Qwen3.5-2B | 2B | ZS | Agent 8k | n=16 | same | 1.88 / 88 % | 1.94 | - | 2026-08-08 | reading-agent-validated |
| Qwen3.5-4B | 4B | ZS | Agent 8k | n=16 | same | 4.81 / 0 %, **superseded** | 4.56 | ~2.4 GB, RPi4 scale | 2026-08-08 | reading-agent-validated |
| Qwen3.5-4B | 4B | ZS | Agent 4k | n=36 | Gemma-4 | **4.25 / 17 %** (ASR 4.12 / 25 %) | - | same | 2026-08-09 | agent-distillation-status |
| 0.8B student v2 | 0.8B | FT | Agent 4k | n=36 | Gemma-4 | 2.78 / 47 % (ASR 2.25 / 50 %) | - | - | 2026-08-09 | agent-distillation-status |

## D. Compression pass on top of the agent (retention, not contradiction)

| Model | Pass | Dev | Judge | Retention | Length ratio | Date | Source |
|---|---|---|---|---|---|---|---|
| E4B OPD1 | c1 | MS/q12/ali | n/s | 0.89/0.84/0.90 | 0.91/0.89/0.89 | 2026-11-01 | bolt-e4b-ft |
| Bolt-E4B | c1 | MS/q12/ali | n/s | 0.84/0.85/0.87 | 0.96/0.92/0.92 | 2026-11-01 | bolt-e4b-ft |
| E4B OPD | c0, ratio 0.5 | MS-dev | GLM | 0.80, coverage 0.73 to 0.67 | -25 % chars | 2026-10-27 | final-compression-pass |
| E2B OPD | c0, ratio 0.5 | MS-dev | GLM | 1.00, simply copies | about -2 % | 2026-10-27 | final-compression-pass |
| E2B C3 (DPO) | r2 | MS-dev | Haiku + Sonnet | 0.870 to 0.901 | not stored | 2026-10-28 | final-compression-pass |

Median summary length before compression: MS-dev 2.6-2.9k chars, ali20 1.7k, q12 5.0k (E4B) / 6.5k (E2B), max 9k. **So agent results come with much longer outputs than the one-pass 500-token prose in B2.**

## Why results are not comparable

1. **Pipeline.** Agent output is long note lists (up to 9k chars). One-pass prose in B2 is about 500 tokens. Merging is where errors appear: reduce roughly doubled contradictions in v2-sft-run (notes 16 %, prose 30 %). A lower agent rate does not prove that the model would do better at the same target.
2. **Judge.** The same model and set move with the judge. E4B OPD1 MS-dev coverage is 0.76 in opd-onpolicy-distill, 0.73 under GLM and 0.68 under Haiku. Gemma-31B and Haiku agree on only 0.69 of units, with symmetric biases (haiku-cli-helper). Haiku test-retest is 0.88 (go-judge-bakeoff).
3. **Unit scored.** Notes, minutes, prose sentences and "supported vs notes" are different things. For example, MiniCPM5-1B scores 50 % on minutes and 24 % on prose in the same run.
4. **Gold source for coverage.** IVOD gold is coarse and teacher-written (about 0.3 points per 10 min). MoneyShow gold is human (about 5.9 per 10 min). This explains 0.9 versus below 0.4 on the same models (dense-list-phase0), so high q12 coverage says little about detail.
5. **Noise.**
   - ali20: differences under about 8 pts are noise (quant-check-no-qat).
   - q12: about ±4 pts (mobile-fused-engine).
   - IVOD-38: 1-2 pts.
   - Single K2 q12 readings were refuted by h38, and the memory warns never to trust q12 for quant decisions.
6. **Quantization and runtime.** Q8 GGUF, Q4_0 GGUF, LiteRT int4 and BF16 are mixed across rows. K2 int4 cost about 7 pts on h38. Bolt moved from 10/13/16 to 14/11/15 between GGUF and LiteRT.
7. **Memory measurements.** Reno7, A53 and RPi4 are different devices, runtimes (LiteRT 4k vs llama.cpp 20k) and contexts. File sizes are not RSS. The 848 MB LFM3 LiteRT int4 file (third-party port, logit cosine 0.888 versus fp32 0.9997) has no RSS figure in memory.
8. **Length.** The user's target is about 2 h meetings (lfm3-target-2h-meetings).
   - At the stated 389 tok/min, an 18k-token MS-dev prompt is about 47 min (my calculation). Ali is at 616 tok/min, and its duration is not stored.
   - Only IVOD is near or above the target (47k-token median). **The LFM3 phone memory figure at 18.3k tokens does not cover a 2 h meeting.**
   - The one-pass memory cap discussed is 32k, and IVOD median exceeds it.
   - The target language is zh-TW mixed with English. No under-4B dev result in memory targets mixed-language meetings.

## Superseded or contradicted results

| Claim | Status | Source |
|---|---|---|
| LFM3 zero-shot "best" one-pass score | **Artifact.** 31/40 synth-dev outputs copy the transcript, and real summaries score 28-32 % | lfm3-zero-shot-copies |
| LFM3 no-go (2026-10-29) | Overridden by the user the same day. llama.cpp is acceptable, and a LiteRT port exists | lfm3-1.7b-screen |
| LFM3 FT "stop" recommendation (2026-10-30) | Agent recommendation. The user then redirected FT to one-pass (2026-11-02) | lfm3-1.7b-screen, lfm3-onepass-ft |
| LFM3 500/1k list targets, g31 teacher | Outdated. Target is now prose with Qwen3.8-27B as teacher | lfm3-onepass-ft |
| Qwen3.5-4B 4.81 / 0 % | Inflated small set. Honest value 4.25 / 17 % | agent-distillation-status |
| Qwen3.5-0.8B map-reduce 4.60 / 5 % | Not re-measured on the honest set, treat as unverified. Faith is 3.73 with a Qwen judge versus 4.64 with Gemma-26B | agent-distillation-status, lfm25-base-family-decision |
| LFM2.5 as primary family | Justification refuted by measurement, then kept for the 230M by user directive (2026-08-07). Later work moved to E2B/E4B | lfm25-base-family-decision, realtime-agent-direction |
| `evidence_overlap` metric | Called a deceptive proxy, so ignore results relying on it | lfm25-base-family-decision |
| LFM2.5 2.6B first screen, and likely the 1.2B screen | First 2.6B run broken by a template bug. The earlier 1.2B screen is likely affected too | edge-compat-2b-screen |
| `judge_prose` against gold notes | Replaced by `judge_prose_tx`, as true facts counted as fabrications | v2-sft-run |
| K2 goals and plans | Dropped by the user 2026-10-13 | k2-dropped |
| Compression float exports | Broken, do not use | final-compression-pass |
| E2B "2.28 GB" | Superseded by fused engine, 1.26 GB warm | litert-memory-anatomy, mobile-fused-engine |
| E4B "at least 3 GB, does not fit" | Superseded by fused engine, 2.97 GB warm. Dropping tables reached 2586 MB VmHWM in a local build, not pushed | litert-memory-anatomy, mobile-fused-engine |
| Vendor claim that LFM3-1.7B beats E4B and Qwen3.5-4B on AA-LCR | Unverified by own eval. Own agent evals show the opposite direction for this task, under a different test | lfm3-1.7b-screen |

## Discrepancies between memory files (unresolved)

- **OPD1 rates differ.** E4B is 11/10/12 in lfm3-1.7b-screen and 11.7/9.2/7.8 in opd-onpolicy-distill. E2B is 18/14/12 versus 19.2/13.9/13.8. Probably different judges (Haiku versus an unnamed one), but memory does not confirm this. The E4B ali20 gap (12 vs 7.8) is within the stated ali20 noise.
- **p500f1 "31 %".** It appears as MS-dev in lfm3-onepass-ft and as synth-dev in lfm3-zero-shot-copies. These may be different measurements that happen to match.
- **Triple order.** The p500f student figure "31/40/26" follows the teacher line's MS-dev/ali20/q12 order, which I assumed. The supported triple (47/49/49) and p500c0 triple do not state an order.
- **"10-15 pts behind E2B OPD1"** (lfm3-1.7b-screen) does not fit the MS-dev gap (4 pts for sft1: 22 vs 18). It fits q12 and ali20 better.
- **Qwen3.5-0.8B body size** is 752M in one sentence and 619M in another of lfm25-base-family-decision.
- **Phone memory for the FT LFM3.** 2.24 GB was measured on the zero-shot build, and I found no FT measurement.
