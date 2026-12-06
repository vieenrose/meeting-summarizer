# LFM3-1.7B Q4 (QAT) one-pass prose summary, teacher Qwen3.8-27B — plan (2026-11-03)

## 1. Objective and acceptance
Student: LFM3-1.7B, deployed as Q4_0 GGUF on llama.cpp-lfm3 (phone, A53 reference device).
Task: whole zh-TW meeting transcript (timestamps + speakers) in ONE prompt → synthesized PROSE summary,
~500 tokens, 2-3 paragraphs grouped by topic, inline [m:ss] anchors. Prompt = `eval/onepass_summary.py --prose500`.
Teacher: Qwen3.8-27B NVFP4 (ninfer, local), chosen by user inspection 2026-11-03 over Gemma-4-31B/12B/26B, Muse-Glimmer-30B, Bolt.

Acceptance (every arm on MS-dev 10, q12 13, ali20 20; never trained on them, nor h38 / MoneyShow held-out):
| Metric | Target |
|---|---|
| Length | median 400-600 tok, ≥ 90 % of sessions in 300-700 |
| Contradicted sentences (Haiku `judge_prose_tx`) | ≤ 10 % MS-dev, ≤ 15 % q12/ali20 (FT-loop criterion), and ≤ teacher + 5 pts |
| Unsupported sentences | ≤ teacher + 5 pts |
| Coverage vs gold units (`judge_prose --units`, ms-gold-dev / w4000 / ali-gold) | ≥ 0.75 of teacher's coverage; report absolute |
| Anchors | ≥ 4 per summary, ≥ 95 % point to a transcript line within ±60 s of the claimed content (programmatic: anchor time exists in transcript) |
| Format | no bullet lists, no headings, zh-TW (no simplified chars beyond a small whitelist) |
| A53 time | prefill + decode ≤ meeting duration; RSS ≤ 3 GB at the supported max prompt |
| Q4 fidelity | Q4_0 vs BF16 of the same FT: Δ contradicted ≤ 3 pts, token KL on dev targets reported |

## 2. Data
- Sources (train only): MoneyShow 53, AliMeeting 217, IVOD 178 transcripts (`data/split_1ptrain_*.json`), `heldout_sessions()` assert in every trainer.
- Teacher targets: `runs/teacher/q38-p500-train-{ms,ali,ivod}` (running, `scripts/lfm3_p500_chain.sh`), dev references `runs/student/s5-*-q38p500`.
- Shape filter (`distill/build_onepass_rows_p500.py`): ≥ 4 anchors, 250-1100 chars, no list lines.
- Round 1 quality filter: Haiku `judge_prose_tx` on all train targets; drop targets with any contradicted sentence (or drop just those rows' bad sentences? no — whole row, prose must stay coherent). Expected cost ≈ 448 × ~10 sentences × $0.0009 ≈ $4.
- Scaling (round 2, only if round-1 SFT is data-limited, i.e. val loss still falling / train-val gap small):
  a. k = 3 teacher samples per transcript at T = 0.7 (different syntheses, same facts) → ×3 rows.
  b. Contiguous transcript windows (40-100 % of the meeting, ≥ 8k tokens) with their own teacher summary → length diversity and more rows; anchors stay true since timestamps are kept.
- No ASR correction anywhere (targets and inputs are raw ASR).
- Length budget for training rows: max-len 65 536 with `--drop-long` (log how many dropped; IVOD prompts reach ~54k).

## 3. Prompt / decoding (decided before training, zero-shot A/B on dev, 1 run each)
- A: current `PROMPT_PROSE_500` (instruction before transcript).
- B: same instruction repeated after the transcript (Liquid/Mistral advice for long context).
- Decoding: T = 0.1, top_k 50, repetition_penalty 1.1 vs current T = 0.2 + DRY.
Pick the winner on contradicted % + length compliance; the training prompt = winner (prompt is baked into SFT rows).

## 4. Stage 1 — SFT (BF16 LoRA)
- `distill/lfm3_sft.py`, base `/media/big-disk-2/lfm3/LFM3-1.7B`, LoRA r 32 all-linear, lr 1e-4, 2 epochs, accum 16, 2-GPU DDP, response-only loss, 8 val sessions; keep epoch checkpoints, choose by dev contradicted % (not val loss).
- Instruct mode, no thinking tokens (A53 decodes ~4 tok/s).

## 5. Stage 2 — Q4_0 quantization-aware step
1. PTQ baseline: merge → BF16 GGUF → Q4_0 (plain) and Q4_0 with imatrix from train transcripts; measure KL vs BF16 on dev targets + dev eval.
2. If PTQ Δ contradicted > 3 pts or KL > 0.1: QAT — continue training merged FT weights with fake-quant Q4_0 (block 32, symmetric, per-block absmax scale, STE) on all linear layers except embeddings/lm_head, loss = KL to the BF16 FT model's logits on teacher targets (self-distillation) + CE on targets, lr 1e-5, ~0.5 epoch. Export with exactly the llama.cpp Q4_0 rounding (verify bit-exact dequant on one tensor).
3. Alternative to compare if cheap: SFT LoRA directly on top of Liquid's QAD weights (dequantized Q4_0 as frozen base) so the LoRA learns around quant error; merge → requant.
Note: earlier LFM3 FT Q4 KL was 0.19-0.22 — QAT is expected to be needed.

## 6. Stage 3 — preference round (only if SFT+Q4 misses contradiction targets)
- On-policy: student Q4 generates k = 4 per train transcript (T = 0.7); Haiku `judge_prose_tx`; chosen = in length band with fewest contradicted+unsupported; rejected = most errors or out of band; skip ties.
- `distill/dpo_hf.py --lfm3` (RPO nll 0.2, label smoothing 0.1, β 0.1), then repeat the Stage 2 quant step on the DPO model.
- One round, then measure; a second round only if round 1 gains ≥ 2 pts (OPD round 2 was null before).

## 7. Evaluation and reporting
- Every arm: teacher q38p500, zero-shot QAD Q4_0, SFT BF16, SFT Q4 (PTQ), SFT QAT Q4, DPO QAT Q4 — on the 3 dev domains, same judge (Haiku), report per domain.
- Noise: ali20 ±8 pts, q12 ±2 (from quant-check memory) → do not claim gains below that; repeat ali20 with 2 seeds for the final pick.
- Final candidate: A53 timing on MS-dev (18k), a long IVOD (~35k+), check RSS; Reno7 optional.
- Show 3 samples to the user in the browser before any release; release (HF) only on explicit confirmation.

## 8. Device constraints / risks
- Long prompts: IVOD up to ~54k tokens → A53 prefill ≈ 73 min at 12.3 tok/s and KV memory beyond 3 GB. Define a supported max (e.g. 32k) and for longer meetings stream prefill during the meeting (incremental KV) — prefill time then hides behind the meeting; decode 500 tok ≈ 2 min.
- Training on 64k rows: OOM risk (earlier fallback to 49 152); expandable_segments set.
- Small data (≤ 448 rows): overfitting → epoch selection by dev metrics, round-2 scaling.
- Judge: Haiku only (GLM gone); Sonnet under quota rule only for a final spot-check.
- Teacher bias: Qwen's own contradictions get imitated → Stage-1 quality filter.

## 9. Order and cost
1. (running) teacher targets dev + train ≈ 1 h on 2 GPUs.
2. Prompt/decoding A/B zero-shot ≈ 1 h.
3. Haiku filter on train targets ≈ 30 min, ~$4.
4. SFT ≈ 3-5 h; eval + judge ≈ 1 h.
5. PTQ/QAT ≈ 3 h; eval.
6. DPO round (conditional) ≈ 6 h.
7. A53 timing (short test on device).

## 10. Revision after independent review (2026-11-03) — supersedes conflicting lines above
1. **Selection split**: all choices (epoch, decoding, quant variant, DPO go/no-go) on a selection split = lfm3_sft's 8 val sessions + ~12 more train sessions held out of SFT (Haiku). MS-dev/q12/ali20 touched once per final arm. The running chain's dev eval = round-0 baseline only.
2. **Metric**: contradicted % over ALL sentences + hard gate on uncited share (≤ teacher + 5 pts) — `judge_prose_tx` skips uncited sentences. Anchor gate = judge_prose_tx anchor-window verdicts, not "time exists".
3. **Data = rejection sampling in round 1**: k = 3-4 teacher samples/transcript (T 0.7), Haiku-judge all (~$15), keep the best (clean or least-bad) per transcript → all 448 sessions kept; leftover samples give teacher DPO pairs.
4. **Filters**: length band in tokenizer tokens (= acceptance band 300-700), list/heading detector covering `1、` `•` `（一）` `#`, shared with the §1 format check.
5. **Quant order**: (a) imatrix PTQ + q8_0 output/embedding mixes; (b) LoRA over dequantized QAD Q4_0 base (no new code) as primary arm; (c) QAT only if both miss — fake-quant must copy `quantize_row_q4_0_ref` (signed max, d = max/−8, q = clamp(round(x/d+8),0,15)). Measure with the deployed `-ctk/-ctv q4_0` KV and also q8_0 KV. Gate on Δ contradicted only (no KL gate).
6. **Context cap**: device max (target 32k) applies to training and eval too; longer meetings → window-sampled rows; dev sessions over the cap reported separately. Streaming prefill is a separate engineering item before claiming A53 on long meetings.
7. **DPO**: `dpo_hf.py --lfm3 --targets all-linear`, add `--max-len/--drop-long`, score completions only; budget ≥ 10 h.
8. **Decoding/prompt**: prompt B (instruction repeated after transcript) by default; decoding chosen after SFT on the selection split, 2 seeds.
9. **Coverage**: pass `--gold`/`--split` per domain (ms-gold-dev, w4000, ali-gold); relative-to-teacher criterion only (gold is note-style, abstract coverage capped).
10. **SFT**: save mid-epoch adapters; `--check` on a 54k row (template prefix stability).
11. **Noise**: judge one arm twice to measure Haiku variance before fixing thresholds; DPO round 2 only if gain holds on MS-dev + q12.

## 11. Device ceiling (user 2026-11-03)
Goal: raise the max meeting length T handled at t ≤ T; hard limits are the device context window and memory (KV, ~3 GB RSS), not speed. A53 model: t = prompt_tok/12.3 + 125 s; batch OK ≲60 min and <500 tok/min (MoneyShow ok 77/77, Ali 158/237, IVOD >2 h needs 32k+ prompts). Levers: streaming prefill during the meeting (leaves ~2 min decode), KV q4_0, context cap 32k for train/eval. Report acceptance per length bucket (<10k, 10-20k, 20-32k, >32k) with real A53 timing at 10/20/32k.

## 12. NO per-window / segmented prose (user 2026-11-03)
Rejected: one summary per window of T. Segmented prose brings back the original problem (too long, no help; see memory segmented-prose) that triggered this one-pass project. The deliverable stays ONE ~500-token summary per meeting. Meetings longer than the device ceiling are handled by the engineering levers in §11 (streaming prefill, KV q4_0, context cap), not by splitting the output; T stays open until measured on the A53.

## 13. Long meetings stay in training (user 2026-11-03)
Do NOT exclude sessions whose duration exceeds T / the 32k device cap. Training rows use --ctx 65536 (= SFT --max-len 65536): 244 rows vs 154 at 32k (over-ctx drops 100 → 10, those > 64k). Supersedes the training part of §10.6.

## 14. Revision after research (2026-11-05) — supersedes conflicting lines above
Source: `reports/Fine tuning LFM3 résumé réunions.md`. Target (user): zh-TW meetings mixed with English; one ~500-token 500F summary per meeting; long meetings stay; no ASR correction.

**Metrics.** Pair: supported and contradicted sentences per session, plus coverage. Rates, not counts. 95 % CI by session bootstrap, k=3 on dev. A gain in contradictions with fewer supported sentences is not a gain. Track contradictions by type (speaker, number, decision).

**Step 0, measurement** (`scripts/lfm3_dev500f_k3.sh`, `reports/lfm3_dev500f.txt`): zero-shot vs p500f1 on 500F, k=3, judge test-retest. If the zero-shot is at least as good, later rounds start from the instruct base.

**Step 1, data.**
- Conversion: s2twp rewrites ordinary words (程序→程式, 支持→支援, 文件→檔案, 项目→專案, 对象→物件). Fixed copies: `data/v2/transcripts_p` (from raw chunks, 5 571 words, 1 073 left in sessions whose counts do not match), `data/aishell4/transcripts_p`. AliMeeting sources and MoneyShow chunks are not on disk: unchanged for now. Dev baselines change with these copies: re-baseline teacher and best student before comparing.
- Prompt: add a rule to the next teacher round: English terms, names and acronyms stay as spoken, not translated. New prompt id, 500F stays for the chain in progress.
- Selection: per meeting, best of k, k larger on failure, repair per sentence; length band 400-600 tokens; log kept share by domain and length.
- Synthetic mixed meetings (user 2026-11-05), `scripts/synth_meeting.py`: fact sheet → sectioned spoken transcript with code-switching at 3 levels, gold time per fact, traps for binding errors (proposal not adopted, corrected number, opposite stances, similar numbers on different subjects). Uses: mixed dev with gold-based metrics, train rows, cheaper rejection against the fact sheet. Limit: a synthetic dev does not prove real-meeting quality; its text has no ASR noise, so report it apart. Next if the pilot is good: TTS + our ASR for real noise.
- Translated structure (to test): MeetingBank English meetings rewritten line by line to zh-TW with English terms kept: real discourse, long, facts unchanged. Raw MeetingBank is auxiliary at 10-20 % of rows with zh-TW targets. Mention its licence in any model card.
- Real mixed dev: no private meetings. COSCUP panels (CC BY per video, check each; English share to measure after ASR), SayIt/archive.tw (CC0, text only, mostly interviews). ASR (user 2026-11-05): X-ASR for text and Nemotron-3 Diarization for speakers, same stack as Prime Minutes (`nemo-x-asr-diarizer` + `Luigi/nemotron3-diar-plus-x-asr-gguf`). `scripts/xasr_transcribe.py` gives X-ASR text via sherpa-onnx; speaker labels wait for the composite build. The old `asr_streaming` parser is gone. COSCUP licence checked per video with yt-dlp: rSslfw8lceg, PWRUbfesGKc, -5WSvaSuTEk, 3QJN-zEsnug are CC BY. PWRUbfesGKc is 99.9 % English, so it is not the target mix. zh-TW TTS candidate for ASR noise on synthetic meetings: BricksDisplay/BreezyVoice-GGUF.

**Step 2, light SFT.** LoRA, 1-2 epochs, for format only. Cheap test: `[m:ss]` + speaker before each sentence (judge to adapt).

**Step 3, on-policy correction.** Whole-summary DPO (chain in progress) stays as the control arm. Main arm: masked DPO: `distill/repair_drafts.py` (Qwen repairs contradicted sentences) → Haiku re-check of the repairs → `distill/masked_pairs.py` → `distill/dpo_masked.py` (loss on edited sentences, per-token margin, 98k tokens, no length filter). Fresh data, 1 epoch per iteration, at most 3 iterations; a null round closes the branch.

**Step 4, bounded GRPO pilot**, only on plateau: learned judge, r32, LR 1e-5, 150-300 steps.

**Step 5, export.** Merge (compare logits after reload, transformers 5.21.1 is in the regression window of issue 50177), Q4_0, per-type check. QAT not a priority (BF16 86 vs Q4_0 89).

**Stop.** If contradiction stays above 25-30 % after step 0 and one masked DPO round, conclude a capacity limit and report it rather than add rounds.
