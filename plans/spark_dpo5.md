# Spark dpo5 — repair round, then RD readability DPO (rewritten 2026-11-10)

## Goal
Spark-X2.6 1.7B one-pass summariser (Q4_K_M GGUF) must beat agentic Gemma-4-E4B OPD on MS-dev (n=10), q12 (n=12), ali20 (n=20).
Bar (Haiku judge): contradicted 11/12/12 %, coverage .83/.98/.98.
User 2026-11-10: readability > length when they conflict → RD format (3–6 `## 主題` sections + `## 決定` + `## 待辦`,
400 + 600 chars/h, cap 2200) is the target; coverage is reported, not a gate.

## Corrected diagnosis (the first draft of this plan was wrong)
- dpo3 "7/7/6 %" is invalid: the model stopped emitting EOS. 36/42 dev outputs hit the 3000-token cap, padded with repeats
  and anchor spam; 12/42 are newline lists judged as one blob.
- Causes: EOS out of the DPO loss; chosen longer than rejected in 88 % of pairs; `cov()` counted every anchor of a sentence;
  duplicate supported sentences counted.
- Coverage gaps: q12 = cap truncation of a chronological list; ali20 = 2 degenerate sessions; msdev none.
- Prompt-only length control fails on dpo2 (asked 3000–4000 → ~1000 chars).
- Valid reference = dpo2: contr. 11/12/13 % (q38), cov .82/.46/.76, 0 cap hits.

## Stage A — dpo5a (running): repair from dpo2, 500F prompt
- Pairs `distill/spark_dpo_pairs2.py` on the existing dpo3s samples: degenerate samples (cap, ≥ 3 anchors/sentence, > 10 % dup,
  > 400-char piece) only as rejected; score = unique supported − 3·contr − unsup + 60·cov, cov = ½ window share (first anchor)
  + ½ worst quarter; contradiction is a constraint. 196 pairs, chosen longer in 53 %.
- Train `dpo_masked.py --eos-w 1`, lr 5e-5, 2 epochs (`scripts/spark_dpo5a.sh`); results in `reports/spark_dpo5.txt`.
- Read first: cap hits, duplicate share (`eval/summary_shape.py`); only then contradiction/coverage vs dpo2.
- Purpose: check that EOS loss + degenerate-as-rejected stops the runaway. It is not the deliverable.

### Stage A result (2026-11-10 04:19 UTC): failed twice
- dpo5a (`--eos-w 1`): 0 cap hits, but median 126/124/112 chars; coverage .03/.01/.11.
- dpo5b (`--eos-w 0.2 --eos-hinge 0.7 --noeos-w 1`): msdev 6/10 capped (3737 chars), q12 337 chars, ali20 681; contr. 5/11/10 %; cov .71/.35/.68.
- dpo5c (`--full-nll 1`, 1 epoch): msdev 5/10 capped, q12 544 chars, ali20 464; contr. 10/18/7 %; cov .62/.39/.65. No gain.
- dpo2 itself caps 5/10 on msdev (median 3509 chars): the moneyshow runaway is in the base, so no DPO arm on dpo2 can be
  judged against a clean msdev reference.
- Masked DPO does not hold the stop decision: one EOS token per row against a span-masked loss. No further 500F arm.
- Consequence for stage B: length is learned by the RD SFT (full sequence). The DPO stage adds a full-chosen NLL anchor
  (every token of the chosen incl. EOS, not only supported spans), a small DPO weight, 1 epoch, and a shape check on a
  10-session selection split after each epoch before any dev eval.

## Stage B — after the RD SFT model (revised 2026-11-10 06:00 UTC after the independent review)
Review verdict: do not run the DPO as first written. Order, cheapest decisive first:
- **B0 selection split.** One fixed split shared by all stages: 24–30 training sessions weighted to >= 1.5 h, 3 samples each;
  arms compared by paired session bootstrap. Dev sets touched once, for the winner.
- **B1 no training.** rdsft1 epoch 0/1 on the selection split and the peer's dev eval. Gates in order: cap hits 0, format
  valid >= 95 %, length/target 0.7–1.3, duplicates, then contradiction with CI. rd0 (dpo2 zero-shot RD) is already 14/13/8 %
  vs bar 11/12/12 %: if rdsft1 passes, no DPO.
- **B2 sample + judge (~2 h, both GPUs).** 8/session, T=0.7, `--prose-rd`, NO trim (trim_summary cuts the `- 無` tail: 5/10
  msdev rd0 outputs lost 待辦), flatten, judge. Report before any training: clean share, `- 無` share, chosen/rejected length
  ratio, number of clean-vs-clean length-matched pairs.
- **B3 SFT round 2 (preferred).** Format-valid samples inside the length band, flagged sentences deleted, union with the
  rdsft1 rows, retrain from the same base. Training prompt carries the real target length rounded to 100 (only 48/155
  rdsft1 targets are inside the ±100 band the prompt asks for); `rd_len` at inference. Approved by the user 2026-11-10 ("agree"). Limit: deletion teaches omission.
- **B4 DPO only if B3 misses on contradiction and >= 100 pairs exist.** Clean-vs-clean, |len_c − len_r| <= 15 %, both
  0.7–1.3× target; score = contradiction rate (no supported count, no cov bonus); headers, `- 無`, EOS out of the margin
  (NLL only); lr 1e-5, 1 epoch, NLL 0.2 + `--full-nll`; shape check on the selection split every half epoch.
- Data gap for the peer: 21 % of rdsft1 rows are >= 1.5 h (median 0.62 h) against a 2–3 h target.
- Sources: SamPO 2406.10957, LD-DPO 2409.06411, R-DPO 2403.19159 (DPO length bias); Iterative RPO 2404.19733 (NLL on
  chosen); Llama 3 2407.21783 (format/termination tokens masked, lr 1e-5).

### B1 result (2026-11-10 06:50 UTC)
- rdsft10 fails the shape gate: 0.35–0.45× target on moneyshow/ivod (also on its training sessions), q12 3/12 capped,
  selection split 17–29 % contradicted. Not quantization, not temperature: topics closed after 1–4 sentences.
- Shape grammar at inference (`--rd-grammar`, RD_SENT_CHARS=36): contr. 11/12/12 % (q38), cov .26/.75/.79, 0 capped.
- B2 now samples under the grammar (tag rdb2); B3 teaches the shape so that the grammar becomes optional.

## Stop
Contradiction ≤ bar on the 3 sets with valid format and 0 cap hits, or 2 rounds without gain → Q4 export check, phone memory/time.

## Risks
- Dev sets are small (ali20-size: ±8 pts).
- q38 judge overfitting → Haiku cross-check each round.
- RD length cap lowers coverage on q12 by design (accepted by the user).

### Plan arm rdsft2p (user request 2026-11-10 07:30 UTC)
- Thinking with a 512-token budget on rdsft10 (trained without thinking): no gain on the 6 uncapped msdev sessions (13 % vs 12 %), 4/10 capped.
- Arm: same rows as rdsft2, each target starts with a code-built line `# 計畫：主題（起–迄）；…` (`onepass_summary.rd_plan`), prompt
  `PROMPT_PROSE_RD_PLAN`; inference `--rd-plan` saves the line as `plan` and removes it from `prose`. Script `scripts/spark_rd_sft2p.sh`,
  starts after "rdsft2 DONE". Compare rdsft2p vs rdsft2 (only difference = plan line): shape, contradiction, coverage on the 3 dev sets.

### B3 result (2026-11-10 12:10 UTC, q38 judge; contradicted MS-dev/q12/ali20, coverage)
| model | grammar | contradicted | coverage | len/target |
|---|---|---|---|---|
| rdsft10 (round 1) | yes | 11/12/12 % | .26/.75/.79 | – |
| rdsft1p1 (round 1 + plan) | yes | 10/12/10 % | .46/.64/.78 | .94/.99/1.12 |
| rdsft21 (round 2) | yes | 13/15/10 % | .36/.64/.70 | – |
| rdsft2p1 (round 2 + plan) | yes | 10/12/7 % | .41/.57/.68 | .89/1.11/1.07 |
| rdsft2p1 | no | 10/32/10 % | .21/.58/.76 | .50/.55/.75, q12 2 capped |
| rdsft2p0 | yes | 14/15/10 % | .31/.65/.68 | .76/.99/1.03 |
- Round-2 on-policy rows (140, len/target median .77) do not teach the shape and lower coverage: B3 is closed without gain.
  Cause (mine): filtered on-policy rows are short and deletion teaches omission.
- The plan line is the only lever that helped (rdsft1p1 vs rdsft10); the grammar stays a deployment requirement.
- Best model so far: rdsft1p1 + grammar. Contradiction is at the q38 bar; Haiku cross-check and same-judge E4B still owed.
- Dense meetings (user 2026-11-10: longer is fine if readable): `RD_LEN_SCALE`, `RD_TOPICS`, `RD_TOPIC_DIV`; x1.5 on rdsft21 gives
  MS-dev cov .50 at 8 % but 3 topics x 9 sentences reads badly → "more topics" arms in `reports/spark_rddense.txt`.
- Haiku cross-check (2026-11-10 12:33) of rdsft1p1 + grammar: contradicted 8/13/11 % (bar 11/12/12 %): at the bar, q12 1 pt above
  (noise ±2 at best); coverage stays far below the bar (.46/.64/.78 vs .83/.98/.98, q38), reported not gated.
- Dense arms (2026-11-10 12:58, q38, grammar): x1.5 length, 3–6 topics: rdsft2p1 MS-dev 10 %, cov .53; rdsft21 9 %, cov .55, all valid.
  More topics (5–8, x1.5): validity drops (8–9/10 MS-dev, dups, one leaked tool-call tail), cov .51/.48, rdsft21 q12 18 %. x2 with 6–9
  topics: 3–5/10 valid, cov .39–.46. → lengthen by scale only (≤ 1.5), never by topic count. Readability of x1.5: 4 topics x 10
  sentences, repeated opener 會議指出, non-monotone anchors, one self-contradicting pair → acceptable length, mediocre prose.
- x1.5 on rdsft1p1 (13:20, q38): MS-dev 7 %, cov .54 (base 10 %, .46); q12 18 %, cov .60, 1 capped (base 12 %, .64); ali20 9 %, .78
  (base 10 %, .78). x1.3 MS-dev 10 %, .54. → extra length pays only on dense MoneyShow; it must be conditional on density.
- Seed noise (14:18): base rdsft1p1 + grammar on q12 = 12 / 16 / 16 % contradicted (seeds 1/2/3), cov .64/.60/.64. The 12 % was a
  favourable draw; "length degrades q12" (x1.2–x1.5: 15–18 %, unified rule 17 %) is mostly within seed noise. Every q12 claim needs
  >= 3 seeds. Unified length rule under test: 800 + 500 chars/h, cap 2200 (`RD_LEN_A=800 RD_LEN_B=500`): MS-dev 10 %, cov .60;
  q12 17 %, .58; ali20 10 %, .83 (seed 1). Error types of q12 contradictions (base → x1.5, `reports/spark_errtype_len.json`):
  attribution 22 → 40, number 10 → 23, content 5 → 15, status 16 → 21, ASR-copied 6 → 6.
- Unified length rule adopted (15:06): 800 + 500 chars/h, cap 2200, now the default of `rd_len` (old: RD_LEN_A=400 RD_LEN_B=600).
  rdsft1p1 + grammar, q38, mean of 3 seeds (contradicted / coverage):
  base     MS-dev 9.7 % / .46 | q12 14.7 % / .63 | ali20 11.7 % / .74
  unified  MS-dev 10.3 % / .57 | q12 15.7 % / .62 | ali20 10.7 % / .78   (0 capped, all valid)
  Seed spread: q12 ±2–3 pts, ali20 ±1.5, MS-dev ±1.5; coverage ±.04. Real gap to the bar is q12 (≈ 15 % vs 12 %).

## Stage C — corrected-sentence SFT (rdsft3p), drafted 2026-11-10 15:30 UTC, pending independent review
Target: q12 contradiction (3-seed mean 14.7 % vs bar 12 %); error mix attribution 37 %, status 27 %, number 17 %.
Research (subagent, 2026-11-10): 1) targeted revision instead of deletion (arXiv 2511.03005; DCR 2407.02397), 2) span-level
unlikelihood on hallucinated tokens (2510.09915, LoRA on 1–1.7B), 3) per-request copy-only grammar for numbers/speaker tags (no paper).
Published gains are on short inputs with 40k–112k rows; transfer here is untested.
- **C0 gate (done, `distill/rd_correct_gate.py`, `reports/spark_rdcorr_gate.json`)**: q38 rewrites 200 flagged rdb2 sentences from the
  excerpt + judge reason (ASR wording never corrected, anchor kept, ±20 % length). Re-judged by q38: supported 67 %, contradicted 14 %,
  deleted 18 % (ivod 59/18/21 %). Was-contradicted: 70 % fixed, 23 % still contradicted. Limit: editor = judge (same model).
- **C1 data**: correct every flagged sentence of the rdb2 samples (4 passes, 212 pool sessions); a rewrite that is re-judged
  contradicted/unparsed or changes the anchor is deleted. Eligibility as in `build_rd_rows2.py` (valid RD shape, not capped, dups <= 10 %),
  plus deleted share <= 10 % and len/target >= 0.8 under the rule the sample was generated with. One sample per session (fewest deletions).
  Rows = 155 rdsft1 rows + corrected on-policy rows, plan line on every target (`--plan`), real target length in the prompt.
- **C2 train**: same recipe as rdsft2p (from dpo2, 2 epochs, both GPUs) → rdsft3p; Q4 export to ~/spark-rd.
- **C3 read**: grammar + `--rd-plan` + unified length rule, 3 seeds, MS-dev/q12/ali20, q38; shape gates first. Control = rdsft1p1
  (same seeds: 10.3/15.7/10.7 %, cov .57/.62/.78). Success = q12 mean down >= 2 pts with MS-dev/ali20 not up by > 1 pt and coverage
  not down by > .03; then Haiku cross-check. No gain → close on-policy SFT; next = unlikelihood on diff tokens (method 2) or copy grammar.
- Risks: same-model editor/judge agreement; on-policy style swamping the 155 gold rows; corrections that drop the speaker make
  summaries vaguer (check share of sentences naming a speaker before/after).

### Stage C review + Haiku control (2026-11-10 16:00 UTC)
- Haiku re-judge of the 164 non-deleted rewrites (`reports/spark_rdcorr_gate_haiku.json`): supported 131, contradicted 16, unsupported 17;
  of q38's 134 "supported", Haiku agrees on 116 (87 %), 5 contradicted, 13 unsupported. Same-model bias is moderate.
- Independent review: go with changes. Simulated yield under C1 eligibility ~122 rows but only ~7 ivod (254/286 shape-valid ivod samples
  fail deleted <= 10 %); usable rewrites ~35–40 % (anchor changed 17, pure trims 15, new S-tags 9, ASR "corrections" 3/36 read).
- Changes adopted: code rejects (new S\d+ tag, anchor change, len ratio outside 0.8–1.2, pure trim = deletion, name/number tokens must be
  in excerpt or old sentence); 2 correction passes; ivod deleted <= 20 %; **>= 40 ivod rows or no training** → copy-only grammar instead;
  readout = 5 seeds, paired per-session bootstrap, 90 % CI of the q12 difference excludes 0; deletion-only control arm on the same sessions.

### Stage C closed by its gate (2026-11-10 16:40 UTC)
- `distill/rd_correct.py` (2 passes, code rejects, retry with reason) on all rdb2 samples: ivod fixes ~32 % of flagged sentences
  (editor delete ~33 %, invented wording ~16 %, length ~14 %), 23–30/76 sessions per pass under drop <= 20 %; other domains 29–39 ok per pass.
- Rows (`build_rd_rows2.py --clean-suffix=-corr --band 0.75,1.4`): on-policy moneyshow 33, ivod **15**, alimeeting 44, aishell4 37 →
  gate (>= 40 ivod) fails, no training. 249 samples fail the length band (rdsft10 samples are short under the old rule).
- Copy-only number grammar closed without building: over 10 rdsft1p1 q12 runs (5092 judged sentences) only 13 sentences hold a
  number absent from the transcript (9 flagged) vs 380 flagged with numbers all present → number errors are wrong association, not invention.
- Open: (a) resample the pool with rdsft1p1 + grammar + unified rule (longer, better base) and re-run rd_correct → may pass the ivod gate;
  (b) span-level unlikelihood on flagged sentences (needs no clean rows). Each needs plan + review first.

### rdsft3p result (seed 1) + target-coverage ceiling (2026-11-10 23:10 UTC)
- rdsft3p1 + grammar (q38): contr. 11/13/10 %, cov .51/.54/.70 (control rdsft1p1 3-seed mean 10.3/15.7/10.7 %, cov .57/.62/.78). Seeds 2–5 running (`scripts/spark_rd_dense_q8.sh`).
- User 22:50: coverage improved but still not good enough → coverage is a target too.
- Coverage of the SFT targets themselves (31 ivod rdt2-c2 targets with w4000 gold, q38): **0.76** at 0.84x the unified target length
  (student q12 .62, E4B .98). So two gaps: targets vs E4B (~.2) and student vs targets (~.14). Next coverage lever = better targets
  (unified length, coverage-driven teacher), not more on-policy rows.

## Stage D — teacher-note RD targets for coverage (rdsft4p), drafted 2026-11-10 23:25 UTC, pending independent review
Finding: the rdsft1 targets (`scripts/spark_rd_targets.sh`, `distill/rd_regroup.py --union`) are q38 regroupings of the STUDENT's own
judge-supported sentences (dpo2 samples). Their coverage on 31 ivod train sessions is 0.76 at 0.84x the unified length; the student
reaches .62 on q12, E4B .98. Content the student never said cannot enter a target.
- **D1 targets**: source sentences = teacher reading-agent notes (`runs/v2/w4000/*.json` notes for 81/84 ivod pool sessions,
  `runs/v2/moneyshow/*.json` for moneyshow) as "text [ts]。", unioned with the student's supported sentences (dpo3s + rdb2 + rdb3);
  `rd_regroup.py` prompt and code gates unchanged (anchors/numbers only from the input), target length = unified rule (800 + 500/h, cap 2200);
  then the same q38 + Haiku deletion filter as rdt2. alimeeting/aishell4 keep rdt2 targets in the first arm.
- **D0 gate before training**: on the 31 ivod sessions with gold, D1 targets must reach coverage >= .88 (rdt2 .76) with q38 contradiction
  <= rdt2 targets' rate + 1 pt and valid RD shape; else stop.
- **D2 train**: rdsft1p recipe (from dpo2, plan line, 2 epochs), rows = D1 targets (ivod, moneyshow) + rdt2 targets (ali, aishell4); no on-policy rows.
- **D3 read**: grammar + plan + unified rule, 4 paired seeds vs rdsft1p1, 3 dev sets, q38 then Haiku. Success = coverage up >= .08 on
  q12 and MS-dev with contradiction not up by more than 1 pt (paired bootstrap).
- Risks: teacher-written facts are harder to ground than the student's own (Bolt-E4B SFT 2026-11-01 degraded by number/attribution
  imitation); q12 gold = same teacher's summaries (w4000), so coverage rewards imitating that teacher (sessions disjoint from the pool, no leakage);
  moneyshow notes have empty windows (structure gates) → uneven coverage.

### Stage D independent review (2026-11-10 23:40 UTC): go with changes — adopted
1. Notes get priority in the source (student union = 284 sentences/session vs 68 notes; old `balance()` would drop 2/3 of the notes): all notes first, student sentences only fill a quarter to per/2. Done in `rd_regroup.py --notes`.
2. Notes alone = 1.8x the unified target on ivod → q38 selects; `kept_anchors` logged per target.
3. Generic 「發言者:」 prefix stripped (59 % of ivod notes).
4. D0 gate replaced (coverage vs notes is tautological): groundability = contradiction by q38 AND Haiku vs rdt2 targets; share of sentences with a number / named speaker vs rdt2; coverage only as sanity.
5. D3 read: 5 seeds, paired per-session bootstrap, 90 % CI non-inferiority on contradiction; MS-dev = primary coverage read (255 points, gold not from the note teacher); ali20 in the guard; coverage at matched length.
6. Falsifier first: paired coverage of rdb3 on-policy samples on the same 31 train sessions (student-vs-target gap was unpaired: .76 on train vs .62 on dev).
7. Control arm rdt4c: student-only sources at the unified length with the same row count (D changes source, length and ivod rows at once).
Factual fixes: q12 = 13 sessions; coverage judge also uses the teacher's notes as evidence; `rd_regroup.py` needed `--split-prefix`, `--len-a/-b`.
Pilot: `scripts/spark_rd_d0.sh` (24 ivod + 24 moneyshow, rdt4 and rdt4c).

### Coverage-measurement review (user request 2026-11-10 23:55 UTC)
Metric = `eval/judge_prose.py --units`: share of the gold `summary` points whose "core content" the judge finds in the candidate.
- Judge is stable: q38 rerun agrees on 69/70 q12 points; Haiku vs q38 63/70 (cov .62 vs .66). Not the weak link.
- Gold granularity differs by set: MS-dev 255 atomic points (31/h, incl. speaker intros) → length-bound; q12 76 points = 6 composite points per 2.7 h meeting (2.5/h), ali20 6/session (11/h). One q12 point = 17 pts of a session's score; SE of the q12 mean ~.055.
- "covered" is lenient (topic mentioned); "exact" (numbers/names/owners right) is what separates the models: Spark exact .15–.19 on all sets vs E4B .37/.63/.56. Spark's contradiction problem and its coverage gap are the same binding weakness.
- q12/ali20 gold = the reading-agent teacher's own 6-point summary; E4B is distilled from that teacher family → its .98 partly measures agreement with the teacher's selection, not absolute coverage. MS-dev gold (atomic facts) is the least circular.
- Spark misses the END of long meetings: q12 coverage by third of the (chronological, 11/13) point list .75–.79 / .65–.74 / .39–.52; ali20 .88/.78/.62; E4B flat (.96/1.0/1.0).
- Session mismatch: Spark q12 reports have n=12 (70 points), E4B n=13 (76).
- Falsifier (review item 6): on the 31 ivod train sessions, on-policy rdb3 samples score .73 / .66 vs targets .76 → the student-vs-target gap is ~.06, not .14; "targets cap coverage" is weaker than claimed. The measurable lever on q12/ali20 is the last third of the meeting + exactness.
- q12 session missing from every Spark RD run = ivod_16555 (85k chars, the longest; E4B covers it 1.0) → Spark's q12 figures exclude the hardest session (rule: never exclude long meetings). To fix: find why onepass produced no output (context limit?) and count it as 0 until fixed.
- rdt4 pilot build (notes-first targets): ivod+moneyshow 39 ok / 48, rejects 2 length, 4 multi_anchor, 2 sections, 1 quarters.

### Stage D0 gate result (2026-11-11 00:20 UTC): FAILED on groundability → teacher-note targets closed
q38 contradiction judge on raw targets (before deletion): rdt2 (student sentences) ivod 4.9 % / moneyshow 1.8 %; rdt4 (teacher notes first) ivod 29.6 % contradicted + 9.6 % unsupported (18 targets), moneyshow 12.2 %; rdt4c (student-only, unified length) moneyshow 1.2 %, ivod 0/24 targets (source too thin for the unified length).
Sampled reasons: teacher notes carry real names / article numbers / decisions that the ASR transcript near the anchor does not state (name knowledge, ASR digits, strengthened outcomes) + some strict-judge cases. Deleting 40 % would leave short rows again (round-2 failure mode) and teach attribution the student cannot ground (Bolt-E4B precedent). No training.
Side note: the same notes are the evidence of the coverage gold on q12 → another reason to read MS-dev first.
Seeds 2-3 paired preview rdsft1p1u85 → rdsft3p1: q12 contr. 14.8 → 10.7 % [-6.4,-1.9], cov .64 → .51 [-.24,-.04]; ali20 contr. 10.8 → 8.2, cov .76 → .73; msdev contr. =, cov .56 → .48. A precision/coverage trade, not a net gain.

### Coverage research (user request 2026-11-11 00:40 UTC) — problem reformulated in 3 questions; abstract-level web research by 3 agents
**R1 position bias** (student q12 anchors by quarter .55/.19/.14/.12; targets .37/.21/.20/.22; E4B .30/.23/.23/.24).
- Evidence: U-shaped source use in LLM summarisation (Ravaut 2310.10570; Wan 2410.23609); cause more architectural (causal mask/RoPE/attention sinks) than data → balanced targets alone do not fix it.
- Training: IN2/FILM (2404.16811) position-agnostic auxiliary tasks ("what was said at [ts]", "key points in [t1–t2]"), LoRA-compatible, one-pass kept; unproven at 60k tokens on 1.7B.
- Inference: per-slice extract → write over extracted lines (context-aware hierarchical merging, Ou & Lapata 2502.00977: plain merging amplifies hallucination, feeding cited source lines into the merge fixes it). Attention/position-id calibration needs a llama.cpp patch → last.
- Ranking: (1) per-slice extract then write, (2) IN2-style auxiliary SFT, (3) one-pass plan with extracted lines per time range.
**R2 faithfulness vs coverage** (deletion/correction SFT: contr. down, recall down).
- Deletion → omission/extractiveness is documented (Ladhak 2108.13684) → compare at matched length/recall.
- Options: (1) verified additions on-policy (SWING 2301.10483 + GKD 2306.13649): keep the student summary, add teacher points only when the judge grounds them in the ASR text; (2) evidence-first target format (speaker | quoted number/name | proposal-or-decision → sentence; Attribute-First 2403.17104, FROST, TriSum), grammar can force the quote; (3) binding-swap DPO with length-matched pairs (CLIFF 2109.09209, TrueBrief 2601.04212, CONFIT 2112.08713); loss masking on unsupported spans instead of deleting (Goyal & Durrett 2104.04302); control codes (CoFE, mFACE).
**R3 metric**: atomic key-facts (≤ 2–3 entities; FineSurE 2407.00908, UniSumEval 2409.19898, MSumBench 2506.00549), typed (decision / action+owner / number), 30–50 per meeting with ~15 vital, pooled from ≥ 3 teacher families (weight = agreement), groundable in the ASR text only; judge none/topical/exact; headline = exact recall on vitals + recall by third; paired bootstrap over meetings (Miller 2411.00640); 13 meetings detect ~.08–.10 only.

## Stage E0 — extract-then-write without training (user "ok go ahead", 2026-11-11 00:15 UTC)

Question: does removing the position bias at inference (R1 option 1) raise q12 coverage, incl. the last third, at equal length and without more contradictions?
Arms on q12, rdsft1p1 Q4 + grammar + plan, seeds 2 3, q38 judge, paired with the one-pass control rdsft1p1u85 (`scripts/spark_rd_ex.sh`, report `reports/spark_rdex.txt`):
- control backfill: `ivod_16555` generated with a 2-slot server (90k tokens/slot), control rejudged on 13 sessions (12-session verdicts kept as `*.n12.json`).
- `rdsft1p1chm`: chunked (~50 min), matched length (600 chars, 2 topics x 7-9 sentences per chunk), code merge.
- `rdsft1p1ex`: transcript lines cited by the chunk summaries of `rdsft1p1ch` (+-1 line, 8-17k chars/session instead of 60-85k) -> normal one-pass RD run at the standard length. Contradictions judged against the full transcript.
- First read of the unmatched chunked arm (seed 2, 13 sessions): cov .74, contr. 15 %, but 78 sentences/session vs 46 -> not a claim.
Decision rule: an arm goes to the 3-domain, 4-seed read only if q12 coverage CI (paired, `eval/rd_seedcmp.py`) excludes 0 and contradiction does not rise; else R1 option 2 (IN2 auxiliary SFT) is planned next.
Cost on the phone if it wins: chunk pass reads the transcript once (same prefill as one pass), plus a short second pass.

## External consultation (user request 2026-11-11 ~00:45 UTC; OpenCode Go: gemini-4-argon, kimi-k3.1-pro, qwen3.8-max, glm-5.3, grok-4.7; brief without transcripts or names)

Brief + answers: scratchpad `consult/` of session 20c834ca. Cost ≈ $0.98 of allowance. Opinions, not evidence.
Convergent (5/5 unless noted):
1. Runtime first: native context of the base vs 40-66k prompts, RoPE scaling, KV dtype, n_ctx per slot. Diagnostics without training: truncation curve (20/30/45k), last third alone vs after the real prefix, quarter swap, forced balanced plan prefix, no-plan A/B, fp16 vs Q4.
2. Slice-grammar result (cov .50, 51 % unsupported) read as a READ failure on late tokens, not a decoding preference -> extract-then-write over chunks should be the main system (verbatim lines + timestamp + speaker per chunk, empty extract allowed, line budget; one write pass over the pack). Train extractor on (chunk -> cited lines of judged-supported sentences), writer on the student's own noisy packs. Measure extract recall and write faithfulness separately.
3. Never build precision by deletion: replace a flagged sentence by a supported one for the same window/point, keep count and length.
4. Coverage metric: 20-40 groundable atomic points/meeting, stratified by time, from a family independent of the reference; same length cap for every system; coverage per 1000 chars; code-computed binding rate (speaker/number in the cited line).
Divergent: copy constraints for binding (grok, qwen, kimi: constrain to the cited line +-1; glm: fixes ~0 because the wrong speaker is a valid one); block-order augmentation (gemini, kimi, grok: yes; glm, qwen: chronology is semantics); union-of-K quarter-focused on-policy samples as target enrichment (glm).
New to us: measure the share of last-third gold points present in ANY of K on-policy samples (if ~0, on-policy targets cannot teach late facts); interleaved quote-then-sentence output; the .98 bar may be partly gold construction (check at equal length and independent gold before more training).

### E0 results (2026-11-11, q12, 13 sessions, seeds 2/3, q38) — `reports/spark_rdex.txt`, `reports/spark_rddiag.txt`
| arm | coverage | contradicted | anchors Q1 (s2/s3) |
|---|---|---|---|
| control rdsft1p1u85 | .65 / .65 | 13 / 17 % | .59 / .55 |
| chunked, matched length (chm) | .69 / .79 | 15 / 17 % (unsupported 8 %) | .33 (s2) |
| extract-then-write (ex) | .55 / .60 | 17 / 15 % | .39 (s2) |
| forced balanced plan (fp) | .63 / .64 | 14 / 14 % | .39 / .43 |
| last third alone (l3) | .42 / .46 | 14 / 16 % | – (66–74 % of anchors in the last quarter) |
- ex fails the E0 rule (coverage down on both seeds) → closed in its untrained form.
- fp: anchors spread out, coverage unchanged → the plan is not the bottleneck; spreading anchors does not by itself add gold points (6-point gold is also too coarse to see it).
- l3: the model does read and summarise the end when it is the only input → not a hard read failure of late context; it is a selection/budget behaviour on full input.
- Next: questionnaire metric (user idea, `eval/qa_build.py`, `eval/qa_score.py`) to re-read these arms by third before any training decision; Spark 4B zero-shot screen running (`reports/spark4b_rd.txt`).
