# v5 round 4 proposal: reducing contradictions in Bolt-E4B RD summaries

2026-11-14. Status: proposal only. No jobs launched.

## Where we stand

| arm | contr. ali20 / msdev / q12 | d3 msdev | length | G2 |
|---|---|---|---|---|
| bolt32T24 (base) | 12.2 / 15.5 / 16.2 % | 0.500 | 1.0x | ref |
| psent2 (sentence DPO, round 2) | 9.3 / 13.8 / 12.8 % | -0.035 | ~1.1x | fail (d3, length) |
| psent3 (3x data incl. IVOD) | 12.0 / 13.8 / 14.8 % | - | 1.5-1.6x target | fail |

What the failures tell us:
1. **The sentence-level signal works.** psent2 cut contradictions by 2-3 points on every set. It failed on the side effects (length, d3), not on faithfulness.
2. **More off-policy data made things worse.** psent3 had val acc 0.727 and drifted to 1.5x length. The likely cause is DPO's known length exploit: the chosen resamples tend to be longer or more hedged than the rejected sentences, so the model learns "longer" as a shortcut. Adding IVOD pairs also moved the data away from the eval distribution.
3. **Binding errors (wrong speaker, number or entity) do not respond to whole-summary labels.** They need a signal attached to the specific span that is wrong.

## Candidate 1 (recommended): psent2-L, a length-controlled on-policy sentence DPO

**Idea.** Keep psent2's recipe and data scale, then make four changes:
- **Length-matched pairs.** Keep a pair only if `len(chosen) <= len(rejected) * 1.05`. Among the supported resamples, pick the shortest one that still keeps the binding slots: the same number of speaker, number and entity tokens.
- **Explicit length term.** Add an R-DPO-style length regulariser (alpha * (|y_w| - |y_l|)), or switch to the SimPO length-normalised margin. This removes the gradient that rewards extra tokens. REFA warns that length normalisation can open a new shortcut, so try the plain regulariser first.
- **On-policy refresh.** Generate pairs from psent2's own samples on ali/ms/aishell parts, not from IVOD. Train fewer steps, with early stopping on held-out pref acc and on mean length.
- **Binding-focused rejected spans.** Prefer pairs whose q38 rationale names a speaker, number or entity mismatch. Span-level DPO results (FDPO, TARS) show that a few thousand targeted pairs are enough.

**Why it fits.** It keeps the part that worked (−2 to −3 pts) and removes the observed cause of failure (length drift, which probably also explains the d3 drop through padding and displaced content). It reuses `distill/dpo_long.py` and `v5_sent_g0.py` unchanged apart from the pair filter and one loss term.

**Cost.** Resampling plus q38 judging takes about 1 night on GPU0 for ~1.5k pairs. Training at psent2 scale takes about 0.5 day on GPU1. Eval takes 1 night. No TRL change is needed, because the loss is in our own script.

**Cheap gate first (no training).**
- (a) Recompute the length ratio chosen/rejected on the psent2 and psent3 pair files. If psent3's ratio is noticeably > 1 and psent2's is about 1, the length hypothesis is confirmed.
- (b) Decode psent2 with a hard sentence/char cap equal to base length. Then check whether the d3 deficit stays within 0.02. If it does, length was the whole problem and candidate 1 is very likely to pass G2.

**Risk.** Medium-low. The worst case is a repeat of psent2 with the length fixed but d3 still −0.03. That would mean d3 content is lost through the plan, not the prose length.

## Candidate 2: on-device verify-and-rewrite pass (inference-time, no weight change)

**Idea.** After the prose is written, Bolt rechecks each sentence that has a speaker, number or entity slot. It uses the cached KV of the part plus a BM25-retrieved 1-2k-char evidence window, and asks "supported / contradicted". For a contradicted sentence it resamples K=4 one-sentence continuations with the same prefix (the same mechanism as gate G0), self-checks them, and keeps the first one that passes. Otherwise it drops the sentence. This is detection-guided refinement, which reports −24 % hallucinations at inference on an 8B model (arXiv 2605.28910). Its trajectories can later be turned into DPO pairs (−48 %), which feeds candidate 1.

**Why it fits.** It targets binding errors directly, cannot cause length drift (it only edits or deletes), and needs no ASR correction.

**Cost.** Most of the work is offline: Bolt-as-verifier on existing q38-labelled sentences. On the phone it adds roughly 10-30 % decode time, which fits within the "processing time ≤ meeting time" budget, but this must be measured on the A53.

**Cheap gate.** Measure Bolt-self-verifier AUC against the q38 verdicts on the ~2k already-judged pool32 sentences. Proceed only if AUC ≥ 0.75 at about 50 % recall. String verifiers reached 0.62, and d3 sentence mode reached kappa 0.26, so this gate may well fail.

**Risk.** Medium-high. Small models are weak self-verifiers. If the gate fails, the fallback is to drop the sentences that are flagged with high confidence. That is safe for faithfulness but costs d3.

## Candidate 3: GRPO with sentence-level credit (q38 judge + length gate)

**Idea.** Run on-policy RL where the reward is computed per sentence, so each sentence gets its own advantage, as in "Copying Is Not Grounding" (2026). Unsupported sentences get −1. The whole response gets a gated length/format penalty, and a d3 floor acts as a hard gate.

**Why it fits.** It addresses all three failures in principle. It also avoids the noisy whole-summary labels that killed round 1.

**Cost.** High. It needs G = 8 rollouts on 32k prompts with HF generation (TRL ≤ 0.24, no vLLM with this model) and q38 judging of about 8 × 25 sentences per prompt. That is roughly 3-5 days for a few hundred steps, with GPU0 fully taken by q38.

**Cheap gate.** Within-group reward variance. Over 20 prompts, at least 50 % of groups must have a nonzero spread in contradiction count (the G0 data suggests they will).

**Risk.** High, because of reward hacking toward short, vague sentences and because of judge over-optimisation. Consider it only if candidate 1 passes G2 and more gain is wanted.

## Option 0: stop and ship base (bolt32T24)

This is honest and defensible. The base is already at 12-16 % contradictions, three training rounds have not cleared G2, and every round costs about 2-3 days. Ship the base now and run candidate 1 as a single bounded attempt (gate (a)+(b), then one training run). If G2 fails, close the training line and put the effort into candidate 2's gate or into format work (`docs/rd-format-spec.md`), which has repeatedly been cheaper per point.

## Recommended order

Ship base → gate 1(a)(b), 1 day → candidate 1, 1 run → gate 2 offline AUC, in parallel, on spare q38 time → candidate 3 only if 1 passes.

## Sources

- Copying Is Not Grounding: sentence-level credit in GRPO (2026): https://www.roboticscenter.ai/research/papers/copying-is-not-grounding-training-faithful-long-form-rag-with-authored-sentence-credit-2610
- Detection-guided refinement for summaries (2026): https://www.emergentmind.com/papers/2605.28910
- SCRPO, self-critique and refinement preference optimisation (Apple): https://arxiv.org/html/2512.05387v1
- TrueBrief, faithful SLM summarisation: https://arxiv.org/abs/2601.04212v1
- Self-correcting news summaries (CoVe/RARR trade-offs): https://arxiv.org/html/2506.19607v1
- TARS, token-adaptive preference for hallucination: https://arxiv.org/abs/2507.21584v2
- FDPO, span-level preference: https://arxiv.org/pdf/2308.06394
- T-REG, token-level reward regularisation: https://huggingface.co/papers/2412.02685.md
- F-DPO, factuality-aware DPO: https://arxiv.org/pdf/2601.03027v3
- REFA, length-normalisation shortcut (COLM 2025): https://proceedings.iclr.cc/paper_files/paper/2025/file/e1c73e9595126794186536cfbbed012f-Paper-Conference.pdf
- GRPO length rewards for summarisation: https://arxiv.org/pdf/2512.20628 ; https://www.jstage.jst.go.jp/article/transinf/E109.D/5/E109.D_2025DKP0001/_article
- PrefBERT, verbosity under general reward models: https://arxiv.org/html/2506.15068v1
- Internal: docs/rl-long-doc-summarization-guide.md (gating, length shaping)
