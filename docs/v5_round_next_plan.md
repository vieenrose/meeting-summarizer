# v5 — next round for #60 (after rewrite-DPO #76 closed, 2026-11-15)

Research phase only. Nothing launched. Needs the independent review before any GPU run.

## 1. What has been tried on Bolt 4GB contradiction (dev ali20 / msdev / q12, q38 judge)

| attempt | result | why it failed / lesson |
|---|---|---|
| Zero-shot base (Q4_K_M NVIDIA imatrix) | ~12.7 / 16.5 / ~17.5 % (8 seeds, 2 batches) | reference; seed/batch noise 1–2 pts |
| DPO round 1 on pool pairs picked by MCQ (`r1_all`) | MCQ null on 4 seeds; contradiction not targeted | labels = question-draw luck + length ([[pool-pair-labels-noisy]]) |
| cov_sup coverage reward (best-of-11 upper bound) | MCQ +0.03–0.06, contradiction flat | coverage lever, not a contradiction lever |
| Runtime check+rewrite on phone | ~100 s/sentence, memory guard hit | too slow (#73) |
| Rewrite-pair DPO (q38-verified edits), bf16 and q4deq bases, real vs shuffled labels | +1–2 pts worse, shuffled = real | pairs carry no learnable signal; bf16 HF weights < NVIDIA Q4 |
| Earlier family evidence: OPD on Gemma-4 E2B/E4B agent | −2.3 / −1.4 contradicted notes per session, round 2 null | **only method that ever lowered contradiction** ([[opd-onpolicy-distill]]) |
| Earlier: SFT on teacher targets (Bolt, Nov 1) | degrades (imitates numbers/attribution) | off-policy targets hurt Bolt |

Root cause (IVOD analysis): contradictions are mostly **binding** (right fact, wrong object/year) and **attribution**, flat across position → per-fact comprehension, shrinks with capacity, not a format artifact.

## 2. Literature (2025–2026), what transfers

- On-policy distillation (GKD, MiniLLM; 2026: Veto target reformulation, EOPD forward-KL on high-entropy tokens, top-K truncated reverse KL). GKD reports on-policy students more factually consistent on summarisation. Matches our only in-house win (OPD). Top-K reverse KL = what `opd_teacher.py` top-20 already does.
- CANOE / Dual-GRPO (2505.16483): faithfulness RL from synthetic short-form QA with rule rewards; long-form gains. Rule rewards on our data are weak ([[string-verifier-fails]]), but the idea "train on short verifiable context tasks" is cheap.
- TrueBrief (2601.04212): preference optimisation for small summarisers + in-model hallucination detection. Our preference attempts were null → only useful with clean pairs.
- Entity-hallucination-index RL (2507.22744): entity reward; our errors are binding, not unseen entities → low fit.
- Runtime best-of-n on phone: excluded (k× CPU compute, time ≤ meeting duration already tight on A53, 1.33 tok/s decode at 32k).

## 3. Proposed arms (ranked)

All arms: Bolt ≤ 32k per part, CPU-only deploy (LoRA merged → Q4_K_M with NVIDIA imatrix, eval the merged Q4 artefact, not runtime LoRA), no ASR correction, transcripts only to local models / NIM.
**Same-batch control mandatory** ([[rewrite-dpo-closed]]): base and arm generated in the same eval batch, 4 seeds each (8 if the delta is < 3 pts), paired per-meeting bootstrap. Gate G2: contradiction −2 pts on ≥ 2/3 sets, none +1, d3 drop ≤ 0.02, sentence count ±10 %.

### Arm 1 — OPD with a Gemma-4 teacher (recommended)
- Rollouts: Bolt Q4 on pool parts (32k, disjoint from dev), 2 samples × ~150 parts, GPU0 llama.cpp (~3 h).
- Teacher: Gemma-4-26B-A4B (same tokenizer family as Bolt — **verify vocab identity first**, else logit KD is impossible) top-20 prompt_logprobs on GPU1 (~4 h). Fallback teacher if vocab differs: none → drop arm.
- Train: reverse-KL top-K on student tokens, detached-prefix (`dpo_long.py` machinery), LoRA r16, lr 5e-6–1e-5, 1 epoch, base `bolt-q4deq`; ~2 h GPU0.
- Control: same pipeline with teacher = student itself (KD-to-self, should be null).
- Risk: teacher g26 contradiction rate on parts not yet measured → measure on 20 parts first (gate: teacher ≤ 0.6× Bolt).

### Arm 2 — Self-filtered on-policy SFT (RFT) on contradiction
- Sample 8 per pool part (T 0.5), q38 judge, keep samples with 0 contradicted sentences, format OK, length within ±10 % of the part's median → SFT on own outputs (on-policy, avoids the off-policy imitation that broke the Nov 1 SFT).
- Cost: sampling ~6 h GPU0, judging ~8 h GPU1, train 1 h.
- Control: same count of random (unfiltered) own samples, matched length.
- Risk: earlier best-of-8 imitation by MCQ gave −0.09 MCQ; here selection is by contradiction count (lower label noise: sentence-level judge), but must check MCQ/d3 drop.

### Arm 3 — No-training prompt lever against binding (cheap, do first as gate)
- Prompt variant: each sentence names the actor and the object explicitly (no pronoun/elided subject), one fact per sentence (the LFM3 "500F" lesson gave the best student contradiction).
- Cost: eval only, ~2 h GPU0 + judge, same-batch base.
- If it alone gets −2 pts → adopt the prompt and run Arms 1/2 on top of it.

Order: Arm 3 (gate, half a day) → teacher vocab + teacher contradiction check → Arm 1 → Arm 2 only if Arm 1 null.

Sources: arXiv 2505.16483, 2601.04212, 2507.22744, 2306.13649, 2306.08543, 2601.07155, 2603.07079, 2603.25562.
