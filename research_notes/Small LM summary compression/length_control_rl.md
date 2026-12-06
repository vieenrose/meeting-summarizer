# RL / preference optimisation for length-budgeted output without content loss (small LMs)

Context: Gemma-4 E2B LoRA; slow CPU sampling (~480 samples / several h); costly 2-stage LLM judge (kept/lost/distorted); ~600 chunks; 3 rounds of offline on-policy DPO gave retention 0.90-0.95 but only 15-20 % shorter.

## Length-controlled RL and DPO methods: recipes, reward shapes, results

### Takeaway
The best-documented length rewards make fidelity a gate and length a shaped term. LCPO-Max multiplies a correctness indicator by a clipped length score. ShorterBetter and Kimi use group-relative length targets, which suits GRPO with n=8. On the DPO side, R-DPO, LD-DPO and SamPO all remove DPO's length bias rather than actively compressing (LD-DPO: 10-40 % shorter than DPO). Almost all of the RL evidence is math reasoning at 1.5-7B with tens of thousands of prompts, not summarisation.

### Cited Findings
- **LCPO (L1)**
  - Reward formulas, LCPO-Exact: r = 1[correct] − α·|n_target − n_y|, with α = 0.0003. LCPO-Max: r = 1[correct] · clip(α·(n_target − n_y) + δ, 0, 1), with δ = 0.5 — [L1 paper](https://arxiv.org/html/2503.04697v2)
  - Training setup:
    - Algorithm and data: GRPO on DeepScaleR-1.5B with about 40K prompts.
    - Schedule: 700 steps for Exact, then 120 more steps for Max.
    - Hyperparameters: batch 128, LR 1e-6, 4K context.
    - Budget handling: the budget is put in the prompt and sampled uniformly from [100, 4000] — [L1 paper](https://arxiv.org/html/2503.04697v2)
  - Results:
    - Length error: about 3 % mean on in-domain tasks, rising to 20-40 % out of domain.
    - Budget violations under L1-Max: about 1.3 % soft and about 9 % hard.
    - Accuracy: up to +20-25 points absolute over S1 at budgets of 512-1024 tokens — [L1 paper](https://arxiv.org/html/2503.04697v2)
- **ShorterBetter**
  - Reward: r = α·1[correct] − β·|ℓ − ℓ_SOL|. ℓ_SOL is the shortest correct sample in the group, or the group's mean length if no sample is correct.
  - Hyperparameters: β = 0.001, α ∈ {1, 2}, n = 8 rollouts, LR 1e-6, 300 steps (1.5B) and 200 steps (7B) — [ShorterBetter](https://arxiv.org/html/2504.21370v4)
  - Results: 1.5B outputs were 77-79 % shorter, with in-domain accuracy +2.5 to +3.2 and OOD accuracy −0.8 to −1.6. 7B outputs were 62 % shorter — [ShorterBetter](https://arxiv.org/html/2504.21370v4)
- **Kimi k1.5**
  - Length reward: the shortest and average lengths across sampled responses act as baselines. Shorter correct answers are rewarded, and long incorrect answers are penalised — [summary via search](https://www.emergentmind.com/papers/2501.12599)
  - Timing: the reward is only introduced in a later phase, because applying it early in RL hurts training — [2505.12284](https://arxiv.org/html/2505.12284v1)
- **DAPO soft overlong punishment**
  - Penalty: R = 0 if |y| ≤ L_max − L_cache. Between L_max − L_cache and L_max it ramps linearly as ((L_max − L_cache) − |y|)/L_cache. Above L_max it is −1.
  - Settings: L_max = 20,480 tokens with L_cache = 4096 — [DAPO](https://arxiv.org/pdf/2503.14476); [ms-swift docs](https://swift.readthedocs.io/en/v4.1/Instruction/GRPO/AdvancedResearch/DAPO.html)
- **R-DPO**
  - Objective: adds α(|y_w| − |y_l|) to the DPO margin. It was tested on Reddit TL;DR summarisation and on HH.
  - Result: up to 20 % better win rate when controlling for length — [R-DPO](https://arxiv.org/html/2403.19159v2); [review](https://themoonlight.io/review/disentangling-length-from-quality-in-direct-preference-optimization)
- **LD-DPO**
  - Mechanism: decouples length preference from DPO's implicit reward.
  - Results: 10-40 % shorter than DPO on Llama2-13B, Llama3-8B and Qwen2-7B, with better AlpacaEval and MT-Bench scores — [LD-DPO](https://arxiv.org/abs/2409.06411v1)
- **SamPO**
  - Mechanism: down-samples tokens so that the chosen and rejected KL terms are computed over equal token counts.
  - Results: +5-12 % over DPO and reduced verbosity — [SamPO](https://arxiv.org/html/2406.10957v4)
- **Prompt-based length control with RL for summarisation**
  - Method: reward-model or rule-based length-adherence reward on CNNDM and NYT. The same reward is also used to rerank candidates at inference.
  - Result: better length-control accuracy — [Jie et al. 2308.12030](https://arxiv.org/abs/2308.12030v2)

### Inferences
- Reward shape for us:
  - Use a multiplicative or gated form: R = retention_score · clip(α·(budget − len)/budget + δ, 0, 1), following LCPO-Max.
  - An additive penalty lets the model trade facts for length, which is the failure we see. The gate means a short summary that loses facts earns little.
  - Normalise length by the budget rather than using raw tokens, because chunk sizes vary.
- Prefer a budget-conditioned prompt ("≤ N chars"), sampling N per example (for example 30-70 % of the current output), over a fixed penalty. LCPO shows a single model then learns a controllable range, and a curriculum can tighten N over rounds.
- R-DPO, LD-DPO and SamPO mainly remove DPO's bias toward longer outputs, so expect them to add only another 10-40 % reduction. That fits our plateau: DPO on (shorter, retained) vs (longer) pairs gives a weak length signal.
- To compress more with offline DPO, build pairs where the chosen response is within budget and fully retained, and the rejected response is either over budget or lost facts. Give the rejected set both failure types.

### Gaps
- I found no RL length-control results at the 2B scale on summarisation with LLM-judge rewards. All the quantitative RL results above are math reasoning.
- I did not verify exact L1 rollout counts or the per-α tables for R-DPO.

## Avoiding the shorter ⇒ fact-loss trade-off (constrained / Pareto / curriculum)

### Takeaway
Treat length as a constraint with an adaptive Lagrange multiplier rather than a fixed-weight penalty. LEASH and L3Ms both report that this beats hand-tuned penalties. Running it the other way round also fits our goal: minimise length subject to retention ≥ τ.

### Cited Findings
- **LEASH**
  - Method: maximise task reward subject to an expected-length constraint. The shaped reward is r̃ = clip(r − λ·Δ, −1, 1), where Δ is the excess length. The dual update is λ ← clip(λ + α_λ·J_c, λ_min, λ_max).
  - Results: 62.7 % shorter on R1-Distill-Qwen-1.5B (also tested on Qwen3-4B-Thinking) with competitive accuracy. λ rises early in training and then stabilises — [LEASH, ACL 2026](https://aclanthology.org/2026.acl-long.129.pdf)
- **L3Ms**
  - Finding: naively averaging rewards fails when objectives are anti-correlated, as length and helpfulness are, so L3Ms imposes constraints via Lagrangian methods instead.
  - Result: in summarisation, perplexity degraded little as length constraints tightened — [L3Ms](https://arxiv.org/pdf/2410.21533)
- **Multi-objective summarisation RL via hypervolume optimisation**
  - Method: GRPO on Qwen2.5-7B for CNN/DM and BillSum, balancing several UniEval-style rewards — [2510.19325](https://arxiv.org/pdf/2510.19325)
- **Topic-guided multi-document summarisation**
  - Method: GRPO on Qwen2.5-0.5B with a reference-free reward, the harmonic mean of topic coverage and precision — [2509.09852](https://arxiv.org/html/2509.09852v1)

### Inferences
- Concrete design:
  - Constraint: retention (kept − penalty·distorted) ≥ 0.92.
  - Objective: minimise len/budget.
  - Multiplier: update λ on retention shortfall per round. With offline DPO rounds, λ can simply be the threshold used to filter "chosen" samples, raised each round as a curriculum.
- A harmonic-mean reward (coverage × brevity, as in the topic-guided paper) is another non-substitutable combination that works at 0.5B.

### Gaps
- I did not extract LEASH's α_λ or λ bounds.
- I found no paper on meeting summarisation (MeetingBank) length control using RL.

## Sample efficiency under expensive sampling and judging

### Takeaway
There is no direct evidence at our scale. The options below are inferred, not measured.

### Cited Findings
- Small search agents trained with RLVR found that a dense token-F1 reward carried most of the gains — [2609.28765](https://arxiv.org/pdf/2609.28765)
- A small LM used as a reward model, with a length penalty, for summary generation in job search — [2510.22101](https://arxiv.org/pdf/2510.22101)
- The Jie et al. reward models score length adherence and also rerank at inference (best-of-n) — [2308.12030](https://arxiv.org/abs/2308.12030v2)

### Inferences
- Length is free and exact. Only retention needs the judge, so:
  1. Distil the judge into a cheap per-item classifier (an NLI/embedding check of whether each item is present in the summary), trained on our existing kept/lost/distorted labels. Use it for dense GRPO and DPO-pair screening, and spot-check with the real judge.
  2. Do best-of-n with budget prompts on GPU (not LiteRT): pick the shortest fully-retained sample, then SFT or DPO on it. This is ShorterBetter's "shortest correct" target, done offline.
- Caveat from our own memory: the string verifier only reached AUC 0.62 vs the judge, so a distilled reward model needs a calibration check before it is trusted.

### Gaps
- I found no source measuring the quality of judge-distilled reward models for summary retention, or QA-based coverage rewards with GRPO at about 2B.
