# RL Fine-Tuning for Long-Document Summarization
### A practical engineering guide, scoped to your 64k on-device meeting-transcript target

**TL;DR — the five things that actually matter:**

1. **Don't RL at 64k unless you have to.** In summarization, GRPO groups share one 64k prompt and emit ~500-token completions. Roughly **99% of your forward/backward compute is spent on prompt tokens masked out of the loss.** RL economics at long context are far worse than in math/code RL, where outputs dwarf inputs.
2. **Algorithm:** GRPO as the default; **DAPO** (GRPO + clip-higher + dynamic sampling + token-level loss + overlong shaping) as the practical configuration. Skip PPO — the critic is dead weight for a reward you can compute in Python.
3. **Reward design is 80% of the work.** Summarization has no ground-truth answer, so reward hacking (length, fluency, copy-paste, repetition) is the dominant failure mode, not optimization instability.
4. **Your strongest lever is verifiable rewards, not a reward model.** Speaker-name recall, numeric/date fidelity, template-schema validity, section counts, extractive-overlap caps — all computable exactly. Use an LLM judge only for the residual (coherence, topic coverage), and keep it a minority of the total reward.
5. **The compute-economics answer is decomposition or MemAgent-style multi-turn RL**, so that each RL step sees a short window even though the document is 64k+. This aligns with the segment-extract-merge pipeline you already landed on.

---

## 1. Where RL sits in the pipeline, and whether you need it

The standard three-stage stack:

```
SFT (template + style + domain)  →  preference stage (DPO / GRPO)  →  optional RLVR
```

**Decide first whether RL is even the right tool for you.** For your case (Qwen3-1.7B / Qwen3.5-2B, Mandarin-English meeting transcripts, strict summary template, 64k single-pass or map-reduce), the honest ranking of expected quality gain per unit of engineering cost:

| Rank | Intervention | Typical gain | Cost |
|---|---|---|---|
| 1 | Good SFT on 3–10k curated (transcript → gold summary) pairs, incl. long synthetic ones | Large | Low |
| 2 | Teacher-distilled synthetic data (Qwen3-32B teacher generates summaries at 32–64k, you filter) | Large | Low–Med |
| 3 | **DPO** on self-generated best/worst pairs from your own SFT model | Medium | Low |
| 4 | **GRPO/DAPO** with verifiable + judge composite reward | Medium–Large | High |
| 5 | Multi-turn long-context RL (MemAgent-style) | Large *at 64k specifically* | Very high |

**The trap:** people jump to (4) because it's interesting, when (2)+(3) gets you 70% of the way. RL earns its cost when you have **(a)** a reward you can compute reliably and automatically, and **(b)** an objective where the optimum differs from imitation. For summarization, (b) is genuinely true — gold summaries have a length/style distribution you may not want (you want tighter, more template-strict, more numerically faithful output than human annotations). And (a) is true for *your* task specifically because transcripts have checkable entities.

**Practical rule:** run RL only after SFT plateaus, and only if you can score a summary automatically in a way that correlates ≥0.7 (Spearman) with what a human would rate. If you can't write that scorer, RL will just teach your model to exploit your scorer's blind spots.

---

## 2. Algorithm choice: PPO vs GRPO vs DAPO

### The mechanics you need to understand

**PPO** needs four models resident (policy, ref, critic, reward) and per-token advantages from a learned critic. For summarization the critic has to fit a scalar that is essentially "how good is this whole summary" — a value function over a 500-token sequence where nearly all the reward signal is at the terminal token. Critic fitting is the main source of PPO instability here and it buys you almost nothing.

**GRPO** removes the critic. For each prompt you draw **G** samples (G = 8–16), score them, and use the group mean as the baseline:

```
Â_i = (r_i − mean(r_1..r_G)) / (std(r_1..r_G) + ε)
```

This is *ideal* for summarization, because "quality relative to what this model can produce on this exact document" is precisely the quantity you care about. Absolute summary quality is impossible to calibrate across documents (a dense 64k technical review is not comparable to a chatty 20-min standup); group-relative comparison is automatically normalized per document.

**Two GRPO pathologies specific to summarization:**

- **Group degeneracy.** If your reward is coarse (binary rubric pass/fail, or a 1–5 judge scale), all G samples often collapse to the same score → std = 0 → advantage is 0 or undefined → **you get zero gradient while thinking you're training.** This is the #1 "why is my loss flat" cause. Fixes: make every reward component continuous; use DAPO's dynamic sampling to drop degenerate groups; use a judge that emits a score with fractional resolution or averages over multiple judge samples.
- **Zero-variance length.** All G samples in a group share the *same prompt*. Within-group length differences are small, so the group baseline does *not* protect you from length bias the way people assume (see §4).

**DAPO** is what you should actually run. Its four techniques, all relevant here:

| Technique | What it does | Why it matters for summarization |
|---|---|---|
| **Clip-Higher** | Decouples clip range: ε_low=0.2, ε_high=0.28 | Keeps policy entropy from collapsing. Summarization policies collapse to a few boilerplate sentence templates fast. |
| **Dynamic Sampling** | Resample/filters prompts whose group rewards are all identical (all-correct / all-wrong) | Directly fixes group degeneracy; keeps effective batch gradient-bearing. |
| **Token-Level Policy Gradient Loss** | Aggregate loss over tokens, not sequences | Sequence-mean lets short summaries be dominated by long ones within a batch; matters when summary length varies 3–10× across documents. |
| **Overlong Reward Shaping** | Soft linear penalty for outputs exceeding `max_response_len − buffer_len` | The cheapest length-hacking brake you have. |

**Reinforce++ / REINFORCE with baseline** is worth knowing as an ablation: if GRPO ≈ Reinforce++ on your task, your group baseline isn't doing much and you can simplify. OpenRLHF exposes this as `--algo.advantage.estimator reinforce_plus_plus`. There's also FlashREINFORCE (critic-free, single-rollout async) in recent OpenRLHF — attractive when prefill dominates, which it does for you.

**Recommendation:** `adv_estimator=grpo` + DAPO clip/dynamic-sampling/overlong settings. Keep KL against your SFT checkpoint (β ≈ 0.001–0.02; go higher, 0.04+, if template adherence starts to decay).

---

## 3. Reward design: the actual work

Summarization reward design has one governing principle: **no single reward function is safe, so compose several and make them partially redundant.** Every component you add should be *hard to game simultaneously with the others*.

### 3.1 The reward hierarchy for meeting transcripts

Ordered by trustworthiness (top = use as the backbone):

**Tier 1 — Verifiable / programmatic (weight ~0.5–0.65 total)**

These are your anchors because they cannot be flattered by a fluent hallucination.

| Component | Computation | Anti-hack property |
|---|---|---|
| **Template/schema validity** | Parse output against your required structure (JSON keys, section headers, bullet counts, field ordering). Binary or partial-credit per field. | Deterministic. This is the ThinkJSON pattern: multi-reward GRPO enforcing strict JSON schema without grammar-constrained decoding. |
| **Entity/speaker recall** | Extract speaker labels + named entities from transcript (regex + diarization tags + a Mandarin NER pass). Score = recall of entities *that appear in the transcript's discussion of decisions/actions*. Penalize entities present in output but **absent** from source (fabrication). | Catches the classic meeting-summary failure: invented action items and wrong owners. Penalizing fabrication is more important than rewarding recall. |
| **Numeric & date fidelity** | All numbers, dates, times, KPIs, percentages in the summary must appear in (or be derivable from) the transcript. Score = 1 − (unsupported numerals / total numerals). | Hallucinated numbers are the highest-cost error in meeting summaries. Cheap to check. |
| **Extractive-overlap band** | ROUGE-L / entity-overlap between summary and source. Enforce a **band** `[lo, hi]`, not a maximum. | Below `lo` → too abstract/hallucinated. Above `hi` → verbatim copy-paste (the cheapest hack). A band, not a ceiling, is essential. |
| **Repetition / novelty** | Distinct-n-gram ratio, self-BLEU, or n-gram loops inside the summary. | RL happily produces degenerate repeated bullets once it learns "more bullets of this shape = more reward." |
| **Length-band shaping** | Hard reject outside `[0.5×, 2.0×]` target tokens; soft triangular penalty inside (DAPO overlong shaping for the upper edge). | See §4 — this is necessary but nowhere near sufficient. |

**Tier 2 — LLM-as-judge (weight ~0.25–0.4 total)**

Use a *separate, stronger* model (Qwen3-32B / Qwen3-235B, or a distilled judge you fine-tune). Do **not** use the policy as its own judge — self-preference bias is severe in summarization.

- **Faithfulness / NLI-style**: split summary into atomic claims, verify each against the transcript, score = fraction supported. Use at least 3 claim-level judgments and average. This is far more hack-resistant than holistic "rate this summary 1–10."
- **Topic coverage** (the topic-guided reward, see §3.3).
- **Coherence / conciseness / register**: only if your template doesn't already constrain it.
- Judge calibration: pin temperature=0, use a fixed rubric, and **average over k=2–3 judge samples** to reduce quantization-induced group degeneracy. Randomize/truncate any position bias by scoring claims independently rather than holistically.

**Tier 3 — Reference-based (weight ~0–0.15, or use as a guard only)**

ROUGE/BERTScore against gold summaries. Honestly: in RL these are mostly a *negative* signal — they reward copying the reference's phrasing and actively fight your conciseness objective. Keep them as a floor (reject if ROUGE-L < threshold) rather than a gradient. This is the "ROUGE fails" finding: it correlates poorly with human judgment on long, multi-source, structured summaries.

### 3.2 Composite reward, with gating — not weighted sum

Do not naively sum. Use a **gated composite** so a broken output can't buy its way to high reward:

```python
def reward(summary, transcript, meta):
    # ---- hard gates: any failure ⇒ near-zero reward ----
    if not schema_valid(summary, meta.template):
        return -1.0
    if distinct_ngram_ratio(summary, n=4) < 0.55:
        return -0.8                      # degenerate repetition
    if not length_in_band(len(summary), meta.target_tokens):
        return -0.5
    if fabrication_rate(summary, transcript) > 0.15:
        return -0.6                      # invented entities/numbers

    # ---- graded components ----
    r_ent   = entity_recall(summary, transcript) \
              - 2.0 * fabrication_rate(summary, transcript)
    r_num   = numeric_fidelity(summary, transcript)
    r_topic = topic_alignment(summary, transcript)        # §3.3
    r_judge = faithfulness_claims(summary, transcript)    # judge, k=3 avg
    r_cov   = decision_action_coverage(summary, transcript)
    r_len   = overlong_shaping(len(summary),
                               cap=meta.max_new_tokens,
                               buffer=meta.buffer_len,
                               penalty=meta.penalty_factor)

    r = (0.20*r_ent + 0.15*r_num + 0.15*r_topic
         + 0.25*r_judge + 0.15*r_cov + 0.10*r_len)

    # ---- anti-collapse: reward variance inside group should stay > 0.02 ----
    return r
```

Two details that matter:

- **Penalize fabrication ~2× as heavily as you reward recall.** Asymmetric, because a plausible invented action item is worse than a missing one.
- **Log every component separately.** 90% of debugging RL for summarization is discovering that one component went flat or was being gamed. Track per-component mean and, crucially, **per-component std within groups** — if a component's within-group std → 0, it has stopped contributing gradient.

### 3.3 Topic-guided reward (Multi-News / Multi-XScience pattern)

The strongest published idea for multi-document summarization RL, directly transferable to multi-topic meetings [citation:arXiv 2509.09852](https://arxiv.org/abs/2509.09852):

1. Extract **topic phrases** from the source documents (an LLM extracts N key noun-phrases per document).
2. Extract topic phrases from the candidate summary.
3. Build a similarity matrix between source topics and summary topics with a sentence-embedding encoder (multilingual: `bge-m3` or `GTE-large` for Mandarin-English mix).
4. For each source topic, take max similarity to any summary topic → per-topic coverage score.
5. **Average across source topics** → the topic reward.

Why this beats ROUGE: it's order-invariant, paraphrase-tolerant, and it rewards *coverage* rather than surface overlap — exactly what fails in long multi-document summarization. For meetings, substitute "source documents" with "agenda items / speaker turns / decision points", which you can get from your diarization + segmentation pass. It outperformed baselines on Multi-News and Multi-XScience in that work and is implemented with plain GRPO.

Practical note: cache the source-topic extraction and their embeddings — they're identical across the G group samples, so this is free.

### 3.4 Reference-free judging beats reference-based scoring

A consistent finding across the 2024–2026 summarization-RL literature: **LLM-judge reward without reference summaries outperforms ROUGE-style reward with references**, and also outperforms trained reward models. Reasons: references are a single sample from a huge valid-summary space; reward models trained on human summary preferences transfer poorly to your template and domain; the judge can be given your *exact* rubric.

If latency/cost of the judge is a problem at scale: fine-tune a small judge (0.6–1.7B) on ~5–10k judgments from the big judge. This is a well-trodden distillation path and fits your on-device-everything instinct.

---

## 4. Reward hacking: the four failure modes you will actually see

Length is the famous one, but it's the least damaging of the four.

### 4.1 Length gaming

**Mechanism:** judges systematically prefer longer outputs (verbosity bias), so `∂R/∂length > 0` and the policy inflates length until it degenerates into padded boilerplate. In summarization this is *perverse*: the true task objective is compression, so the reward gradient and task objective point in opposite directions.

**Mitigations, in order of cost-effectiveness:**

1. **DAPO Overlong Reward Shaping** — the cheapest real brake. Enable `reward_model.overlong_buffer.enable=True` with `len` ≈ 10–25% of `max_response_length` and `penalty_factor` ≈ 1.0. When output length exceeds `max_response_length − overlong_buffer.len` and overshoots by 0…`len` tokens, the penalty ramps **linearly from 0 to `penalty_factor`** [citation:Ascend verl DAPO practice](https://ascend.github.io/docs/sources/_generated/sources/verl/examples/dapo_multi_model_optimization_practice.html). This gives gradient signal *before* the hard truncation wall, which is where naive setups silently collapse (a truncated response often scores 0, so the policy learns nothing except to fear the edge).
2. **Length-band reward, not length penalty.** Triangular/plateau reward around a target ratio (e.g. target = 8% of source tokens, full reward in [6%, 11%], linear falloff to −1 at 0.5× and 2× of target). Never a pure "shorter is better" term — that produces under-informative summaries.
3. **Length-debiased judging.** Instruct the judge to score against a rubric and explicitly *not* reward length; better, run the judge twice — once on the summary, once on a length-normalized/paraphrased twin — and take the min. Or use **ODIN**-style disentanglement: train separate reward heads for quality and length, then use `r_quality − λ·r_length`, which prevents length from hiding inside a single scalar reward [citation:ODIN disentangled rewards](https://arxiv.org/abs/2402.07319).
4. **Length-Bias Fitting / regression correction.** Fit `R_judge ≈ f(length)` over a rolling buffer of rollouts and subtract the fitted trend from the judge reward. Cheap, effective, and easy to log so you can *see* the hacking happening.
5. **Normalize by information density.** Score = coverage / log(length), i.e. reward compression explicitly.

Sanity metric to watch: **mean response length per step, plotted against reward.** If reward rises while length rises and coverage is flat, you are being hacked and nothing else will save you.

### 4.2 Judge over-optimization (the reward model is a proxy)

Goodhart's law with a neural network. Typical manifestations: the policy learns the judge's lexical tics ("The meeting concluded that…"), its preferred sentence count, or its token-level politeness markers.

Countermeasures:
- **Never let the judge see the reference.** Judge against source only.
- **Ensemble / rotate judges** (2–3 different models or prompts, sampled per rollout) so the policy can't fit one judge's quirks. This is the single most effective fix and is cheap when judges are small distilled models.
- **Refresh the judge** periodically during training (early-stopping on judge version).
- **Cap judge weight** at ≤0.4 of total reward, always anchored by Tier-1 programmatic terms.
- **Hold out a human/gold eval set never seen by any reward function**, evaluated every N steps. Judge reward going up while human eval goes flat/down = over-optimization detected.

### 4.3 Template gaming

Specific to your use case. Once the template is a hard gate, the policy learns to produce a schema-valid shell with minimum viable content — perfect structure, vacuous body.

Countermeasures: make schema a **gate rather than a graded term** (so it can't be traded against content), and ensure the graded components are content-dependent (entity recall, numeric fidelity, topic coverage) rather than structure-dependent. Add a **minimum distinct-content-per-section** check: each required section must contain ≥K novel content words not present in other sections.

### 4.4 Copy-paste / degeneration

The policy discovers that high-ROUGE or high-embedding-similarity outputs come from lifting long transcript spans.

Countermeasures: the upper end of your overlap **band** (§3.1); a span-length cap on consecutive tokens shared with source (reject if any 40+ token verbatim span, allowing for quoted names/terms); distinct-n-gram gate; and prefer embedding-based topic coverage over lexical overlap for the main content term, since embedding similarity tolerates paraphrase while a copy hack still spikes ROUGE.

### 4.5 Early-collapse diagnostics (put these on a dashboard before you start training)

| Signal | Healthy | Broken |
|---|---|---|
| Policy entropy | slowly decreasing, nonzero | cliff → mode collapse |
| Within-group reward std | >0.02 | →0 (dynamic sampling should resample) |
| Truncation rate | <5% | >15% → raise `max_new_tokens` or shrink buffer |
| Mean length | stable ±20% | monotonic growth → length hack |
| Distinct-4 | >0.7 | <0.5 → repetition collapse |
| Fabrication rate | flat/declining | rising → judge is the problem |
| KL to SFT | bounded | runaway → raise β or lower LR |
| Fraction of identical rollouts in group | <30% | >60% → diversity loss, raise temperature |

---

## 5. Infrastructure: the long-context VRAM problem

This is where long-document RL differs most from math/code RL. In math RL both prompt and response are short; the rollout KV cache is trivial. In 64k summarization the **prompt is the whole problem**:

- **Rollout/prefill dominates.** G samples × 64k prompt tokens must be prefilled every step. If your group size is 8, that is 512k prompt tokens of prefill per prompt before a single reward is computed. Prefill is **compute-bound** (you already know this from your on-device work: 250–600 tok/s on phone CPUs; on an H100 with vLLM you get order 10–30k tok/s prompt throughput for a 7B), so rollout time scales ~linearly in `G × L_prompt`.
- **Logits are the memory bomb.** Forward-pass logits cost `batch × seq_len × vocab_size` — 64k × 152k vocab (Qwen) × 4 bytes (fp32 logits) ≈ **39 GB per sequence**. This, not the weights, is what OOMs naive GRPO on long documents [citation:Unsloth GRPO long-context](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context).
- **Old-logprob recomputation is a second full forward** over the same 64k, and reference-model forward a third.

### 5.1 The four memory levers that actually matter

1. **Fused / chunked loss — never materialize full logits.** Chunk over sequence length and compute log-probs + KL in fused kernels. Unsloth's progression is instructive: `batch=4, ctx=8192, vocab=128k` → ~3.3 GB for logits; chunking over batch → ~3.3 GB; **fused single-sample loss → ~0.83 GB** [citation:Unsloth GRPO long-context](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context). The same idea is in verl's `use_dynamic_bsz` + `entropy_from_logits_with_chunking` and TRL's `use_logits_to_keep`.
2. **Sequence packing + token-based dynamic batching.** Pack multiple short sequences into one 64k forward, and bucket by *token count* rather than sample count. `verl`: `data.use_dynamic_bsz=True`, `actor_rollout_ref.actor.ppo_max_token_len_per_gpu=<n_tokens>`. This is essential when document lengths vary 10×.
3. **Sequence parallelism for the training forward.** Shard the 64k across GPUs: **DeepSpeed Ulysses** (all-to-all on heads, scales to very long sequences, requires `seq_len % cp_size == 0` head divisibility) or **Ring Attention** (blockwise KV passing, overlaps comm with compute, better when CP degree exceeds head count). OpenRLHF exposes both via `--ring-attn` / Ulysses SP and supports 64k+ training [citation:OpenRLHF README](https://github.com/OpenRLHF/OpenRLHF). Hybrid Ulysses+Ring is the usual recipe at 128k+.
4. **Don't keep a separate reference model in fp32 on GPU.** Freeze it, run it with vLLM/HF at bf16 with `use_cache=False`, or (common shortcut) drop the KL term entirely against an SFT anchor and rely on small LR + clip. verl supports `actor_rollout_ref.model.enable_activation_offload` and offloading the ref to CPU between phases.

### 5.2 Colocated vs. disaggregated

GRPO needs **vLLM (rollout) + FSDP/DeepSpeed (train)** on the same weights. Three deployment shapes:

| Shape | What | When |
|---|---|---|
| **Colocated (hybrid engine)** | Same GPUs alternate train/rollout; vLLM sleep/wake or weight-resync. verl HybridFlow, Unsloth, TRL `GRPOTrainer` | ≤8 GPUs, 64k prompt. Default choice. |
| **Rollout-only nodes** | Separate vLLM replicas for generation | ≥16 GPUs, rollout is >70% of step time |
| **Async/staleness-tolerant** | Generation runs continuously, training consumes stale samples (FlashREINFORCE, AReaL-style) | Very long rollouts where sync barriers waste >50% of wall clock |

For 64k prompts with `G=8`, rollout will be 70–85% of step time. If you have the nodes, disaggregation is worth more than any algorithmic tweak.

---

## 6. Concrete configs

### 6.1 verl + DAPO (recommended for 64k)

```bash
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  \
  `# ---- data: long prompt, short response ----' \
  data.train_files=data/meeting_64k.parquet \
  data.max_prompt_length=65536 \
  data.max_response_length=2048 \
  data.return_raw_chat=True \
  data.truncation='error' \          # never silently truncate the transcript
  data.filter_overlong_prompts=True \
  data.train_batch_size=32 \
  data.val_batch_size=256 \
  \
  `# ---- rollout ----' \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \                     # group size G  (>=2 mandatory for GRPO)
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=73728 \
  \
  `# ---- actor: memory ----' \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=73728 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=4 \   # shard 64k across 4 GPUs
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  \
  `# ---- DAPO: clip-higher ----' \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode="token-mean" \
  \
  `# ---- DAPO: dynamic sampling (group degeneracy) ----' \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.max_num_gen_batches=10 \
  algorithm.filter_groups.metric='score' \
  \
  `# ---- DAPO: overlong shaping (length-hack brake) ----' \
  reward_model.reward_manager=dapo \
  reward_model.overlong_buffer.enable=True \
  reward_model.overlong_buffer.len=1024 \
  reward_model.overlong_buffer.penalty_factor=0.5 \
  \
  trainer.n_gpus_per_node=8 trainer.nnodes=1 \
  trainer.total_epochs=15 trainer.save_freq=20 test_freq=10
```

How overlong shaping reads: with `max_response_length=2048` and `overlong_buffer.len=1024`, any output longer than **1024** tokens starts accruing a penalty that grows linearly from 0 at 1024 to `penalty_factor` (0.5) at 2048, and the DAPO reward manager additionally hard-penalises anything hitting the ceiling [citation:verl DAPO recipe](https://verl.readthedocs.io/en/latest/algo/dapo.html). The Ascend port documents the same semantics: penalty rises linearly from 0 to `penalty_factor` as length exceeds `max_response_length - overlong_buffer.len` [citation:DAPO multi-model optimization practice](https://ascend.github.io/docs/sources/_generated/sources/verl/examples/dapo_multi_model_optimization_practice.html).

For your template-constrained case set `overlong_buffer.len` ≈ 0.3–0.5 × `max_response_length`, penalty_factor 0.3–1.0. Too aggressive and the model learns to truncate mid-section instead.

Also switch the reward manager to `dapo` (not the default `naive`) or overlong shaping is silently ignored.

### 6.2 OpenRLHF (best if you want ZeRO + Ring/Ulysses SP with less config)

```bash
# GRPO, colocated vLLM, 64k prompt via sequence parallelism
deepspeed --num_gpus 8 openrlhf/cli/train_ppo_ray.py \
  --pretrain Qwen/Qwen3-8B \
  --dataset ./data/meeting_64k \
  --max_len 67584 \
  --max_prompt_len 65536 \
  --max_new_tokens 2048 \
  --prompt_samples_per_task 8 \          # G
  --eps_clip 0.2 --vmc_clip 0.28 \       # clip-higher
  --kl_coef 0.001 \
  --use_adaptive_learning_rate \
  --ds_ratio 0.4 \
  --zero_stage 3 --zero_param_dtype bf16 \
  --ring_attn_size 4 --ulysses_size 2 \  # 64k sharded across 8 GPUs
  --vllm_sync_backend nccl \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8
```

OpenRLHF implements long-sequence training via RingAttention and Ulysses, overlapping KV-block communication with blockwise attention/dense compute, which is what makes 64k prompts tractable without materialising the full sequence per GPU [citation:OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [citation:Ulysses + Ring-Attention](https://huggingface.co/blog/exploding-gradients/ulysses-ring-attention).

Recent work validates this shape of setup for GRPO specifically: DualKV composes with Ulysses sequence parallelism for ultra-long context and validates end-to-end GRPO at up to 64K, sharing the prompt KV across the group's samples — exactly your workload, since all `G` rollouts share one 64k prompt [citation:DualKV](https://arxiv.org/html/2605.15422). Watch for shared-prompt KV reuse in whichever framework you pick; with `G=8` and a 64k prompt it's an ~8× saving on the dominant KV term if implemented.

### 6.3 Unsloth (single-GPU, small model, prototyping)

Unsloth's long-context GRPO work targets exactly the memory-wall problem: flattened sequence-length chunking plus fused loss avoids materialising the full logits tensor, giving roughly 7× (claimed up to 12×) longer context with no accuracy or speed loss versus FA3/kernel/chunked-loss baselines. Published figures include Qwen3-8B GRPO at **110K context on one 80GB H100** via vLLM + QLoRA, 65K for gpt-oss BF16 LoRA, and ~20K for gpt-oss on 24GB [citation:Unsloth — GRPO with 7x longer context](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context).

The logits-sizing rule of thumb is worth internalising, because it tells you why 64k GRPO explodes on one card:

```
logits VRAM (GB) ≈ batch_size × context_len × vocab_dim / 1024³
```

At `batch=4`, `context=8192`, `vocab=128k` that's ~3.3 GB; fused single-sample loss cuts it to ~0.83 GB. Now substitute your numbers: `context=67584`, `vocab=151936` (Qwen), `batch=4` → ~38 GB for logits alone, before weights, optimizer, or KV cache. This is why per-sample fused loss and gradient checkpointing aren't optional for you.

```python
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-4B", max_seq_length=67584, load_in_4bit=True,
    full_fine_tuning=False)
model = FastLanguageModel.get_peft_model(
    model, r=32, target_modules=["q_proj","k_proj","v_proj","o_proj",
                                "gate_proj","up_proj","down_proj"],
    lora_alpha=64, use_gradient_checkpointing="unsloth")

cfg = GRPOConfig(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_generations=8,              # G; MUST be >=2 — GRPO has no critic
    max_completion_length=2048,
    temperature=1.0, beta=0.02,     # beta = KL to ref
    loss_type="grpo",               # "bnpo"/"dr_grpo" for length-normalisation variants
    scale_rewards="group",
    use_vllm=True, vllm_gpu_memory_utilization=0.4,
    gradient_checkpointing=True,
    optim="adamw_8bit")

trainer = GRPOTrainer(model=model, processing_class=tokenizer,
                      reward_funcs=[reward_meeting], train_dataset=ds, args=cfg)
```

Unsloth requires ≥2 generations per prompt (the group is the baseline). For LoRA, you can use the adapter itself as the reference model with the base as policy, removing the reference-model VRAM entirely — this is the trick that makes 64k feasible on one card.

**Realistic scope:** Unsloth is your R&D / ablation rig for 1.7–4B models. It is not a good fit for the final 7–8B run at 64k on multiple nodes, where verl's rollout/actor disaggregation wins.

---

## 7. RL for small models: where it beats plain distillation

Your conclusion that <4B needs fine-tuning or pipeline decomposition is correct, and RL is the mechanism that makes a 1.7–2.6B model punch above its weight on a *narrow, well-specified* task. The asymmetry matters:

**Distillation transfers a distribution. RL installs a constraint.**

A distilled 2B model reproduces the teacher's average behaviour, including its template drift, its verbosity habits, and its numeric sloppiness. RL with verifiable rewards installs behaviours that the teacher itself does not reliably exhibit — a 2B model trained with a strict schema + entity-fidelity reward will beat a 32B teacher *on those axes*, because the teacher has never been optimised for them.

What actually works, in order of reliability:

**1. Distill first, RL second — never RL from base.** RL from a cold base at 2B is miserable: reward variance is enormous, most groups are degenerate (all rollouts bad), dynamic sampling discards nearly every prompt, and you burn the budget learning to produce valid text. SFT to a competent template-follower first. RL then contributes a modest but real 3–8 point lift on structured-fidelity metrics, not a step change.

**2. Distil the teacher's *judgments*, not just its outputs.** For your judge reward, distil a Qwen3-32B judge into a 0.6–1.7B judge on 5–10k scored pairs. Then run the RL loop with the small judge. This is the single biggest cost reduction available to you and it keeps the judge in the loop at ~0 GPU-cost.

**3. Verifiable rewards matter more for SLMs than LLMs.** A 7–8B model can be nudged by a soft holistic preference. A 2B model has no capacity to spare, so every reward term should be exactly computable and cheap: JSON/schema validity, section presence and counts, speaker-name recall against the transcript, numeric/date fidelity, banned-phrase list, length band. Every soft term is a hacking surface a 2B model will find.

**4. Group size `G` should be larger for SLMs, not smaller.** Counterintuitive but important: at 2B the reward distribution within a group is noisier and more often degenerate, so `G=5` underestimates the baseline badly and dynamic sampling throws away most prompts. Use `G=8–16` with LoRA at reduced batch. This is the cheapest quality-per-dollar knob you have, because the prompt is shared across the group and only the ~500-token completion differs.

**5. Prefer DPO when the reward is purely preference-shaped.** If all you want is "human-preferring style," DPO on teacher-rated best/worst pairs from your own model reaches a similar endpoint at a fraction of the cost, with no rollout engine and no reward-hacking surface during training. Reserve GRPO for rewards DPO cannot express: composite scalar rewards, schema gates, topic-alignment scores. A clean way to frame it: **DPO is for taste, GRPO is for specifications.**

| Dimension | DPO | GRPO / DAPO |
|---|---|---|
| Data | preference pairs (chosen/rejected) | prompts only + reward fn |
| Reward expressiveness | implicit, via pairs | arbitrary scalar / composite |
| Hacking during training | bounded by offline pairs | active — needs mitigation stack |
| Rollout infra | none | vLLM colocated, G samples |
| Long-context cost | 2 fwd+bwd per pair, no sampling | G completions per prompt |
| Best for | style, tone, "human-likeness" | schema, fidelity, topic coverage, length control |
| Failure mode | distribution narrowing, verbosity bias | reward hacking, entropy collapse |

A defensible cheap pipeline for your feasibility study: SFT → DPO (for taste) → short GRPO run (~150–300 steps) with the verifiable composite reward (for specification). If GRPO's marginal gain over SFT→DPO is under ~5 points on your Mandarin quality metric — your stated significance threshold — stop there and spend the compute on data instead.

---

## 8. The 64k-specific question: single-pass RL vs. decomposed RL

This is where the field is actually moving, and it maps directly onto your segment-extract-merge plan.

**Option A — single-pass RL at 64k.** Straightforward to define, brutal to run. Every one of the `G` rollouts carries a 64k prompt through the reference forward and the actor forward/backward. Prompt KV is *identical* across the group, which is why shared-prompt KV work (DualKV-style) is the highest-leverage systems optimisation for precisely this workload. Quality ceiling is set by the model's effective context, which for your size class is the binding constraint — a 2B model with a nominal 128k window can be functionally unreliable at 64k regardless of how good the reward is. RL cannot buy you retrieval ability the architecture doesn't have.

**Option B — map-reduce RL.** Keep inference as segment-extract-merge, but RL-train *each component separately* at short context: an extractor trained at 8–16k with a coverage reward, and a merger trained at ~4k with a global-coherence + dedup reward. Both are cheap RL problems. The end-to-end system inherits the benefits without ever doing RL at 64k. The downside is credit assignment: the extractor's reward can't see whether its output helped the final summary. Mitigate by giving the extractor a reward computed against the *merged* result (a "was this fact present in the final summary" signal) in addition to its local reward.

**Option C — MemAgent-style multi-turn RL.** Train an agent that reads the document in segments over multiple turns, maintaining a bounded running memory state, with RL over the whole trajectory. MemAgent extends DAPO to long-context multi-turn reading and reports strong gains on 512k-token benchmarks, precisely because the model learns *what to keep in memory* rather than relying on attention over 512k tokens [citation:MemAgent](https://arxiv.org/abs/2507.02259). This is architecturally the best fit for on-device 64k: memory is a small fixed-size buffer you control, prefill happens in chunks that fit your KV budget, and the policy is trained — not prompted — for the compression decisions. It is also the most engineering to stand up (trajectory-level rewards, credit assignment across turns, an environment to hold state).

**Recommendation for a feasibility study:** Option B now, Option C as the research bet. Option B gets you a trainable, shippable system this quarter with the models you've already narrowed to. Option C is what you'd pursue if Option B's merge step proves to be the quality bottleneck — and it's the direction the long-context RL literature is heading, so the work transfers.

**Topic-guided RL (the MDS pattern) ports directly to your merge step.** The topic-reward formulation from the Multi-News / Multi-XScience work extracts topic phrases from the source set, extracts them from the candidate summary, builds a similarity matrix between the two sets, and takes the mean of row-wise maxima as the reward. For meetings, run it per-speaker and per-decision rather than per-topic — "topic" becomes "decision item," "action item," "owner," "deadline" — and the same mean-of-maxima score becomes a global-coverage reward for the merger that no ROUGE variant can approximate. Cache the source-side embeddings; they're constant across the group [citation:Topic-Guided RL for MDS](https://arxiv.org/abs/2509.09852).

---

## 9. Evaluation: how you'll know it worked

RL runs look good on the reward curve for embarrassingly long time before they break. Independent of the reward:

- **Held-out human eval, 50–100 transcripts, Mandarin-first.** Pairwise vs. the SFT/DPO baseline. This is your ground truth; everything else is a proxy. Track it at 2–3 checkpoints, not every step.
- **A fixed probe set of ~30 adversarial 50–64k transcripts**: long meetings with late-introduced decisions, numeric-heavy content (budgets, dates, headcounts), Mandarin-English code-switching, two speakers with similar names, and one deliberately unsummarisable transcript. Rerun the same probes every eval — you're watching for regressions, not progress.
- **Factual-fidelity spot audit**, hand-checked, on ~50 summaries. Numeric and entity errors are what kills trust in a meeting product; they're also what the judge under-detects.
- **Length distribution histogram**, overlaid across checkpoints. Bimodality is a leading indicator of a collapse you haven't diagnosed yet.
- **On-device latency, not just quality.** Since prefill is compute-bound in your target regime, track wall-clock prefill per 1,000 characters for the final GGUF export — RL changes output length, and a 40% length increase in the *summary* is cheap, but RL-induced changes in how the model handles the prompt (e.g. re-reading, restating transcript content) are not.

Beware: improvements on Multi-News / Multi-XScience / CNN-DM do not transfer to Mandarin meeting transcripts. Published MDS gains are real but on English news corpora with reference summaries. Your eval must be your own.

---

## 10. Suggested sequence for your study

1. **Build the scorer first** (~1 week). Verifiable reward functions + a distilled Mandarin judge + a 30-transcript human-labeled calibration set. Validate scorer–human Spearman ≥0.7 before touching any trainer. This gate is non-negotiable; skipping it is why most summarization RL attempts produce verbose garbage.
2. **SFT to plateau** with teacher-distilled synthetic data at 32–64k. Include long documents explicitly — models do not extrapolate length behaviour from 8k training to 64k inference.
3. **DPO** on best/worst pairs sampled from the SFT model, judged by your scorer ensemble. Cheap, low-risk, establishes a solid reference policy.
4. **Small-scale GRPO ablation on Unsloth, one GPU, 2B model, 8–16k context.** Purpose: tune reward weights, confirm no collapse, measure how fast length creeps. Don't discover your reward function is gameable at 64k on 8 GPUs.
5. **Scale to 64k on verl** with DAPO settings from §6.1, `G=8`, overlong buffer at 25% of max response length, dynamic sampling on. Budget ~200–400 steps; summarization RL converges fast and then decays.
6. **Decompose if needed** — move to Option B (extractor + merger, each RL-trained short-context) if single-pass quality at 64k is below threshold, which for a 2B model is the likely outcome.
7. **MemAgent-style multi-turn RL** only if 6 is your bottleneck and the study justifies the engineering.

The blunt summary: for long-document summarization, the algorithm is a solved problem and the infrastructure is a known one. GRPO with DAPO's four fixes on verl, at 64k, with sequence parallelism, is a well-trodden configuration. What determines whether you get a good summarizer is the reward function, the length control, and the discipline to stop training before your model learns to flatter your judge.

---

## Sources

### Algorithms & frameworks
- [verl — DAPO recipe documentation](https://verl.readthedocs.io/en/latest/algo/dapo.html) — overlong reward shaping, `reward_manager=dapo`, filter/overlong config keys
- [verl DAPO reproduction run script](https://github.com/verl-project/verl/blob/main/recipe/dapo/run_dapo_qwen2.5_32b_base_dapo.sh) — canonical hyperparameters (`clip_ratio_low/high`, `overlong_buffer`, `max_num_batched_tokens`)
- [verl DAPO quickstart](https://verl.readthedocs.io/en/latest/algo/dapo.html#quickstart) — rollout / batch sizing guidance
- [Ascend — DAPO multi-model optimization practice with verl](https://ascend.github.io/docs/sources/_generated/sources/verl/examples/dapo_multi_model_optimization_practice.html) — linear overlong penalty semantics (`max_response_length - overlong_buffer.len` → `penalty_factor`)
- [BytePlus — DAPO RL best practices with verl](https://docs.byteplus.com/en/docs/mlp/Repeat_DAPO_reinforcement_learning_training_best_practices_with_verl) — `enable_filter_groups`, overlong shaping notes
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) — Ray/vLLM/DeepSpeed RL stack, `--algo.advantage.estimator`, FlashREINFORCE
- [OpenRLHF sequence parallelism docs](https://github.com/OpenRLHF/OpenRLHF-Docs/blob/main/docs/source/sequence_parallelism.rst) — RingAttention for long-text training
- [Unsloth — GRPO with 7x longer context](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context) — flattened sequence-length chunking, fused loss, logits-memory formula, 110K@H100 figures
- [Unsloth — Memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl) — standby/prefetch, KV-cache and offload settings
- [Ulysses + Ring-Attention explainer](https://huggingface.co/blog/exploding-gradients/ulysses-ring-attention) — how ultra-long sequence parallelism is composed
- [DeepSpeed Ulysses — million-token contexts](https://huggingface.co/blog/ulysses-sp) — sequence-parallel foundations

### Papers
- [MemAgent: Reshaping Long-Context LLM with Multi-Turn RL](https://arxiv.org/abs/2507.02259) — multi-turn RL over segments with a learned memory state, extended DAPO, 512k context
- [Topic-Guided Reinforcement Learning with LLMs for Multi-Document Summarization](https://arxiv.org/abs/2509.09852) — GRPO with topic-alignment reward; Multi-News / Multi-XScience
- [DualKV: Shared-Prompt Flash Attention for Efficient RL Training](https://arxiv.org/html/2605.15422) — shared-prompt KV reuse + Ulysses SP, end-to-end GRPO to 64K
- [HTPO: exploration-exploitation balanced policy optimization](https://arxiv.org/html/2605.08283) — overlong-buffer ablation, entropy-token analysis
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) — the four techniques
- [GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300) — group-relative advantage estimator

### Datasets
- Multi-News, Multi-XScience — multi-document summarization (English news/scientific)
- MS-AMI, ICSI — meeting transcripts (English; limited Mandarin coverage)
- DialogSum — 13k dialogues, avg 131 tokens (dialogue summarization)
- RULER, MMLongBench-Doc — effective-context probes; use these, not nominal context length, when selecting models
