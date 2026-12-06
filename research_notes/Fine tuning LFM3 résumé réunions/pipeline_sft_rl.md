# Ordering and combining SFT, teacher distillation, DPO and RL for a 1-3B student on long-document summarization

Reading conventions. Every result carries its date and model size. "BIGGER" flags results from models much larger than 1-3B. "NOT SUMMARIZATION" flags results on math, code or general benchmarks. "LOCAL" marks facts from this project's own notes or code; no outside source confirms them, and they appear only under Inferences. No paper found combines all of: a 1-3B student, long-document input, and a sentence-level faithfulness reward. Everything below is therefore extrapolated to some degree.

Local context for interpreting the findings (LOCAL, from project memory): student LFM3-1.7B, teacher Qwen3.8-27B with thinking off. Teacher contradicted sentences 7/15/11 % on MS-dev/ali20/q12. SFT on 478 rejection-sampled rows gives student 31/40/26 %, supported 47/49/49 %. Zero-shot student 18 % on MS-dev on a different list-style prompt. Epoch sweep flat (89 vs 91/101/93 contradicted sentences on the selection split). BF16 86 vs Q4_0 89. Earlier DPO (p500c0) no net gain; on-policy DPO running. Earlier Gemma-4 E2B/E4B on-policy distillation: round 1 reduced contradictions per session by 2.3 and 1.37, round 2 null.

## Q1. What published pipelines exist for small-model post-training, and what did they gain?

### Takeaway
The dominant arrangement is SFT first, then a stage driven by the student's own samples (on-policy distillation or DPO on on-policy pairs), then optional RL, then sometimes merging; vendors rarely publish per-stage gains for small models. On-policy distillation has the best evidence for students near this size, but almost all of it is on math or short news summaries, and the gap to a 10x-larger teacher is reduced, not closed.

### Cited Findings

**Vendor pipelines at or near the target size**
- LFM3-1.7B (Oct 2026; 1.7B) model card: pre-training 22T tokens with mid-training that extends context to 256K; post-training in four stages: SFT (about 1.75T tokens), Mixed RL across domains with a length penalty, multi-domain on-policy distillation (six specialist RL teachers: code, math, tool use, long context, agentic, enterprise) "distilled back into a single model", then Agentic RL. Read through a fetch summarizer, not verbatim, and no technical report or per-stage numbers were found — [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- The same card calls the model "designed for local agents, tool calling, structured outputs, and domain-specific fine-tuning", says it is "not recommended for agentic coding or complex multi-step reasoning", advises retrieval or search for knowledge-heavy tasks, and lists TRL cookbook recipes: SFT for JSON extraction, DPO for "answering from retrieved documents, or declining", GRPO for tool calling in a 108-tool app, CPT for a language. No fine-tuning hyperparameters and nothing on long-document summarization — [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- The LFM3 blog reports 22T pre-training tokens, 256K context, and WebArena-Verified 38.42 vs 3.02 for LFM2.5-2.6B, without describing the post-training pipeline — [LiquidAI blog](https://huggingface.co/blog/LiquidAI/lfm3)
- LFM2 (Nov 2025; 350M, 700M, 1.2B, 2.6B, 8B-A1B): SFT, then preference alignment using on-policy samples, then model merging (soup, task arithmetic, TIES, DARE, DELLA, selected by harness). SFT corpus about 5.39M samples from 67 sources (9.24M from 79 for 8B-A1B), 3 epochs, LR 3e-5 to 1e-7 cosine, 500 warm-up steps, 32,768 context — [LFM2 report](https://arxiv.org/abs/2511.23404)
- LFM2 preference stage: about 1M conversations, N=5 samples from the SFT checkpoint, LLM-jury scored, highest = chosen, lowest = rejected, ties favor on-policy; instruction-following chosen refined with CLAIR; about 700,000 conversations after filtering. Generalized length-normalized DPO/APO-zero (example m=0.1, lambda=0.2), beta=5.0, LR 8e-7 to 8e-8, batch 2048, 2 epochs, context length 1024. No per-stage gain except IFEval attributed to CLAIR: LFM2-1.2B 74.89 vs Qwen3-1.7B 73.98; LFM2-2.6B 79.56 — [LFM2 report](https://arxiv.org/abs/2511.23404)
- LFM2 pre-training distillation (not post-training) uses decoupled tempered Top-K KD, K=32 teacher logits, a Bernoulli membership KL plus a conditional KL with temperature only inside Top-K, to avoid support mismatch — [LFM2 report](https://arxiv.org/abs/2511.23404). HF cards describe "custom DPO with length normalization and semi-online datasets" and "iterative model merging" — [LFM2-1.2B card](https://huggingface.co/LiquidAI/LFM2-1.2B)
- Qwen3 (May 2025; students 0.6B, 1.7B, 4B, 8B, 14B, 30B-A3B): strong-to-weak distillation replaces RL for small models: first off-policy on teacher outputs to "lay a solid foundation", then on-policy with student samples whose logits are aligned to Qwen3-32B or 235B-A22B by KL; larger models get RL. Per-stage numbers not extracted — [Qwen3 report](https://arxiv.org/abs/2505.09388)
- SmolLM3 and its training playbook: SFT, preference optimization (APO), optional RL (search snippet only, not read in full) — [SmolLM3 blog](https://huggingface.co/blog/smollm3)

**Open pipelines with per-stage numbers (BIGGER, NOT SUMMARIZATION)**
- Tülu 3 (Nov 2024; 8B, also 70B, 405B): SFT, length-normalized DPO, RLVR (PPO). 8B values SFT→DPO→RLVR: average 60.6→64.7→65.1; GSM8K 76.2→84.3→87.6; MATH 31.5→42.0→43.7; IFEval 72.8→81.1→82.4; AlpacaEval LC 12.4→33.5→34.5; TruthfulQA 46.8→56.1→55.0; Safety 93.1→87.2→85.5; PopQA 29.3→29.3→29.1. DPO did most of the work; RLVR added small targeted gains and small regressions on non-rewarded dimensions. RLVR starting from DPO or SFT reached the same verifiable reward; higher-KL runs produced over-optimized outputs. SFT LR 5e-6 for 8B, 2e-6 for 70B, 2 epochs optimal; DPO LR 2e-7 chosen for final 70B models — [Tülu 3](https://arxiv.org/abs/2411.15124)
- Olmo 3 (Dec 2025; 7B and 32B): separate data mixes for SFT, DPO and RL; reports "gains at each stage", and says contrastive preference data "expands the reasoning frontier ... beyond what SFT alone can provide and primes the model for effective reinforcement learning"; also RL-Zero, RL directly from base. Stage numbers not extracted — [Olmo 3](https://arxiv.org/abs/2512.13961)
- Phi-4 (Dec 2024; 14B, BIGGER): one SFT round (LR 1e-6, about 8B tokens), then DPO on pivotal-token pairs, then judge-guided DPO on about 850k pairs (GPT-4o judge on responses from GPT-4o, GPT-4t and its own model). SFT plus DPO pairs for refusing when unknown "greatly decreases hallucinations"; synthetic-only models underperformed on knowledge with more hallucination — [Phi-4](https://arxiv.org/abs/2412.08905)
- Zephyr (Oct 2023; 7B, BIGGER): distilled SFT (UltraChat) then distilled DPO (UltraFeedback), no human annotation — [Zephyr](https://arxiv.org/abs/2310.16944)

**Distillation methods, with the closest size and task match first**
- GKD (ICLR 2024; students T5-small 77M, T5-base 250M, T5-large 800M; teacher T5-XL about 3B; XSum, short news): on-policy distillation starting from an SFT-trained student. Compared with baseline KD, relative gains from the initial student of 2.1x on summarization, 1.7x on translation, 1.9x on arithmetic. On-policy GKD on 5 % of XSum (10K) without ground truth beat supervised KD and ImitKD with the entire dataset — [GKD](https://arxiv.org/abs/2306.13649)
- GKD also combined distillation with an RL faithfulness reward: T5-XXL NLI entailment score as reward, JSD(0.9) on-policy loss, weighted by alpha. Raising alpha raises ROUGE-2 and lowers the factual-consistency gain. The student ended up "more factually consistent ... compared to the teacher", with higher ROUGE-2 than RLEF. The authors warn "distillation alone might not improve factual consistency as even large models halluncinate" — [GKD](https://arxiv.org/abs/2306.13649)
- MiniLLM (2023, revised Jan 2026; 120M-13B): reverse KL with teacher-mixed sampling alpha=0.2. GPT-4 scores on DollyEval, SFT/KD/SeqKD/MiniLLM: GPT-2 120M 38.6/40.3/41.2/44.7 (teacher 1.5B 58.4); OPT 1.3B 52.6/52.7/51.0/60.7 (teacher 13B 70.3); OPT 2.7B 55.4/60.5/57.6/63.2. The 1.3B student closes roughly 45 % of the SFT-to-teacher gap by the numbers; scoring is an LLM judge on general instructions — [MiniLLM](https://arxiv.org/abs/2306.08543)
- OPD survey (v3, May 2026): DAgger reduces imitation error growth from O(eps T²) to O(eps T); at 95 % per-step accuracy a 10-step trajectory stays right only about 60 % of the time. It reports vOPD on Qwen3-1.7B and 4B +3 % average absolute over vanilla, up to +6.2 % on MATH500, up to 57.7 % less wall-clock than full vocabulary; AOPD (teacher Qwen2.5-Math-7B, students 1.5B and 7B) +4.09 from strong init and +8.34 from weak init on AIME/HMMT; AntiSD (4B-30B) matches GRPO in 2-10x fewer steps, up to 11.5 points; REOPOLD 6.7-12x sample efficiency; RLKD trained on 0.1 % of data. These are survey-reported, NOT SUMMARIZATION, not independently checked — [OPD survey](https://arxiv.org/html/2604.00626v3)
- The same survey describes OPSDL, where an evolving self-teacher sees a short evidence context while the student answers from a long document: "long-context gains coexist with small declines" on short-context benchmarks; and Ramos et al. (2026), teacher guidance alongside long-context reward optimization. Both are direct analogues of the local task, and neither original was read — [OPD survey](https://arxiv.org/html/2604.00626v3)
- The survey distinguishes curated teacher traces (DeepSeek-R1) from on-policy correction (Qwen3), and notes Qwen3's favorable comparison with RL "excludes teacher preparation". Compute guidance: under about 500 GPU-hours use prefix-truncated rollouts and offline caching; multi-stage pipelines above about 5000 GPU-hours — [OPD survey](https://arxiv.org/html/2604.00626v3)
- TGPO (May 2026; students Qwen2.5-Math 1.5B and 7B; teacher Qwen3-30B-A3B; math reasoning, NOT SUMMARIZATION): GRPO plus annealed teacher top-1 guidance, w_init 2e-3, zero by step 200, K=8 rollouts, 300 steps, LR 1e-6, about 35k prompts. 1.5B: TGPO-annealing 33.5, GRPO++ 32.2, on-policy distillation alone 16.2, base 16.0, KDRL 4.7. 7B: TGPO-annealing 45.6, GRPO++ 43.4, SFT 39.5, teacher 68.6. Cross-family reverse-KL "fails": collapse, gradient spikes and length drift after about 100 steps — [TGPO](https://arxiv.org/html/2605.13230v1)
- DistIL (June 2026; Qwen3-8B, science/code/math): forward cross-entropy on student-visited states with sequence-level credit; proves reverse KL and JS self-distillation do not guarantee monotonic improvement while forward CE does; needs no teacher logits (black-box teacher); reported better than SDPO, OPSD and GRPO. Numbers not extracted — [DistIL](https://arxiv.org/abs/2606.05152)
- Thinking Machines reproduced Qwen3-style on-policy distillation on Tinker with reverse KL as default; follow-up work reports success depends on student and teacher sharing compatible thinking patterns, and that supervising only overlap tokens matches full top-k. Search summaries only — [Tinker recipe](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/); [arXiv 2604.13016](https://arxiv.org/pdf/2604.13016v1)
- Distillation Scaling Laws (ICML 2025; about 143M-7.75B per its figure legend, English pre-training): student cross-entropy follows a power law in teacher cross-entropy, student size and tokens; stronger teachers help up to a capacity gap, beyond which a stronger teacher worsens the student. Pre-training, not post-training — [Busbridge et al.](https://arxiv.org/abs/2502.08606)

**Non-peer-reviewed small-model GRPO on summarization**
- Blog (Qwen2.5-0.5B, LFM-2.5-350M; 2,000 examples, 1 epoch; short Reddit TL;DR; lexical rewards): composite about 2.26-2.44 before GRPO, best 2.904 (LFM) and 2.817 (Qwen) after; length drift to 112-130 tokens P50 against about 25 for references; some rewards showed no gain (p=0.98). Not peer reviewed, and short inputs — [Yuvraj Singh](https://yuvrajsingh.io/posts/reddit-summarization-posts-grpo/)

### Inferences
- Order consensus: SFT → sample from that checkpoint → on-policy correction (KL or preference) → optional RL. KTO is the published exception, stating SFT can be skipped when the base is good enough. LFM3-1.7B already went through this sequence, including a long-context specialist teacher, so local SFT is a second SFT on top of a heavily post-trained policy, unlike the setups above, which start from a base or instruct model.
- Qwen3's rule (small models use distillation instead of RL) and TGPO's result (1.5B: OPD alone 16.2, base 16.0; guided GRPO 33.5) point in opposite directions. TGPO uses a cross-family setup and math, so the disagreement may be task-related and is unresolved.
- GKD is the closest structural match to the faithfulness problem, and its result is a warning: pure distillation inherits the teacher's faithfulness limits, while a faithfulness reward added to distillation exceeded the teacher on that metric. This suggests a combined objective, not "distill, then tune" as separate stages.
- A realistic expectation is gap reduction. In MiniLLM the 1.3B student closed about 45 % of the gap on a generic score, TGPO's 7B ended 23 points short of its teacher, and LOCAL round 2 of OPD was null. "Approaching" a 16x-larger teacher on contradictions has no published precedent at this task.
- LOCAL OPD round 1 on Gemma-4 had a real contradiction gain, which is the only long-document evidence in this set and is not outside-confirmed. On-policy KL for LFM3 from the current checkpoint is the arm most clearly untested, since the local LFM3 chain so far has only DPO after SFT.

### Gaps
- No per-stage numbers for LFM3, LFM2, Qwen3 small models or SmolLM3; LFM3's MOPD paper and its long-context teacher recipe were not found.
- OPSDL (Zhang et al. 2026) and Ramos et al. 2026 are the nearest long-context works. Only the survey's description was read.
- Olmo 3 and DistIL stage numbers were not extracted. CLAIR/APO gains are given only in aggregate: CLAIR plus APO improve Llama-3-8B by 7.65 % per the [APO paper](https://arxiv.org/abs/2408.06266) (8B, BIGGER).
- No published 1-3B pipeline on long-document (over 10k tokens) summarization with per-stage results was found.

## Q2. With a per-sentence faithfulness judge as reward, does RL beat DPO? Which methods need real-time judge calls? What about noise and cost?

### Takeaway
No head-to-head exists for this setting. The closest summarization evidence favors DPO with fine-grained LLM feedback on an 8B model, and its authors explicitly avoided PPO for long outputs on cost grounds; PPO beats DPO in controlled comparisons only with large batches and good rewards. Offline preference methods need no live judge; RL with a judge needs one per rollout, which published factuality work calls impractical unless a learned surrogate replaces it.

### Cited Findings

**Summarization with fine-grained LLM feedback**
- FeedSum/SummLlama (NAACL 2025; Llama3-8B, BIGGER; 125K pairs per config, 7 sources including MeetingBank, documents over 8K tokens excluded): automated faith/comp/conc for the base 0.864/0.583/0.450; DPO with low-quality coarse feedback 0.836/0.594/0.453 (faithfulness worse); high-quality coarse 0.878/0.595/0.514; multi-dimensional coarse 0.889/0.581/0.516; multi-dimensional fine-grained 0.931/0.614/0.659. Llama3-70B without tuning 0.931/0.596/0.487 — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FeedSum human evaluation on 420 pairs, 8B base 0.902/0.636/0.784, 70B base 0.953/0.659/0.792, low-quality feedback DPO 0.868/0.669/0.826, fine-grained DPO 0.980/0.697/0.959. So the 8B student beat a 10x-larger model, but the comparison is against untuned 70B; the DPO-tuned 70B stays higher at 0.950/0.632/0.754 automated — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FeedSum's feedback quality correlates with human composite scores at summary level: Spearman 0.358 (low), 0.470, 0.589, 0.649 (fine-grained) — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FeedSum on single dimensions: DPO-faith 0.942 faithfulness at -0.006 completeness; DPO-comp -0.018 faithfulness; DPO-conc +0.442 concision at -0.090 completeness. Averaging LoRA weights across these gave a balanced 0.902/0.608/0.591, below composite training at 0.931/0.614/0.659 — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FeedSum states PPO "is not well-suited for tasks with lengthy input and output, such as text summarization", because of autoregressive generation at each training step, and so focuses on DPO. That is a cost argument, and no PPO arm was run — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- Fine-Grained RLHF (2023; GPT-2/T5, small and old): PPO with density rewards after every sentence and separate reward models. Sentence-level toxicity 0.081 vs holistic RLHF 0.130 vs GPT-2 0.192, with better data efficiency; QA-Feedback collected 3,853 training examples at $1.65 and 6 minutes per example. Rewards came from learned models, not a live judge — [FG-RLHF](https://arxiv.org/abs/2306.01693)
- RLEF (2023; T5, XSum and TL;DR): reference-free entailment reward via RL improves factual consistency, "may come at the cost of less informative or more extractive summaries"; regularization is needed and T5-Base RL training had stability issues; entailment-only rewards risk degeneration — [RLEF](https://arxiv.org/abs/2306.00186)

**Factuality via preference learning**
- FactTune (Nov 2023; Llama-1 and Llama-2 7B, BIGGER; biographies, medical): DPO on self-sampled T=1.0 responses, all n-choose-2 pairs ordered by truthfulness score, no judge in the loop. % correct: Llama-2 bios SFT 0.701 (12.19 correct/5.19 incorrect), Chat 0.748, FactTune-FS 0.895 (17.06/2.00), confidence-based MC 0.846; medical 0.635→0.783; Llama-1 bios 0.568→0.812. Errors down 58 % and 40 % vs Llama-2-chat at 7B. Less conversational tone — [FactTune](https://arxiv.org/abs/2311.08401)
- FLAME (May 2024; Llama-2 70B, BIGGER; 500 train, 183 eval entities): standard alignment "fails to enhance factual accuracy". Bio FactScore: SFT 44.7, +DPO 42.3 (24.6 true/35.0 false), +DPO factual only 47.1 (19.8/23.9), SFT on RAG targets 49.5, then +DPO 46.3, +factual 47.9. DPO pushed toward RAG-model outputs hallucinated more than its SFT base — [FLAME](https://arxiv.org/abs/2405.01525)
- Mask-DPO (ICLR 2025; Llama3.1-8B, BIGGER; 8,046 training questions, 32 candidates each, LR 5e-6, 3 epochs): sentence labels mask wrong sentences in chosen and right sentences in rejected. In-domain FactScore 25.56 vs vanilla DPO 23.43, FactTune 22.67, base 19.43; out-of-domain bios 39.39 vs FactTune 37.97, base 30.29, Llama-70B 40.47. Mean over 5 runs; reward hacking "cannot be completely avoided" — [Mask-DPO](https://arxiv.org/html/2503.02846v1)
- FactAlign (Oct 2024; Gemma-2B, Phi-3-Mini 3.8B, Llama-3 8B; closest size): fKTO on 1,140 factuality prompts. Gemma-2B SFT F1@100 61.74, precision 77.41 → 86.51, 79.59; Phi-3 66.91 → 82.31; Llama-3 79.98 → 87.32. Claims per response 66.8 → 135.1; precision moves far less than F1, so by my reading F1 rises mainly through recall. Gemma ablations F1/precision: no iteration 77.10/78.44; no fKTO 73.12/73.27; no general data 61.33/65.72; no factuality data 68.86/69.93 — [FactAlign](https://arxiv.org/html/2410.01691v1)

**RL against DPO**
- Xu et al. (ICML 2024; Llama 7B, CodeLlama 13B and 34B, BIGGER): PPO beats DPO on every testbed once given large batches, advantage normalization and an EMA reference; DPO-Iter (regenerated data) sits in between. HH-RLHF GPT-4 PPO vs DPO 42/28/30 W/T/L; vs DPO-Iter 36/36/28. Small-batch PPO can degrade. The reward model is the limiting factor — [Is DPO superior to PPO?](https://arxiv.org/abs/2404.10719)
- RS-DPO (Feb 2024; Llama-2-7B, BIGGER): k=16 samples from SFT, pairs filtered on reward gap, no sampling during training. With the OA reward model, RS-DPO 74.92 at eta 0.85 vs PPO 69.83 and plain rejection sampling 71.00; WebGPT RM: 72.91 best vs PPO 65.17; SFT 60.20. So DPO on filtered on-policy pairs beat PPO in that setup, contradicting a simple reading of Xu et al. — [RS-DPO](https://arxiv.org/abs/2402.10038)
- CoT faithfulness on GSM8K, Dec 2025 (Qwen2.5 1.5B, 3B, 7B, 14B; about 1.2K DPO triplets; GRPO on 15 % of train; 4 rollouts; LR 5e-6): NLI/judge scores DPO vs GRPO: 1.5B 0.313/0.134 vs 0.476/0.120; 3B 0.150/0.074 vs 0.079/0.235; 7B 0.209/0.250 vs 0.470/0.374; 14B 0.314/0.576 vs 0.491/0.748. GRPO wins at larger scale and is less stable at small scale. NOT SUMMARIZATION — [GRPO vs DPO](https://arxiv.org/html/2512.22631v1)
- HyPO (NeurIPS 2024; Pythia 1.4B and 2.8B on TL;DR, closest size): DPO winrate 42.17 % (KL 44.90) vs HyPO 46.44 % (KL 27.07) at 1.4B; 44.39 % (68.95) vs 50.50 % (48.98) at 2.8B; 3 seeds, max generation 53 tokens. HyPO uses online unlabeled samples without any reward model; lower winrate than PPO. Search-snippet figures disagree with the paper; these are from its table — [HyPO](https://arxiv.org/abs/2406.01462)
- GRPO's signal vanishes when all samples in a group share the same outcome — [DistIL](https://arxiv.org/abs/2606.05152)

**Judge calls, noise and cost**
- FactScore rewards "relatively slow and expensive, using FActScore to directly provide rewards in online RL is impractical", hence a learned reward model; reward-model hallucinations undermine RL, and conservative reward models (+2 correct, -3 incorrect in that setup) reduce false facts with a similar true count (Llama-2 7B, BIGGER) — [Kang et al.](https://arxiv.org/abs/2403.05612)
- Small judges (Aug 2026; Qwen3-1.7B linear probe trained on GPT-4o labels; rubric-based long-form task): 100 training questions macro-F1 0.805, 500 → 0.828, 1000 → 0.834; RL policy score 0.232 → 0.643 vs 0.594 for an 8B generative judge; judge time 2.33 h vs 24.98 h (10.7x) — [Small judges for RL](https://arxiv.org/abs/2608.30005)
- LLM faithfulness metrics are influenced by the position of content in long documents, across eight datasets — [Positional bias](https://arxiv.org/abs/2410.23609). Hallucinations also concentrate late in long summaries ("hallucinate at the last") — [Hallucinate at the Last](https://arxiv.org/abs/2505.15291)
- Label noise is handled in TRL by `loss_type="robust"` with label_smoothing as flip probability in [0, 0.5), typical 0.1 — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- Reward hacking in precision terms: precision can be gamed by fewer statements — [FactAlign](https://arxiv.org/html/2410.01691v1); IFEval RL over-optimized at higher KL — [Tülu 3](https://arxiv.org/abs/2411.15124)

### Inferences
- For a sentence judge at this cost, the offline family is the sensible first attempt: FactTune and FactAlign show strong factuality gains from self-generated data without online scoring. FactAlign alone is at student size; its F1 gain is mostly recall through more claims, so it is not evidence that the contradicted share falls.
- RL's realistic entry is a learned probe (the small-judges result) trained on existing Haiku verdicts, or RL with a real judge on a tight budget. Cost estimate (inference only, using the LOCAL Haiku figure of $0.0009/unit and assuming 4 prompts × 8 rollouts × 300 steps × 20 sentences): about 192k judgments, $173 if a unit is a sentence, about $9 if a unit is a whole summary. Latency and long-prompt rollouts (LOCAL: 500 tokens against prompts of 16-65k) probably bind before money.
- LOCAL string-verifier result (AUC 0.62 vs judge) means cheap programmatic rewards are unsafe, which matches the need for good feedback in FeedSum (low-quality feedback lowered faithfulness).
- Judged sentence verdicts allow masking (Mask-DPO) that whole-summary rate pairs cannot exploit. Using rates throws away the most informative part of the existing Haiku output. This looks like the best low-cost change to the running on-policy DPO.
- Combine with a completeness guard: FeedSum's single-dimension and FLAME's pairs show that optimizing faithfulness alone trades off others, and RLEF warns of extractive degeneration.

### Gaps
- No direct comparison of RL vs DPO under a per-sentence faithfulness judge on long documents for any model size.
- Measured judge noise (test-retest flip rate) for sentence-level judges on long documents was not found; LOCAL figures exist elsewhere in the project.
- FeedSum's automated and human scores were the authors' metrics, not a contradiction rate. No conversion to "contradicted sentence %" is possible.

## Q3. Why does SFT on teacher outputs make a small student assert confident, ungrounded specifics? What counters exist?

### Takeaway
Multiple sources support the mechanism: an imitator learns the teacher's style and density faster than its ability to ground them, and models fill in what they cannot do with plausible output. Counters are making targets match the student's capacity, supervising the states the student actually visits, and adding an explicit faithfulness signal; more teacher data helps only at very large scale.

### Cited Findings
- Gudibande et al. (May 2023; 1.5-13B, 0.3M-150M tokens imitation data): imitation copies style, not factuality; crowd raters were fooled; closing the gap needs "an unwieldy amount of imitation data" or a more capable base — [Gudibande et al.](https://arxiv.org/abs/2305.15717)
- Kang et al. (2024; Llama-2 7B, BIGGER): a model's hallucinated predictions mimic its responses to unfamiliar finetuning examples, so changing the supervision of unfamiliar examples changes how it hallucinates — [Kang et al.](https://arxiv.org/abs/2403.05612)
- FLAME (2024; 70B, BIGGER): DPO toward RAG-model outputs hallucinated more than the SFT base; authors read this as forcing facts beyond the model's knowledge. Also SFT on RAG targets raised FactScore (44.7 → 49.5), so external targets are not harmful per se at SFT, at 70B — [FLAME](https://arxiv.org/abs/2405.01525)
- FeedSum (2025; 8B, BIGGER): SFT with references lost faithfulness and completeness: SFT-human 0.774/0.496, against base 0.864/0.583; SFT-best 0.894/0.551; SFT-faith 0.903/0.545; DPO-C4 0.931/0.614. SFT on human references hurt, SFT on faith-selected targets helped modestly on faithfulness only, and all SFT variants lost completeness relative to base except SFT-comp (0.597) — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- GKD: forward KL gives probability to low-teacher-probability tokens "which can result in hallucination and low-quality generations", particularly for a much lower-capacity student under temperature sampling; mode-seeking divergences do better at temperature sampling, and divergence matters little under greedy — [GKD](https://arxiv.org/abs/2306.13649)
- OPD survey: forward KL has a "hallucination zone"; forward KL is unbounded where student tokens have near-zero teacher probability; no single divergence dominates; a fixed teacher's continuation accuracy falls as student prefixes grow longer; some off-policy cold start is useful before on-policy — [OPD survey](https://arxiv.org/html/2604.00626v3)
- MiniLLM: reverse KL with on-policy sampling is motivated by the same forward-KL issue. Scores in Q1 — [MiniLLM](https://arxiv.org/abs/2306.08543)
- DistIL argues the opposite direction on theory: forward CE on student-visited states has a monotonic guarantee, reverse KL does not; TGPO finds reverse KL collapses cross-family. So the divergence debate is open, and "reverse KL is safer" is not settled — [DistIL](https://arxiv.org/abs/2606.05152); [TGPO](https://arxiv.org/html/2605.13230v1)
- DAgger analysis: sequential errors grow quadratically under off-policy training since the learner never trains on its own errors — [OPD survey](https://arxiv.org/html/2604.00626v3)
- Distillation Scaling Laws: past a capacity gap a stronger teacher hurts the student; at fixed student size the best teacher is not the strongest. Pre-training measurement — [Busbridge et al.](https://arxiv.org/abs/2502.08606)
- Phi-4 (14B): SFT plus DPO pairs that teach "not knowing" reduce hallucination at the cost of attempting fewer questions. F1 on SimpleQA was higher for base than final, yet authors prefer the final behavior — [Phi-4](https://arxiv.org/abs/2412.08905)
- Hallucination concentrates late in long generations — [Hallucinate at the Last](https://arxiv.org/abs/2505.15291)

### Inferences
- LOCAL data fit but do not prove this mechanism: teacher 7-15 %, trained student 26-40 % and supported only 47-49 %, flat with epochs, and quantization not responsible. Flat epochs, in particular, suggest the student has saturated what it can imitate. Three things remain confounded: (a) capacity to bind names/numbers across long context, (b) target density, as the one-fact-per-sentence format demands many concrete anchors, and (c) prompt format. The 18 % zero-shot was on a list prompt judged earlier and cannot be compared directly.
- A direct test would run zero-shot LFM3 base on the exact 500F prompt with the same judge, on the same sessions. If base-500F is near 18 %, SFT caused the regression and DPO/OPD from base becomes the favored arm. If it is near 30 %, the prompt format/density is the main cause and SFT is not the problem. This is the cheapest informative experiment suggested by the literature above.
- The literature suggests lower-density targets the student can actually ground. Candidates: student-sampled best-of-k as targets (FactTune-like self-generated positives), or teacher summaries with Mask-DPO-style exclusion of unsupported sentences. Rejection sampling at 7.7 % filters the teacher's errors, but not the student's inability to reproduce the teacher's facts, which is what Kang and FLAME describe.
- LOCAL binding contradictions (張冠李戴, per contradiction-root-causes memory) are an attention/binding failure. Literature on style imitation does not directly address binding across very long contexts; this is an extrapolation.

### Gaps
- No controlled study measures unfaithfulness of small students as a function of target density or teacher-student size ratio on grounded summarization.
- Nothing found separates "knowledge" hallucination (FactTune, FLAME, closed-book) from "grounded" extrinsic/contradiction errors in long documents. Those findings may transfer imperfectly, since this task has the evidence in the prompt.

## Q4. Why might DPO give no net gain, and what makes it work?

### Takeaway
Documented failure causes are: off-policy or narrow-coverage pairs, near-identical pairs raising only differing tokens, noisy or low-quality labels, length bias, stale data, and rewarding facts beyond capacity. Working recipes use on-policy samples, large score gaps, sentence-level signal, length normalization, low LR or high beta, and refreshed iterations.

### Cited Findings

**Coverage and on-policy data**
- Global coverage is necessary and sufficient for offline contrastive methods, while partial coverage suffices online; DPO overfits in KL across 5 epochs (validation KL grows). 8B base MT-Bench 8.10, DPO 7.75, HyPO 8.09 (BIGGER) — [HyPO](https://arxiv.org/abs/2406.01462)
- DPO misspecification comes from narrow data coverage; iterating with regenerated data improves it — [Xu et al.](https://arxiv.org/abs/2404.10719)
- FactAlign: repeated epochs on the same data degrade as data "goes stale"; 3 iterations with fresh samples at 1 epoch each; dropping iteration costs F1 86.51 → 77.10 at 2B — [FactAlign](https://arxiv.org/html/2410.01691v1)
- Tülu 3: DPO gains scale with unique prompts; duplicating 64k prompts to 383k instances gave a similar result; length-normalized DPO beat SimPO in their tests — [Tülu 3](https://arxiv.org/abs/2411.15124)
- KTO paper (Feb 2024; 1-30B): "SFT is always needed for best results with DPO"; KTO lets you skip SFT when the pretrained model is good enough; works with binary labels and up to 90 % fewer desirable examples; "no one HALO is universally superior". An offline PPO baseline on dummy rewards matches DPO at most scales but lags at 30B and is hyperparameter-sensitive — [KTO](https://arxiv.org/abs/2402.01306)

**Pair construction**
- DPO can reduce the likelihood of the preferred text as long as the relative gap grows; with low-edit-distance pairs, it raises the differing token and lowers subsequent tokens (Smaug 7-72B). DPOP adds a chosen-preserving term — [DPOP](https://arxiv.org/abs/2402.13228)
- TRL docs: DPO in practice "is typically achieved by suppressing the likelihood of dispreferred completions rather than by increasing the likelihood of preferred ones" — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- RS-DPO: a gap threshold matters; WebGPT OA RM 74.92 at eta 0.85 but 67.56 at 0.80, where low-gap pairs dilute; best-vs-worst and best-vs-random (69.17, 69.90) beat original annotations (65.55) — [RS-DPO](https://arxiv.org/abs/2402.10038)
- CLAIR/APO (Aug 2024; Llama-3-8B, BIGGER): preference data gives a better signal when responses are contrastive. Token Jaccard / Levenshtein between winner and loser: CLAIR revisions 43.11 / 1108, on-policy judge 39.06 / 1258, off-policy judge 18.05 / 1203, stronger-model-preferred 24.35 / 1607, so on-policy judged pairs are already close to revisions. CLAIR plus APO improve the model by 7.65 % on MixEval-Hard. This stance on high-overlap pairs is in tension with DPOP's warning on low-edit pairs; APO's anchoring is a different answer to that problem — [APO](https://arxiv.org/abs/2408.06266)
- Mask-DPO: whole-response labels contain mixed truth, and masking addresses this. 25.56 vs 23.43 for plain DPO — [Mask-DPO](https://arxiv.org/html/2503.02846v1)
- FeedSum: coarse judges chose LLM summaries as "chosen" 89.3-94.9 % of the time, so pairs lacked diversity, the reason offered for weak gains; low-quality feedback lowered faithfulness — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FLAME: DPO pairs on external targets beyond capacity harm factuality — [FLAME](https://arxiv.org/abs/2405.01525)

**Hyperparameters and variants**
- Published full-model DPO LRs: LFM2 8e-7 (beta 5, length-normalized) — [LFM2](https://arxiv.org/abs/2511.23404); Tülu 2e-7 to 5e-7 — [Tülu 3](https://arxiv.org/abs/2411.15124); FactAlign 5e-7 (beta 0.1, beta_f 0.5, lambda 2) — [FactAlign](https://arxiv.org/html/2410.01691v1); Mask-DPO 5e-6 — [Mask-DPO](https://arxiv.org/html/2503.02846v1); DPO comparison 1e-6, beta 0.1 — [Xu et al.](https://arxiv.org/abs/2404.10719)
- TRL defaults: LR 1e-6, beta 0.1, `max_length` 1024 with keep_start truncation; the tip says adapters typically use higher LR (around 1e-5); loss types include `sigmoid_norm` (SimPO-style length norm), `ipo`, `robust`, `apo_zero`, `apo_down`, `exo_pair`, `sft`. `apo_zero` boosts winners and pushes losers down when the model underperforms winners; multi-loss mixes and TR-DPO reference sync are available (not with PEFT) — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- SimPO (May 2024; Llama-3-8B): length normalization plus margin; up to +6.4 points on AlpacaEval 2 over DPO; 8B LC base 26.0, DPO 40.3, SimPO 44.7; removing length normalization hurts most — [SimPO](https://arxiv.org/abs/2405.14734)
- IPO: argues the logit transform overfits and proposes an identity transform; a regularization parameter replaces beta — [IPO](https://arxiv.org/abs/2310.12036). ORPO removes the reference model — [ORPO](https://arxiv.org/abs/2403.07691). Their relevance here is indirect: no faithful summarization result for either was found.
- Standard DPO matched PPO on TL;DR summarization at a 2023 scale (short outputs) — [DPO](https://arxiv.org/abs/2305.18290)

### Inferences
- LOCAL code check, `distill/dpo_hf.py` and `scripts/lfm3_p500f_dpo.sh`: LoRA rank 16 on all linear layers, lr 1e-5, beta 0.1, summed log-probs without length normalization, label smoothing 0.1, NLL 0.2 on chosen, whole-summary pairs, 2 epochs, no truncation of prompts. Against literature:
  - LR 1e-5 matches TRL's LoRA tip, so it is not out of range for adapters, even though it is 12-50x full-model LRs. Comparing LoRA to full-model LRs is imprecise, so LR is not an established cause of the no-gain result.
  - The local NLL term resembles DPOP/`sft` mixes, so the chosen-reduction failure is at least partly mitigated. No truncation means TRL's 1024 default pitfall does not apply to this script.
  - Summed log-probs with beta 0.1 on roughly 500-token completions: the margin scale differs greatly from length-normalized recipes, and SimPO/Tülu found normalization matters. `apo_zero`-like normalization with m and lambda is an untested candidate. LFM2's beta 5 is for normalized margins and is not transferable to summed margins.
  - Whole-summary labels on near-identical samples of one model are the setting Mask-DPO and DPOP warn about. Per-sentence labels already exist, so masked pairs are cheap.
  - Two epochs on one set of samples are at odds with FactAlign's stale-data result and HyPO's KL growth. Fresh samples per epoch with 1 epoch each is the alternative.
- Likely causes of the earlier no-gain DPO, in order of plausibility (inference, not tested): (1) gaps too small relative to judge noise; (2) mixed-truth pairs with whole-summary labels; (3) staleness and KL drift with 2 epochs; (4) too few unique prompts for an all-linear LoRA.
- A cheap diagnostic: compute the test-retest gap of the judge on the same summaries, then keep only pairs with a gap larger than that. If few survive, DPO lacks signal regardless of settings.
- Gate DPO runs on KL drift, length and supported count, as with `rewards/margins` in TRL logs: margin rising while dev faithfulness stays flat signals rejected-suppression without improved quality.

### Gaps
- No RPO paper was found; I could not verify what that name refers to.
- IPO, ORPO and SimPO have no result on faithfulness in long-document summarization. No source compares them for that case.
- No published guidance found for beta with summed log-probs on 500-token outputs.
- On-policy DPO results on 1-3B long-document summarization with a sentence judge were not found.

## Q5. How many samples does each stage need? Is about 500 long-document examples adequate?

### Takeaway
Published scales run from hundreds of topics (narrow factuality tuning at 7-8B) up to millions (vendor SFT); FeedSum's summarization-specific figure is around 50K pairs, with significant improvement from 13K. About 500 long documents is plausibly usable for a narrow on-policy stage with several samples per document, but is well below any published scale for task-level summarization SFT, and prompt diversity appears to matter more than extra responses per prompt.

### Cited Findings
- FeedSum (Llama3-8B, BIGGER; 14K documents): significant improvement "with as few as 13K summary feedback pairs", near plateau after 46K; "around 50K feedback pairs" reasonable — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- FactTune: 296 bios with 10 responses each (about 13k pairs by n-choose-2), and 150 medical conditions × 6 questions × 6 responses, gave large gains at 7B — [FactTune](https://arxiv.org/abs/2311.08401)
- FLAME: 500 training entities at 70B moved FactScore only a few points — [FLAME](https://arxiv.org/abs/2405.01525)
- FactAlign: 1,140 factuality prompts plus general data at 2-8B; general data matters (F1 86.51 vs 61.33 without it at Gemma-2B) — [FactAlign](https://arxiv.org/html/2410.01691v1)
- Mask-DPO: scores by topics 894/1,788/2,682 = 65.04/71.56/77.53 %; by questions per topic 1/2/3 = 69.03/73.03/77.53 %. Topic diversity beat more questions — [Mask-DPO](https://arxiv.org/html/2503.02846v1)
- RS-DPO: about 3.4K to 64K pairs, Llama-2-7B, with gains rising until low-gap pairs dilute — [RS-DPO](https://arxiv.org/abs/2402.10038)
- CoT comparison: about 1.2K DPO triplets on small Qwen2.5 — [GRPO vs DPO](https://arxiv.org/html/2512.22631v1)
- GKD: subsampled XSum at 1K (0.5 %), 10K (5 %), 50K (25 %); on-policy at 5 % without labels beat fully supervised baselines on XSum — [GKD](https://arxiv.org/abs/2306.13649)
- Tülu: more than 270K mixed DPO instances at 8B; duplicating prompts added nothing — [Tülu 3](https://arxiv.org/abs/2411.15124)
- LFM2: 5.39M SFT samples and about 700K preference conversations; LFM3 card about 1.75T post-training SFT tokens — [LFM2](https://arxiv.org/abs/2511.23404); [LFM3-1.7B card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Phi-4 used about 850k judge pairs at 14B — [Phi-4](https://arxiv.org/abs/2412.08905)
- TGPO: 35k prompts but just 300 steps × K=8 — [TGPO](https://arxiv.org/html/2605.13230v1)
- Survey-reported RLKD at 0.1 % of data and sample-efficiency multipliers of up to 12x show that on-policy distillation is data-frugal in math tasks — [OPD survey](https://arxiv.org/html/2604.00626v3)
- Imitation at large token counts still falls short per Gudibande et al. at 0.3M to 150M tokens — [Gudibande et al.](https://arxiv.org/abs/2305.15717)

### Inferences
- A long-document row carries one prompt but many sentence-level decisions: with 20 sentences per summary and sampling k=4 per document, 500 documents yield about 40K sentence labels. Those are correlated within documents, and no source validates sentence counts as equivalent to independent examples. This is an argument for sentence masking and for on-policy methods over whole-summary SFT.
- Local train data of 478 rows (LOCAL) is near FLAME/FactTune-level prompt counts and well under FeedSum's 13K pairs. Tülu and Mask-DPO indicate that more unique documents help more than more samples per document, which supports the AISHELL-4 data addition (LOCAL, 149 sessions), but only if that domain matches the target.
- With 500 documents, on-policy KL is preferable because each token supplies a teacher target, and GKD shows it can reach its gains with few samples. This is an extrapolation from short news articles.
- LFM2/LFM3's huge SFT numbers are for general capability. A domain SFT on a post-trained model is adaptation and needs far less; no source gives the required size for that specific case.

### Gaps
- No learning curve exists for long-document inputs (over 10k tokens) in any stage. The closest, FeedSum, excludes documents over 8K tokens.
- No published result establishes how much sentence-level labels substitute for document count.

## Q6. What are practical stopping rules and go/no-go gates between stages?

### Takeaway
I found no formal published stopping rule for this pipeline; available guidance comes from reported failure signals and iteration designs. Gates should be built from joint fact counts (supported and contradicted, never precision alone), multi-domain dev sets, drift signals, and a noise-calibrated minimum effect.

### Cited Findings
- Count correct and incorrect jointly: FactTune reports both (17.06 correct / 2.00 incorrect), showing error reduction without loss of true claims — [FactTune](https://arxiv.org/abs/2311.08401); Kang similarly (false facts down with similar true count) — [Kang et al.](https://arxiv.org/abs/2403.05612)
- Precision alone can be gamed by making fewer statements, so report F1@K — [FactAlign](https://arxiv.org/html/2410.01691v1). Conversely, Phi-4's F1 falls while authors prefer the safer behavior, a reminder that the metric must match product intent — [Phi-4](https://arxiv.org/abs/2412.08905)
- Rollback signals during training: validation KL growth for DPO across 5 epochs — [HyPO](https://arxiv.org/abs/2406.01462); response-length drift and gradient spikes after about 100 steps, with responses saturating at 8,192 tokens at 1.5B — [TGPO](https://arxiv.org/html/2605.13230v1); high-KL runs over-optimized — [Tülu 3](https://arxiv.org/abs/2411.15124); length drift with lexical rewards — [Yuvraj Singh](https://yuvrajsingh.io/posts/reddit-summarization-posts-grpo/); reward_std plateau — [Yuvraj Singh](https://yuvrajsingh.io/posts/reddit-summarization-posts-grpo/)
- Fixed budgets rather than convergence: TGPO anneals teacher guidance to zero at step 200 of 300 — [TGPO](https://arxiv.org/html/2605.13230v1). FactAlign uses 3 iterations, 1 epoch each — [FactAlign](https://arxiv.org/html/2410.01691v1). LFM2 and Tülu use 2 epochs for preference — [LFM2](https://arxiv.org/abs/2511.23404); [Tülu 3](https://arxiv.org/abs/2411.15124)
- Multi-seed and multi-domain evaluations: Mask-DPO gives a mean of 5 runs and an out-of-domain test — [Mask-DPO](https://arxiv.org/html/2503.02846v1); HyPO uses 3 seeds — [HyPO](https://arxiv.org/abs/2406.01462)
- Merging as a selection-gated final stage: selection by harness — [LFM2](https://arxiv.org/abs/2511.23404); LoRA averaging balanced dimensions but was below composite training in FeedSum — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- Non-rewarded regressions must be monitored: 8B TruthfulQA and Safety fell at RLVR — [Tülu 3](https://arxiv.org/abs/2411.15124); summarization: faith vs completeness trade-offs — [FeedSum](https://aclanthology.org/2025.naacl-long.38.pdf)
- Judges favored human summaries on faithfulness/informativeness in one study, while gold summaries scored lower than zero-shot LLM ones in another. Metric meaning is setting-dependent — [arXiv 2606.08000](https://arxiv.org/abs/2606.08000); [SummaCConv](https://arxiv.org/abs/2509.09852)
- Compute budget as a gate: multi-stage pipelines above about 5000 GPU-hours — [OPD survey](https://arxiv.org/html/2604.00626v3)

### Inferences
Proposed gates (my synthesis, not published; thresholds should be set from local noise):
- Before any stage: measure judge test-retest and session-bootstrap CIs on all three domains (LOCAL project rule requires MS-dev, q12, ali20). Treat any change within CI as null. LOCAL noted ali20 noise of about ±8 points and IVOD-38 ±2.
- Gate 0, baseline: same prompt, same judge on the untuned base. Without it, no stage can be credited or blamed. If base on the 500F prompt beats SFT, skip SFT from that branch (KTO notes this is viable).
- Gate 1, SFT → next stage: continue only if SFT beats base on the joint metric, or if SFT is needed for format/length compliance. Pick the earliest epoch, as local epochs are flat.
- Gate 2, on-policy stage: run one round, compare contradicted count and supported count per session. Stop after a null round (LOCAL round 2 pattern), since no outside source supports running on after a null.
- Gate 3, RL only if: signal survives Gate 0 noise, a cheap reward exists (trained probe with F1 above about 0.8, as in the small-judge result), and DPO/OPD plateaued above criterion. Abort on length drift, gradient spikes, or margin rising without dev movement.
- Gate 4, final: Q4_0 dev check on all domains, plus a merge/average arm as a low-cost final selection, reporting recall alongside contradiction.

### Gaps
- No paper gives a validated stopping rule for fine-tuning a small model to a teacher, including a criterion for when a capacity limit is reached. The survey sections read also gave none; its Section 9 on evaluation (Teacher Reliability, Failure Modes) was only partly read.
- No study estimates how much of the teacher gap is reachable for a given student/teacher ratio on a faithfulness metric, so "capacity floor" cannot be set from the literature. Estimating it locally by comparing arms is the only route found.
