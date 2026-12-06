# Training methods for faithful, correctly attributed summaries from small LLMs, and the QAT question

Evidence tags: **[read]** = I read the numbers in the paper's text or tables. **[fetch]** = a fetch model extracted them from the page, and I did not check the table myself. **[snippet]** = search summary only, treat as a lead. **[local]** = this project's memory or the assignment, not literature.

No result below was measured on a 1.7B model summarizing a long meeting. The smallest modern LLMs with faithfulness numbers are Qwen2.5 0.5-7B (TrueBrief). The attribution-training papers use 7-9B models and mostly QA tasks.

## Which methods have measured faithfulness gains in summarization?

### Takeaway
Training on attributed outputs and judge-scored DPO have the strongest measured effects, but on 7-9B models and on QA or closed-book tasks. On true small models (0.5-3B) the only direct result, TrueBrief, is small (+0.02 to +0.03 F_score). Explicit extract-first prompting without training is mixed and can hurt.

### Cited Findings

**Attribution-first training**
- [read] LongCite (Llama-3.1-8B, GLM-4-9B, 45k rows, long-context QA including GovReport): citation F1 +6.4/+3.6 over GPT-4o. Correctness rose 16%/28% over the same models trained on the same QA pairs without citations. Manual comparison credits better evidence location and more uniform use of the context. — [LongCite](https://arxiv.org/pdf/2409.02897v2)
- [read] The same paper reports that asking untrained LLMs to cite in-context usually lowers correctness (correctness ratio below 100%), while training on citation data gives a ratio above 100% on all datasets. Its data pipeline writes the answer first and adds citations afterward, which avoids that correctness loss; one-pass construction had higher citation F1 but lower correctness. The trained models beat their own pipeline (F1 72.0/69.2 vs 65.8). — [LongCite](https://arxiv.org/pdf/2409.02897v2)
- [fetch] RECLAIM (interleaved reference then claim; Llama3-8B, two LoRA adapters; QA): citation accuracy 92.1/89.9/90.1 vs ALCE with ChatGPT at 74.5/57.8/66.7. Llama2-7B reaches 89.5/86.3/86.3, with weaker fluency and correctness. Answer correctness is mixed: 53.5 vs 48.9 on ASQA, but about 18 vs 21 and 14 vs 20 on the two claim-recall datasets. — [RECLAIM](https://arxiv.org/html/2407.01796)

**Judge-scored preference training**
- [fetch] FactTune (Llama 7B, DPO, judge-derived preferences from samples at temperature 1.0; about 296 and 900 training prompts). Error reduction vs SFT with FactScore-based scoring: biographies 56.5% (Llama-1) and 64.9% (Llama-2); medical QA 20.8% and 40.5%. The reference-free variant gives 49.8/48.5% and 3.2/18.9%. This is closed-book factuality, not faithfulness to a document. — [FactTune](https://arxiv.org/html/2311.08401)
- [fetch] TrueBrief (Qwen2.5, the only small-model summarization DPO result found). F_score base to DPO: 0.5B 0.64→0.66, 1.5B 0.65→0.68, 3B 0.68→0.70, 7B 0.68→0.71. Rejected samples come from named-entity replacement and from paraphrases adding unverifiable content. Its Table 1 shows 0.71-0.77 for 0.5B, which does not obviously match Table 2, so verify before relying on it. — [TrueBrief](https://arxiv.org/html/2601.04212)

**Contrastive training, including wrong-reference errors** (see the attribution section for numbers)
- [fetch] ConFiT and [read] speaker-aware contrastive learning both reduce reference or speaker errors on BART-class seq2seq models and short dialogues. — [ConFiT](https://ar5iv.labs.arxiv.org/html/2112.08713); [Geng et al.](https://aclanthology.org/2022.coling-1.569.pdf)

**Sentence-level rewards**
- [snippet] Fine-Grained RLHF scores factuality per sentence (-1/+1) using human labels. Its dense-versus-whole-sequence comparison was run on toxicity, not faithfulness. — [FG-RLHF](https://arxiv.org/abs/2306.01693v2)
- [snippet] Entailment-reward RL for summarization applies the reward at end of sequence, and FoRAG uses sentence and subclaim scoring for web long-form QA. I did not retrieve effect sizes for either. — [ACL 2023](https://preview.aclanthology.org/moar-dois/2023.acl-long.344.pdf); [FoRAG](https://arxiv.org/pdf/2406.13779)
- [snippet] A non-peer-reviewed preprint (extractive condensation, FLAN-T5-base LoRA, PPO with a speaker-attribution reward) reports +0.16 speaker-attributed faithfulness over BART-large on SAMSum/DialogSum. — [Research Square](https://www.researchsquare.com/article/rs-10342919)

**Decoding-time methods**
- [fetch] Context-aware decoding, FactKB gain (differences computed from the table), CNN-DM/XSUM: FLAN-T5 3B +3.7/+4.0, FLAN-T5 11B +2.7/+5.2, OPT 13B +6.3/+17.7, LLaMA 13B +10.6/+19.9, LLaMA 30B +11.0/+18.7, with α=0.5. These are short news documents and nothing is under 3B. — [CAD](https://ar5iv.labs.arxiv.org/html/2305.14739)
- [snippet] FECS claims consistent gains across model sizes on summarization and dialogue. No numbers retrieved. — [FECS](https://core.ac.uk/works/152814699)

**Extract-then-abstract prompting**
- [fetch] GPT-4.1 across 8 datasets (none are meetings), SummaC/AlignScore: 0-shot vanilla 34.13/72.18, E2A 33.83/61.72, Plan 29.51/60.27; 2-shot vanilla 35.27/57.58, E2A 33.11/59.51, Plan 29.85/60.57. Variance by dataset is very large: 0-shot AlignScore on long-form ArXiv is 56.25 vanilla vs 12.12 E2A, while WikiHow is 40.70 vs 88.49. — [Understanding LLM Reasoning](https://arxiv.org/html/2512.03503v1)
- [snippet] Extract-then-generate with ChatGPT reports a large faithfulness gain, and a causal analysis argues extraction helps; extractive output can itself be unfaithful. — [Zhang et al.](https://arxiv.org/pdf/2304.04193); [2212.09726](https://arxiv.org/pdf/2212.09726); [2209.03549](https://arxiv.org/pdf/2209.03549)

### Inferences

**Ranked for LFM3-1.7B (my judgement; order weighs relevance and evidence, and no effect size transfers directly)**

| Rank | Method | Best evidence | Model size shown | Targets binding? | Decode cost |
|---|---|---|---|---|---|
| 1 | SFT on attributed targets (anchor and speaker before each claim, added post hoc to teacher prose) | correctness +16/28%; citation accuracy about 90 vs 66 | 7-9B, QA | Plausibly, by forcing lookup first | + anchor tokens |
| 2 | DPO with judge-scored samples plus injected speaker, number and decision swaps | 49-65% error cut (bios), 3-40% (medical), +0.02-0.03 F (0.5-3B) | 7B; 0.5-7B | Yes, if the rejected set is built for it | None |
| 3 | Contrastive or wrong-reference negatives | Wrong Reference -7 to -33 pts; speaker errors -36.4% | BART-class, short dialogues | Directly | None |
| 4 | On-policy distillation | math 13.5→23.1 at 1.7B; local round 1 positive | 1.7B teacher 30B, math | Not specifically | None |
| 5 | Sentence-level RL reward from the judge | No faithfulness effect size retrieved | Big or old models | If the reward is typed | None |
| 6 | Contrastive decoding (CAD) | FactKB +3.7 to +19.9 | 3-30B, news | Probably not | About 2 forward passes per token |
| 7 | Extract-first prompt, no training | Mixed, can be strongly negative | GPT-4.1 | Unknown | + plan tokens |
| 8 | QAT | No faithfulness measurement | 4-12B accuracy benchmarks | Unknown | None |

- Ranks 1 and 2 can be combined, and rank 3's idea can be expressed as rank 2's rejected set, which avoids porting an encoder contrastive loss to a decoder-only LLM.
- CAD amplifies what the context contributes over the model's prior. A binding error uses content that is in the context but assigns it to the wrong person, so CAD's mechanism does not obviously address it, and its running cost is a poor fit on device. This is reasoning, not a measured result.
- A prompt-only test of citations would understate method 1, since LongCite shows prompting and training move correctness in opposite directions.

### Gaps
- No study of these methods on meeting-length input with a model under 3B.
- Self-RAG, ContextCite, attributed QA and CLIFF were not retrieved, so I report no numbers for them. ALCE appears only as RECLAIM's baseline.
- No unlikelihood-loss result on a modern small LLM was found.
- No literature found on grammar-constrained decoding for attribution in summaries.

## Can a student be trained to emit an evidence plan first, and what does it cost at decode?

### Takeaway
It is feasible at 7-9B, where interleaved reference generation and citation training work. No paper reports it helping a model around 1-2B on summarization, so this is an experiment rather than an established result. Token cost is mostly unreported; I estimate +45% to +150% for a plan on a 500-token summary.

### Cited Findings
- [fetch] RECLAIM generates a reference before each claim, and accuracy holds at Llama2-7B (86-89.5) while fluency and correctness fall, so the smaller model keeps citation skill better than answer quality. Citations ran about 22% of ALCE's length (about 83-158 vs 536-660, units unspecified). — [RECLAIM](https://arxiv.org/html/2407.01796)
- [read] LongCite emits sentence-number citations in one pass at a 128k context, but its context-parallel training used 4 nodes of 8 H800s and 45k rows. — [LongCite](https://arxiv.org/pdf/2409.02897v2)
- [fetch] E2A and Plan-then-Write on GPT-4.1 did not uniformly help. The paper reports a quality-faithfulness trade-off (BERTScore vs AlignScore r = -0.685, p = 0.014), and higher GPT-5 reasoning effort lowered faithfulness. It gives no token costs. — [Understanding LLM Reasoning](https://arxiv.org/html/2512.03503v1)
- [local] One-pass prose uses about 500 tokens with one [m:ss] anchor per sentence; output must stay one summary per meeting; ASR must not be corrected.

### Inferences
- Cost estimate, assuming 14-25 sentences (20-35 tokens each) and 15-30 tokens per verbatim anchor: 210-750 extra tokens, or about +45% to +150% decode time. Pointer-only anchors (timestamp plus speaker label, about 8-12 tokens) would cost roughly +20% to +60%.
- Cheapest test: move the existing [m:ss] before the sentence and add the speaker label, so that the model commits to a location before writing the claim. This is the RECLAIM ordering at almost no token cost. Whether it helps is unknown.
- Teacher rows can be built by adding anchors to existing teacher prose, following LongCite's answer-first order, without regenerating text. Quoted anchors must stay verbatim ASR, misrecognitions included.
- A hidden plan would be stripped before display, so the one-summary constraint holds. The plan's own errors become invisible to a user, so evaluate anchor-to-sentence support as well as the prose.
- Data is the main risk: 154 rows is far below 45k, though FactTune worked with 296-900 prompts for a different training method.

### Gaps
- No paper found on a hidden evidence plan for a sub-3B student, or reporting decode-token overhead as a measured result.
- E2A's collapse on long-form ArXiv is unexplained in what I read, and I do not know if it applies to meeting transcripts.

## Attribution errors: methods and benchmark evidence for meeting and dialogue summarization

### Takeaway
Speaker and reference errors are documented as a major class, and contrastive training with hard negatives has measured reductions, but only on BART-class models and short dialogues. I found no benchmark reporting a speaker-hallucination rate on MeetingBank or QMSum.

### Cited Findings
- [read] Geng et al.: for BART on multi-speaker SAMSum dialogues, 55% of summaries contain factual errors, of which up to 56.4% stem from speaker confusion or speaker missing. Speaker-aware contrastive tasks cut speaker-related errors by 36.4% in a human evaluation by two annotators. — [Geng et al. COLING 2022](https://aclanthology.org/2022.coling-1.569.pdf)
- [fetch] ConFiT, Wrong Reference on SAMSum (100 dialogues): BART 37%→17%, Pegasus 25%→18%, T5 46%→13%. Negatives come from mask-and-filling coreferent entities and from swapping nouns in reference summaries. Object and modality errors rose on some models (T5 object 2%→7%, modality 5%→8%). On AMI, human faithfulness (1-10) rose 4.85→5.60, 5.25→5.90 and 4.15→4.95, but error labels were mixed at n=20 and BARTScore worsened. — [ConFiT](https://ar5iv.labs.arxiv.org/html/2112.08713)
- [read] TofuEval on MeetingBank, sentence-level error for main and marginal topics: Vicuna-7B 17.6/36.8, WizardLM-7B 21.3/42.4, 13B 15.8/25.4, 30B 13.7/26.2, GPT-3.5-Turbo 4.4/9.4. It defines Mis-Referencing as a property or event found in the source but tied to the wrong entity. — [TofuEval](https://arxiv.org/pdf/2402.13249)
- [read] QMSum Mistake: 200 summaries annotated for nine error types, with Coreference defined to include misattributed statements. GPT-family detection averaged about 86%, with hallucination hardest (72.3%) and coreference in the reliable group (at least 90%). — [Kirstein et al. COLING 2025](https://aclanthology.org/2025.coling-main.143.pdf)
- [snippet] Coreference-aware dialogue summarization helps trace information flow among speakers, and notes that speakers can be wrongly clustered or dropped from clusters. — [Liu et al.](https://ar5iv.labs.arxiv.org/html/2106.08556)
- [read] In-meeting speaker correction concerns human-in-the-loop transcript correction (speaker substitution error -52.68% on AMI). It is not summarizer training and is out of scope under the no-correction rule. — [He et al.](https://arxiv.org/pdf/2509.18377)

### Inferences
- The literature agrees with the local finding that binding dominates. TofuEval's sizes (WizardLM 21.3→15.8→13.7 from 7B to 30B) fit a trend of errors rising as models shrink, though with few points.
- Practical negative recipe for DPO, adapted from ConFiT and TrueBrief: take a judge-clean sentence and swap its speaker for another speaker active within the same window, change one number, or flip a decision's status. Same-window swaps are hardest and closest to real errors. This is my design; nobody has tested it on a small LLM.
- Watch for side effects, since ConFiT increased other error types on some models. Track contradiction by type, not only in total.
- Diarization failures must be accounted for in evaluation so the student is not penalized for labels the transcript got wrong, consistent with the no-ASR-correction rule.

### Gaps
- No published speaker-confusion rate on MeetingBank or QMSum. No share of Mis-Referencing per model was extracted from TofuEval's figure.
- QMSum Mistake's per-type counts (for example COR 153, HAL 143) are not used here because the dataset includes added errors, so they may not reflect natural prevalence.
- No speaker-binding method found on an LLM under 3B beyond the unverified FLAN-T5 preprint.

## How reliable are LLM judges per sentence, and how should one serve as a selection metric or RL reward?

### Takeaway
Good judges disagree with human annotators on roughly 10-29% of sentences, and reliability does not imply validity. A judge is usable for selection with enough sentences and calibration. As a reward it should be typed, aggregated across several runs, and used on high-margin pairs.

### Cited Findings
- [read] Averaging Bias: five judges (Qwen3-4B/8B/32B, Llama-3.1-8B, OLMo-3-7B) on four benchmarks, 492 manually annotated sentences. Error rates run from 0.100 (Qwen3-32B, HaluEval) to 0.286 (Llama-3.1-8B, AggreFact-Other), with wide CIs such as 0.11-0.45. Global human labels correlate better with the mean of sentence judgments than with the strict rule. Manual review found genuine local errors in 4/10 TofuEval and 5/10 MSumBench reviewed cases, including wrong numbers. — [2608.00205](https://arxiv.org/pdf/2608.00205)
- [read] TofuEval: open 13-33B judges have balanced accuracy about 48-62, and self-agreement mostly κ 0.2-0.6, while GPT-4 is near perfect. Asking for an explanation lowers κ. GPT-3.5-Turbo detected only 50% of Extrinsic Information errors. — [TofuEval](https://arxiv.org/pdf/2402.13249)
- [read] QMSum Mistake: multiple model instances with CoT cut the false negative rate from 30.0% to 3.4% while the false positive rate stayed 12.4-15.4%. — [Kirstein et al.](https://aclanthology.org/2025.coling-main.143.pdf)
- [fetch] GEval scored faithfulness 4.96-4.99 where humans gave 3.98-4.42, so a judge can saturate and overestimate. — [Understanding LLM Reasoning](https://arxiv.org/html/2512.03503v1)
- [snippet] Test-retest reliability above α 0.95 can coexist with severe position bias. — [2606.19544](https://arxiv.org/pdf/2606.19544)
- [snippet] A preprint of unconfirmed review status reports Fleiss κ near zero for Likert-5 faithfulness ratings. — [2605.01704](https://arxiv.org/pdf/2605.01704)
- [snippet] VeriScore: human annotators preferred its extracted claims over SAFE's 93% of the time, and verification had Fleiss κ 0.7316. Both figures are from secondary summaries. — [Moonlight review](https://www.themoonlight.io/en/review/veriscore-evaluating-the-factuality-of-verifiable-claims-in-long-form-text-generation); [VeriScore](https://arxiv.org/pdf/2406.19276)
- [snippet] FActScore human agreement 96/90/88% on biographies per a secondary summary. — [Emergent Mind](https://api.emergentmind.com/topics/factscore)
- [fetch] FactScore and human scores can diverge: Llama-1 SFT on medical QA is 0.534 FactScore vs 0.662 human, though FactTune's gains otherwise held with human labelers. — [FactTune](https://arxiv.org/html/2311.08401)
- [local] String verifier AUC 0.62 relative to the judge; Haiku judge calibration 0.69 with symmetric errors; eval noise about ±8 points on Ali-20 and ±2 on IVOD-38.

### Inferences
- Sample-size arithmetic (independent sentences, α=.05, power .8): detecting a drop from 20% to 16% contradicted needs about 1,450 sentences per arm. A symmetric judge error of 15% attenuates the observed difference to about 0.7×, raising that to about 2,900. Clustering within meetings pushes it higher, so report CIs bootstrapped by meeting.
- Selection: use the mean contradicted rate per sentence, plus per-type rates, with 2-3 judge runs and a confirmation set held out from selection.
- RL or DPO: keep a pair only if the judge margin is large and repeated runs agree. Run several judge instances to raise recall, as QMSum Mistake shows, and accept that false positives persist.
- Do not ask for an explanation if only a label is needed for the reward unless tested, since TofuEval saw κ fall; this was measured on open models and may not carry over to Haiku.
- The verifier's AUC 0.62 argues against a string-only reward, in line with the local finding.

### Gaps
- FineSure (possibly FineSurE) was not found by search under that name, and AlignScore and SAFE were not read directly, so I report no noise figures for them.
- No judge reliability study on Chinese meeting transcripts or with ASR errors in the source. Haiku-specific figures exist only locally.
- No retrieved study measures how judge noise degrades an RL-trained summarizer.

## QAT vs PTQ for 4-bit: when does QAT matter?

### Takeaway
Local data shows no detectable PTQ gap to recover (86 vs 89 sentences), so QAT is low priority now. I found no paper measuring QAT's effect on faithfulness. Published QAT gains are vendor accuracy numbers on larger models. Check per-type errors before closing the question, because aggregate scores can hide quantization damage.

### Cited Findings
- [fetch] Unsloth: Gemma3-4B on GPQA recovers 66.9% of lost accuracy (+1.0%), and Gemma3-12B on BBH recovers 45.5% (+2.1%); "up to 70%", same inference cost as naive quantization. No absolute baselines are given and this is a vendor benchmark. — [Unsloth](https://unsloth.ai/docs/blog/quantization-aware-training-qat)
- [snippet] The Kaitchup finds QAT usually expensive and rarely worth it on bigger models, but says it can matter on small ones. — [Kaitchup](https://kaitchup.substack.com/p/unsloths-quantization-aware-training)
- [snippet] PyTorch documents INT4 QAT plus LoRA support via torchao, citing the same up to 66.9% figure. — [PyTorch](https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/)
- [fetch] Quantized agents (τ²-bench, 16/8/4 bit, two families, 456 episodes per cell): quantization amplifies an existing hallucination up to 2.5× in volume while creating almost nothing new (0.18% novel events, rank correlation at least 0.94). Task scores stay flat because the error budget absorbs the failures, and a tighter budget exposes a 17-point gap. — [2607.27275](https://arxiv.org/abs/2607.27275)
- [fetch] Factual recall study: quantization typically reduces recall, more so in smaller models of a family, but is modest overall and sometimes helps. No numbers on the landing page. — [TrustNLP 2026](https://aclanthology.org/2026.trustnlp-main.2/)
- [snippet] A search summary attributes to "The Dawn After the Dark" that 4-bit raised hallucination while 8-bit had little effect, but the abstract page does not mention quantization. Unverified. — [2401.03205](https://arxiv.org/abs/2401.03205)
- [local] BF16 86 vs Q4_0 89 contradicted sentences; earlier checks found no need for QAT on E2B.

### Inferences
- 86 vs 89 is well inside noise: treating counts as Poisson, the SD of the difference is about 13. Even a 70% recovery of 3 sentences is about 2, which no planned evaluation could detect.
- QAT would matter if a later model, or a target such as a LiteRT int4 graph, shows a gap above noise, or if the small-model amplification reported for factual recall appears on LFM3-1.7B. LFM3's PTQ gap should be measured separately, since the local figure may come from a different model.
- Compare BF16 and Q4 by contradiction type, especially binding and numbers, on identical meetings. The τ² result shows a flat total can hide a large rise in one channel.
- Any QAT must simulate the deployment grid. Torchao's int4 scheme and llama.cpp's Q4_0 may not quantize identically, in which case training would optimize for the wrong target. Verify this first.
- Sequence: finish faithfulness training on full precision, measure the Q4 gap by type, and try QAT only if it exceeds noise.

### Gaps
- No paper found measuring QAT against PTQ on summarization faithfulness.
- No independent head-to-head at 4-bit on a model under 2B.

## Teacher knowledge transfer beyond text imitation at a capacity gap of about 16×

### Takeaway
On-policy distillation has the best evidence near this gap (30B teacher to 1.7B student: 13.5 → 23.1, math only). Logit KD helps most with little data and may fade or reverse with abundant data. No result covers summarization faithfulness on modern LLMs, and I found no evidence for attention transfer.

### Cited Findings
- [fetch] G-OPD (Qwen3-30B teacher, about 18×), math average, student SFT / OPD / ExOPD: 1.7B 13.5 / 23.1 / 25.4; 4B 35.1 / 42.6 / 45.3; teacher 59.7. Summarization is not included. — [G-OPD](https://arxiv.org/html/2602.12125)
- [read] Post-training KD study, Tulu 3 subsets: KD beats SFT under 80k samples, by up to 5% absolute at 10k, then the gap narrows and SFT sometimes wins. A stronger teacher that knows things beyond the training set restores gains even at full data. Different KD methods show no significant difference, and adding an SFT term gives no significant improvement (within 0.5%). — [2606.22942](https://arxiv.org/pdf/2606.22942)
- [read] Same paper, Qwen2.5-7B student and 72B teacher (about 10×) on full Tulu 3: SFT 51.16, GKD 49.16, SeqKD 49.72, teacher 66.96. BBH falls from 29.89 under SFT to 19.71 under GKD. — [2606.22942](https://arxiv.org/pdf/2606.22942)
- [snippet] GKD (T5 students, tasks include summarization) reports on-policy consistently beating SFT, SeqKD and supervised KD. T5 scale; effect sizes not retrieved. — [GKD](https://arxiv.org/pdf/2306.13649); [ICLR slides](https://iclr.cc/media/iclr-2024/Slides/19484.pdf)
- [local] On-policy round 1 lowered contradictions (-1.4 and -2.3 per session) and round 2 was null. Bolt-E4B SFT degraded through number and attribution imitation. LFM3 has 154 rows with Qwen3.8-27B as teacher (about 16×).

### Inferences
- The project sits firmly in the low-data regime, where KD's advantage is reported, so distillation is reasonable to test. Keep expectations modest for a single task, because the 10× full-data result was null or negative.
- A G-OPD-style comparison shows math scores, and contradiction reduction may behave differently. The local round 1 result is better evidence for this task than any paper.
- Logit KD across families is constrained: LFM3 and Qwen use different tokenizers, so token-level soft labels do not map directly. On-policy distillation with a text-level or judge-based correction, as done locally, avoids this. A teacher forward pass on long transcripts for every student sample is also costly.
- The imitation failure seen in Bolt-E4B (a student copying number and attribution forms it cannot bind) fits the capacity-gap concern. Combining attributed targets with on-policy correction targets that failure more directly than extra soft labels would. This is a hypothesis.

### Gaps
- No controlled LLM study comparing logit KD with target-text SFT on summarization faithfulness at about 16×.
- No attention-transfer result for LLM summarization was found; I did not run a dedicated search, so this is weak evidence of absence.
- Whether ExOPD's reward extrapolation needs a pre-RL reference model not available for the local teacher was not fully established from what I read.
