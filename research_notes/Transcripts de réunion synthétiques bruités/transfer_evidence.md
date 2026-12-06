# Does training on simulated ASR or diarization noise transfer to real ASR transcripts?

Verification note: "read in full text" means the numbers were checked in text extracted from the paper's PDF or HTML. "Search snippet only" means the claim was not verified against the paper. Percentages labelled "relative" are the source's own relative changes.

## How much do ASR and diarization errors degrade summarization and faithfulness? Sensitivity by WER/DER?

### Takeaway
Measured sensitivity is real but depends strongly on the metric and is weak for a large LLM on short meetings: the best meeting evidence gives r about -0.5 between tcpWER and G-Eval, and no appreciable degradation is claimed until errors are extreme. I found no study that sweeps DER against summary speaker-attribution accuracy, and no sensitivity data for small models on real meetings.

### Cited Findings

**Real meetings (closest evidence): CHiME-7/8 review, NOTSOFAR-1; read in full text**
- Setup: Gemini 2.0 Flash, about 200-word summaries, 6-minute average meetings, about 1600 words of ground truth; correlations cover 1760 system-session samples and exclude the artificial "dummy" systems — [Cornell et al., CHiME review](https://arxiv.org/pdf/2507.18161)
- Correlation of tcpWER (which combines word and speaker errors) with summary metrics, PCC/SRC: G-Eval Overall -0.51/-0.5; G-Eval Consistency -0.54/-0.55; G-Eval Relevance -0.46/-0.45; G-Eval Coherence -0.27/-0.28; G-Eval Fluency -0.22/-0.13; ROUGE-1 -0.34/-0.36; ROUGE-L -0.33/-0.35; UniEval Overall -0.15/-0.18; UniEval Consistency -0.07/-0.10 — [same, Table 7](https://arxiv.org/pdf/2507.18161)
- Systems ranged from tcpWER about 11% to about 70%, with reduced G-Eval variation. Systems with roughly one word in two correct and attributed were "roughly on-par" with about 80% correct systems. Most differences fell within one standard error; appreciable degradation appeared only for the extreme dummy systems Random Del (tcpWER 49.83%) and Random Del+Speaker (101%) — [same, §5.3.1](https://arxiv.org/pdf/2507.18161)
- Null result on prompting: without explicit speaker-attribution instructions in the prompt, summaries were "too generic" and no appreciable correlation was seen on any metric — [same](https://arxiv.org/pdf/2507.18161)
- Null result on label format: letters or pseudonyms instead of [speaker N] made no appreciable difference — [same](https://arxiv.org/pdf/2507.18161)
- Caveat stated by the authors: the evaluation is "noisy" and summarization is subjective, and they conclude summarization is a poor proxy for transcription quality because of its robustness — [same](https://arxiv.org/pdf/2507.18161)

**Conversational telephone speech with ASR and MT: SAUCE (GEM 2026); read in full text**
- GPT-4o summaries, English translations of foreign-language conversation. Mean ASR WER: Arabic 0.497, Mandarin 0.341, Russian 0.343, Spanish 0.229 — [Sung et al., Table 8](https://aclanthology.org/2026.gem-main.34.pdf)
- SAUCE Faithful for GT → MT → ASR+MT: Arabic 0.982/0.969/0.949; Mandarin 0.969/0.953/0.933; Russian 0.938/0.916/0.915; Spanish 0.944/0.921/0.917 — [same, Table 7](https://aclanthology.org/2026.gem-main.34.pdf)
- SAUCE Coverage for the same conditions: Arabic 0.284/0.221/0.169; Mandarin 0.402/0.364/0.350; Russian 0.504/0.427/0.368; Spanish 0.403/0.337/0.284 — [same, Table 7](https://aclanthology.org/2026.gem-main.34.pdf)
- The authors report GPT-4o becomes more generic under errors: information loss rather than invented content. Their prose says coverage is "nearly cut in half" under ASR+MT, which Table 7 supports only partly (Arabic is about 40% lower; Mandarin about 13% lower) — [same](https://aclanthology.org/2026.gem-main.34.pdf)
- Null results by metric: no significant impact on SummaC Conv/ZS and very limited degradation in FENICE, so the detected effect depends on the metric. G-Eval consistency (Mandarin) fell 0.907/0.747/0.660 — [same](https://aclanthology.org/2026.gem-main.34.pdf)
- Limit: ASR and MT effects are confounded, because no clean-transcript ASR-only arm is reported — [same](https://aclanthology.org/2026.gem-main.34.pdf)

**Clinical dialogue: MEDSAGE (AAAI 2025); read in full text**
- Primock57 mock consultations; WER Whisper-large 25%, Whisper-tiny 44%, Wav2vec2-base 45% — [Binici et al.](https://arxiv.org/pdf/2408.14418)
- Llama-3-8B domain-entity F1: ground truth 22.11; Whisper-large 21.42; Whisper-tiny 19.86; Wav2vec2 16.99 (23% relative loss). Mistral-7B: 24.53/24.06/21.85/17.06. ROUGE-L for Llama: 14.07/13.67/11.65/11.52 — [same, Table 1](https://arxiv.org/pdf/2408.14418)
- Similar WER, different harm: Whisper-tiny (44%) and Wav2vec2 (45%) differ by about 3-5 entity-F1 points and have different insertion/deletion/substitution profiles — [same](https://arxiv.org/pdf/2408.14418)

**Extraction tasks (steep sensitivity): speech slot filling; read in full text**
- SLURP SLU-F1 at WER 33.4/26.4/19.8/14.6/0%: GPT-4 41.3/42.3/45.2/47.0/53.6; GPT-3.5 34.7/36.7/38.6/40.8/46.5; Flan-T5-base (fine-tuned) 56.4/59.1/64.6/66.5/86.3 — [Sun et al., Table 2](https://arxiv.org/pdf/2311.07418)
- Biomedical NER on noisy-audio ASR: average micro-F1 drop of 62% on CADEC — [BioASR-NER paper](https://arxiv.org/pdf/2403.17363)

**Robustness to simulated perturbation on summaries: read in full text**
- Simulated "speech recognition" word-level perturbation produced summary-consistency change Δzc of 16.81±0.71% (TweetSum), 4.73±0.28% (TODSum), 10.88±0.52% (SAMSum). This was the smallest of the utterance-level perturbations in that table, below typographical at 24.65±0.54% on TweetSum — [Gupta et al.](https://arxiv.org/pdf/2311.08705)
- Faithfulness change Δzf for the same perturbation: 20.27±8.73%, 18.59±9.61%, 6.89±1.89% — [same](https://arxiv.org/pdf/2311.08705)
- Models of different sizes were "almost equally affected", so the authors say scaling alone does not mitigate the issue. These models predate current LLMs (BART, Pegasus and similar; FLAN-T5 and DIAL-BART0 are also reported) — [same](https://arxiv.org/pdf/2311.08705)

**Diarization: indirect evidence only**
- Random Speaker dummy has tcpWER 114%; the review's text names Random Del and Random Del+Speaker as showing appreciable degradation and does not name Random Speaker. I did not extract the figure's values for it — [CHiME review](https://arxiv.org/pdf/2507.18161)
- On AMI (16 test meetings), baseline transcript DER 36.32% and speaker error 22.05% improved to 24.70% and 10.43% with interactive correction. The paper reports no test-set error rate for attribution in summaries, and it is an LLM-simulated feedback study — [Interactive correction paper](https://arxiv.org/html/2509.18377v2)
- A vendor blog states that, to its knowledge, no published research quantifies how upstream errors compound through summarization. This is weak evidence and not primary, but agrees with what I found — [Circleback](https://circleback.ai/blog/how-ai-meeting-notes-work) (search snippet only)

**Metric warning**
- ASR hallucination and WER can diverge: high WER can mask low hallucination rates and vice versa (search snippet only) — [ACL Findings 2025](https://aclanthology.org/2025.findings-acl.1190.pdf)

**Older baseline**
- ICSI meetings, extractive summarization at about 29.5% WER: ROUGE losses from ASR were reported as small (search snippet only; exact values not verified) — [Murray et al. 2005](https://www.isca-archive.org/interspeech_2005/murray05_interspeech.pdf)

### Inferences
- The pattern across sources is that ASR noise lowers coverage and specificity more than it raises unsupported claims. SAUCE shows this directly; MEDSAGE's entity loss is consistent with it. This rests on few studies and on entailment metrics that have known blind spots.
- CHiME's "summaries are robust" finding should not be read as "faithful". It comes from a large LLM, 6-minute meetings, 200-word targets, LLM-judge metrics and ground-truth references. Its strongest correlation is on Consistency, the closest metric to faithfulness. It does not measure a claim-level contradiction rate.
- Transfer to a small model on 2-hour meetings is untested. The Korean QA result below supports an information-loss account, which would predict the loss applies to any model, but the magnitude is unknown.

### Gaps
- No controlled DER sweep with summary speaker-attribution error as the outcome was found.
- No published WER-to-contradiction curve on real meetings was found.
- tcpWER mixes word and speaker errors, so CHiME cannot separate them.

## Does noise augmentation at training time help on real ASR text? Versus real-ASR training and clean-only?

### Takeaway
Simulated noise usually gives a positive but variable gain, largest for small models and limited data, and sometimes near zero. One study shows synthetic noise generalizing poorly to natural noise, and in the one study with a direct head-to-head (dialog acts), training on real ASR beat simulation. I found no summarization study comparing simulated-noise training against real-ASR training on the same real test set.

### Cited Findings

**Summarization, tested on real ASR: MEDSAGE; read in full text**
- Trained with LLM-generated noise on clean note-chat-1000 dialogues, tested on ASR transcripts of Primock57 (57 mock consultations) — [Binici et al.](https://arxiv.org/pdf/2408.14418)
- Entity F1, zero-shot → clean FT → best augmented. Llama-3-8B 19.90 → 20.42 (+2.6%) → 22.84 (+14.8%). Mistral-7B 20.77 → 16.76 (-19.3%) → 24.17 (+16.4%). Gemma-7B 21.30 → 21.21 (-0.4%) → 22.84 (+7.2%) — [same, Table 2](https://arxiv.org/pdf/2408.14418)
- Non-monotonic in dose: Gemma 1x +7.2%, 2x +5.5%, 3x -1.6%; Mistral 2x +16.4%, 3x +6.5% — [same](https://arxiv.org/pdf/2408.14418)
- Near-null metric: BERTScore changes for "best" arms are -1.6% to +1.4% — [same](https://arxiv.org/pdf/2408.14418)
- "Best" is the maximum over 1x/2x/3x per metric, and the table does not show a separate validation-selected arm in what I read, so the headline 16.4% may be optimistic. No real-ASR training arm exists. Entity F1 is an overlap metric rather than a faithfulness metric. Mock consultations are not meetings — [same](https://arxiv.org/pdf/2408.14418)
- Negative result, denoising: LLM cleanup before summarization "consistently harmed" performance: zero-shot deltas -23.0%, -14.0%, -10.9% F1 — [same](https://arxiv.org/pdf/2408.14418)

**Retrieval for spoken QA, tested on natural ASR: read in full text**
- Dense retriever on Natural Questions with synthetic ASR test: AR@5 41.91 unaugmented → 54.84 with ASR augmentation; typos reach 46.75. Dose response: 0/400/4K/40K extra questions → 41.91/44.29/48.69/54.84 — [Sidiropoulos et al.](https://arxiv.org/pdf/2209.12944)
- 700-question test with same questions: synthetic-noise test AR@5 38.88 → 55.38; natural-noise test 16.64 → 29.98 (AR@100 42.46 → 55.66) — [same, Table 5](https://arxiv.org/pdf/2209.12944)
- Natural noise leaves a much lower ceiling: augmented models score 25.4 AR@5 points lower on natural than on synthetic. The authors conclude synthetic augmentation "does not generalize well to the natural ASR scenario", though absolute results still improve — [same](https://arxiv.org/pdf/2209.12944)
- Natural test speakers were non-native accents (French, Greek, Indian, Russian), so accent shift and sim-to-real shift are confounded. With synthetic accents only, en-US training tested on en-IN gave AR@5 46.37 versus 54.84 on en-US — [same](https://arxiv.org/pdf/2209.12944)

**Dialog act classification with simulated, real and combined training; read in full text**
- DSTC2, real ASR test hypotheses, WER 27.89%. With BERT: reference-only 80.76; plus simulated mixed-WER 81.05 (+0.29 points, "very marginal"); reference + real ASR 83.03; plus simulated too 83.19 (+0.16) — [Wang et al., Table 1](https://arxiv.org/pdf/2006.05635)
- Oracle: confusion matrix built from the in-domain ASR corpus gave 82.90 — [same](https://arxiv.org/pdf/2006.05635)
- Small-model effect: Simple NN (GloVe + small LSTM) 76.92 → 80.81 (+3.89); with real ASR 79.35 → 81.69 (+2.34). GloVe BiLSTM S1 80.34 → 81.19 — [same, Table 2](https://arxiv.org/pdf/2006.05635)
- More than 90% of errors were common across settings; in about 54% of those no words overlapped with the reference, and in another 32% semantics changed. The authors judge these close to unrecoverable — [same](https://arxiv.org/pdf/2006.05635)
- Augmented models also improved on clean test text in the small-model settings: Simple NN reference accuracy 87.74 → 94.28 — [same](https://arxiv.org/pdf/2006.05635)

**Slot filling with real ASR N-best fine-tuning; read in full text**
- Test at Whisper-medium (WER 14.6%), 2000-sample training subset. LLaMA-13B ref 56.7; 1-best 54.5 (training on real 1-best ASR was worse than clean); 10-best 60.6; 20-best 60.0; 10-best + knowledge injection 63.5 — [Sun et al., Table 6](https://arxiv.org/pdf/2311.07418)
- Negative result: 10-best training hurt smaller models: GPT-2 52.2 → 39.0; Flan-T5-base 55.2 → 35.2 — [same, Table 6](https://arxiv.org/pdf/2311.07418)
- Mixing the reference into the list was worse: 9-best + ref 59.0 versus 10-best 60.6 — [same](https://arxiv.org/pdf/2311.07418)
- Note this feeds N-best hypotheses in the prompt, not simply noisy 1-best text, and SLURP audio is single-utterance — [same](https://arxiv.org/pdf/2311.07418)

**Biomedical NER: read in part (extracted passages)**
- A transcript-cleaning and few-shot approach recovered only part of the drop: on CADEC micro-F1 improved by an average 0.14, reducing the drop from 62% to 40%. This is post-processing, not augmentation. Search snippet reports best noisy F1 about 0.38 versus 0.63 clean (not verified) — [BioASR-NER paper](https://arxiv.org/pdf/2403.17363)

**Summarization with simulated perturbations tested on simulated perturbations**
- BART on TweetSum: consistency change improved with perturbed training data up to thresholds of about 40-45% perturbed dialogues for typographical and language-use, and about 30%/15%/5% for split utterances/greetings/repetitions; the authors expected decline beyond thresholds. Sim-to-sim only, and values are figure-based, so not reported here — [Gupta et al.](https://arxiv.org/pdf/2311.08705)

### Inferences
- Across task types, ordering where measured is approximately real ASR ≥ in-domain confusion-matrix simulation > generic simulation > clean-only. Only Wang et al. has all arms and only for a short-utterance classifier.
- The DSTC2 oracle (82.90 versus 83.03 with real ASR) suggests most of the sim-to-real gap there was the mismatch in error distribution rather than simulation in principle. This is one dataset, limited-domain.
- Noise in the training prompt can harm: 1-best and 10-best on smaller models, and MEDSAGE 3x. Dose and format need validation on real ASR.
- Published gains are mostly small-denominator scores (entity F1 about 20), so relative figures overstate absolute change: MEDSAGE's +16.4% is +3.4 points.
- None of these sources measures whether noise training reduces contradictions or attribution errors, and an F1 gain cannot substitute for that.

### Gaps
- No same-test-set comparison of simulated vs real-ASR vs clean training for summarization was found.
- No study with simulated diarization noise used as training augmentation for summarization was found.
- No preregistered or standalone negative-result paper on this topic was found; nulls are embedded in the papers above, and publication bias is likely.

## Relative contribution of ASR noise, diarization noise, and conversational structure on real meetings

### Takeaway
I found no decomposition study that assigns error shares to these three sources on real meetings. Indirect evidence suggests that conversational or context inference errors are a large part of LLM dialogue errors even without ASR noise, but this comes from clean transcripts.

### Cited Findings
- CHiME's dummy design is the closest thing to a factorial: deletion, speaker shuffling and both. However, it is artificial, on 6-minute meetings, and the correlation analysis excludes it — [CHiME review](https://arxiv.org/pdf/2507.18161)
- On clean or written dialogue (SAMSum, DialogSum, no ASR mentioned): about 23% of GPT-4 summaries had inconsistencies by one statement while the introduction states over 30% for LLMs. Circumstantial Inference was about 38% of LLM errors versus about 1% for BART. Among referential errors, LLMs had 58% misattribution and 42% coreference, versus 5%/95% for BART — [Ramprasad et al.](https://arxiv.org/html/2406.03487)
- TofuEval: when a topic is barely mentioned in the document, models bring in unsupported information by inference. Search snippet only — [Tang et al.](https://arxiv.org/pdf/2402.13249)
- QMSum Mistake: 200 LLM meeting summaries annotated with nine error types, and LLM detectors reach about 76% on partial omission and about 72% on hallucination. It addresses summary errors and not their causes; I did not verify the numbers in full text — [Kirstein et al.](https://aclanthology.org/2025.coling-main.143.pdf)
- Merged ASR segments from different speakers cause wrong attribution in summaries, per one paper's qualitative account. Search-level summary, not quantified — [Interactive correction paper](https://arxiv.org/pdf/2509.18377)
- SAUCE lists disfluencies, overlaps and topic shifts as complicating factors, compounded by ASR/MT, and does not measure them separately — [Sung et al.](https://aclanthology.org/2026.gem-main.34.pdf)
- Dialogue-level perturbations were evaluated in Gupta et al.: on TODSum Δzc 2.02 to 6.61% across categories; this is simulated and does not isolate meetings. Column mapping for these values was not verified, so treat as range only — [Gupta et al.](https://arxiv.org/pdf/2311.08705)

### Inferences
- Clean-transcript error rates of about 23-30% on short dialogues imply that a nontrivial share of errors would persist with perfect ASR, but they come from different data, models and definitions, so no share can be derived for real meetings.
- The missing experiment is straightforward: the same real meetings under gold transcript, gold words with system speakers, system words with gold speakers, and system both, scored at claim level. Neither speaker nor structure effects could be separated without this design.

### Gaps
- No evidence was found quantifying fragmentation or implicit reference as causes of summary errors in real meetings.
- No decomposition of ASR versus diarization contributions to summary error was found.

## Evidence specific to small models, faithfulness metrics, or Chinese

### Takeaway
Small-model evidence is mixed and non-summarization: augmentation helped small classifiers more, yet N-best hurt small fine-tuned models. Faithfulness evidence is limited to a few metrics. For Chinese, I found degradation data for Mandarin in one study, plus a real-ASR corpus, and no augmentation study.

### Cited Findings

**Small models**
- Larger augmentation benefit for smaller classifiers: +0.29 with BERT versus +3.89 with Simple NN — [Wang et al.](https://arxiv.org/pdf/2006.05635)
- Opposite direction in fine-tuned LMs: 10-best noisy training lowered GPT-2 and Flan-T5-base by 13.2 and 20.0 F1 points, while LLaMA-13B gained 3.9 — [Sun et al.](https://arxiv.org/pdf/2311.07418)
- Similar sensitivity across size: perturbations affect different-size summarizers "almost equally" — [Gupta et al.](https://arxiv.org/pdf/2311.08705)
- Denoising with Llama-3-8B harmed summaries; the authors partly attribute this to models below a certain size being ineffective at cleaning noise. Smallest LLM tested was 7B — [Binici et al.](https://arxiv.org/pdf/2408.14418)
- I found no summarization results for models under 7B on real ASR.

**Faithfulness metrics**
- Faithfulness dropped little under SAUCE (Mandarin 0.969 → 0.933) while dropping much more under LLM-judge FineSurE (Mandarin 0.918 → 0.744) — [Sung et al.](https://aclanthology.org/2026.gem-main.34.pdf)
- SAUCE authors report that DeepSeek gave lower faithfulness while GPT-4o gave lower coverage from over-compression — [same](https://aclanthology.org/2026.gem-main.34.pdf)
- G-Eval Consistency had the strongest correlation with tcpWER (-0.54); UniEval Consistency had nearly none (-0.07) — [CHiME review](https://arxiv.org/pdf/2507.18161)
- MEDSAGE, the main positive augmentation study, does not report a faithfulness or contradiction metric — [Binici et al.](https://arxiv.org/pdf/2408.14418)

**Chinese and neighbours**
- Mandarin HUB5 conversations at WER 0.341: FineSurE completeness 1.000/0.498/0.410 and SAUCE coverage 0.402/0.364/0.350 across GT/MT/ASR+MT. Output evaluated is English, so this is cross-lingual — [Sung et al.](https://aclanthology.org/2026.gem-main.34.pdf)
- VCSum: 239 Chinese meetings, over 230 hours, with machine transcripts from iFLYTEK and summaries. It offers a real-ASR Chinese resource, but no noise augmentation experiment was seen in the search results — [Wu et al.](https://aclanthology.org/2023.findings-acl.377/)
- Korean spoken QA: relative degradation was consistent across LLMs of differing strength, attributed to information loss at ASR, with single-character errors particularly damaging. Numbers were not in the abstract, and a search summary said it used synthesized speech, which I could not confirm from the abstract — [Jung and Choi](https://arxiv.org/abs/2605.17443)

### Inferences
- A character-level error-model analogy from Korean to Chinese is plausible but untested.
- The small-model conflict may reflect input format: noisy N-best concatenation increases prompt burden, whereas noisy 1-best training does not. This is a hypothesis.

### Gaps
- No Chinese or zh-TW study was found that trains on simulated ASR noise and tests on real ASR for summarization, QA or extraction. Search coverage of Chinese-language venues was limited (one targeted query).
- No evidence was found for sub-2B models on real ASR meeting summarization.
- No code-switched (Mandarin-English) evidence on summarization sensitivity was found.
- Several sources were checked only through snippets, as flagged above; figure-only values were not read.
