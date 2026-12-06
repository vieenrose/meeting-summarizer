# Simulating ASR and speaker diarization errors in text, especially for Chinese

Verification levels: "[full text]" means I read the paper's text or tables. "[fetched summary]" means the page was read through a summarizing fetch tool. "[snippet]" means search-result text only; treat as a lead and check before relying on it.

## Chinese homophone/phonetic confusion simulation: how close to real error distributions?

### Takeaway
I found no Chinese study that measures a simulator's error distribution against real ASR output. The only head-to-head number I found is English: a learned n-gram confusion matrix matched real error types far better than noisy-audio simulation. For LLM generators, the best evidence is English and medical (MEDSAGE), and Chinese pinyin methods report only downstream correction gains.

### Cited Findings
**Measured realism (English)**
- Fazel-Zarandi et al. (2019, just before the requested window; Amazon, English dialog, 64,830 user turns, 75/25 split). Error mix (substitution/insertion/deletion): real ASR 48.32/18.67/33.01 %; text-level n-gram confusion 52.86/16.29/30.86 % with WER -10.40 % relative to real; audio-level (TTS + noise) 36.51/5.00/58.49 % with WER +9.49 %. [full text] — [arXiv 1911.03378](https://arxiv.org/pdf/1911.03378)
- The same paper says the n-gram method matches error-type distributions "by design", and that a generic phoneme confusion matrix may produce errors that differ from those in a particular domain. WER can be raised or lowered by adjusting how often an n-gram maps to itself. Words outside the matrix vocabulary need separate handling. [full text] — [arXiv 1911.03378](https://arxiv.org/pdf/1911.03378)
- Error type mix depends on the recognizer: on Primock57, Whisper-large reached 25 % WER, Whisper-tiny 44 % and Wav2vec2-base 45 %, with different type breakdowns. The authors conclude that synthesis must be adjustable to the target ASR's profile. [full text] — [MEDSAGE, arXiv 2408.14418](https://arxiv.org/pdf/2408.14418)

**LLM generators**
- MEDSAGE gives an LLM paired clean/ASR in-context examples, infers the word-error distribution, and places error-type tags on chosen words in the input. Its similarity heatmap (F1, Rouge-L, WER) peaks on the diagonal, meaning each synthetic set is most similar to the ASR model it imitates. Only the heatmap supports this, and I could not read its values from the extracted text. It is a downstream-similarity measure and does not compare confusion pairs. [full text] — [arXiv 2408.14418](https://arxiv.org/pdf/2408.14418)
- MEDSAGE downstream: augmented training improved noisy-test F1 by up to 16.4 %, while denoising "consistently harmed" summarization, attributed to weak small denoisers and hallucinated medical entities. [full text] — [arXiv 2408.14418](https://arxiv.org/pdf/2408.14418)
- A small fine-tuned generator: TinyLlama was trained on clean/Whisper-Tiny pairs to learn error patterns. [snippet] — [arXiv 2404.09754](https://arxiv.org/pdf/2404.09754)
- Character-level substitution of phonetically plausible alternates also exists for English (see the diarization section): SEC predicts alternates with a dedicated spelling model instead of running ASR. [full text] — [arXiv 2409.00151](https://arxiv.org/pdf/2409.00151)

**Chinese**
- PY-GEC is text-only pseudo-data: from Aishell-1 and Common Voice transcripts, extract 80,621 words, filter out the top 5,000 most frequent, inject with 40 % probability, and replace characters from a homophone dictionary, giving 136,597 samples. No ASR or speech is used. [fetched summary] — [arXiv 2409.13262](https://arxiv.org/html/2409.13262v1)
- Its only distribution statistic comes from a pilot study: substitutions "can be 20 times more" than deletions and insertions on Aishell-1. It reports no real-versus-pseudo distribution check. [fetched summary] — [arXiv 2409.13262](https://arxiv.org/html/2409.13262v1)
- Downstream results for PY-GEC (mean of four test sets, CER / entity recall): no correction 13.43 % / 65.95; Direct 11.48 / 70.19; PY-GEC 11.10 / 70.82; Multitask + PY-GEC 10.53 / 72.93. [fetched summary] — [arXiv 2409.13262](https://arxiv.org/html/2409.13262v1)
- Comparison point: 20:1 substitution dominance on Aishell-1 contrasts with 48 % substitutions in the English dialog corpus above. These are different languages, systems and corpora, so this is not a controlled comparison. — [arXiv 2409.13262](https://arxiv.org/html/2409.13262v1); [arXiv 1911.03378](https://arxiv.org/pdf/1911.03378)
- Learned-from-real survey lead: the "EPIC" approach extracts real ASR error patterns to guide LLM generation. I did not read the primary paper. [snippet] — [survey, arXiv 2508.07285](https://arxiv.org/pdf/2508.07285)
- PERL runs Whisper over ECSpell text to obtain ASR output and trains with pinyin features. [snippet] — [arXiv 2412.03230](https://arxiv.org/pdf/2412.03230)

### Inferences
- The most defensible Chinese design is a hybrid, and it is my inference that no paper validates it: learn a character or pinyin-syllable confusion table plus S/I/D rates from aligned output of the target ASR, then back off to pinyin neighbours for characters unseen in the table.
- A homophone dictionary alone is likely to miss real deletions, insertions, near-homophones and multi-character errors, since it models only substitution.
- Matching error-type rates does not establish realism of *which* words fail. Simple held-out checks would be needed: per-type rates, confusion-pair overlap, the share of errors that are homophones, and burstiness across segments.

### Gaps
- No reported Chinese measurement of simulated vs real distributions (homophone share, confusion-pair overlap, divergence). Absence from my searches, not proof of non-existence.
- No head-to-head of pinyin vs learned matrix vs LLM vs TTS round trip in any language on the same data.
- I found no seq2seq generator evaluation with stated distribution numbers for Chinese.

## Chinese-English code-switching, Taiwanese Mandarin, named entities and numbers

### Takeaway
I found no text-level error simulator validated for Taiwanese Mandarin or for Mandarin-English transcripts. Real recognizer error rates exist for calibration, and one recent paper gives a concrete entity-confusion recipe. I found no Chinese number-error simulator.

### Cited Findings
- Breeze ASR 25 WER vs Whisper-large-v2 auto: ASCEND-OVERALL 17.74 vs 21.14; ASCEND-MIX 16.38 vs 21.01; CSZS-zh-en 13.01 vs 29.49; CommonVoice16-zh-TW 7.97 vs 9.84; Formosa-Show 27.58 vs 29.18; FormosaSpeech 22.09 vs 22.34. These are the developer's own results. [fetched summary] — [Breeze-ASR-25](https://github.com/mtkresearch/Breeze-ASR-25)
- Its training data was 10,000 h of synthetic Mandarin (FineWeb2 text, BreezyVoice TTS), 1,738 h of real English and 11 h of real code-switching, plus augmented code-switching samples whose method the page does not describe. [fetched summary] — [Breeze-ASR-25](https://github.com/mtkresearch/Breeze-ASR-25)
- Entity-confusion recipe (Mandarin): a tone-independent pinyin-to-character index over an entity lexicon, near-homophones via preset initial/final swaps (such as n/l, s/sh, in/ing), one character changed per entity, up to 10 candidates prioritizing homophones, then Qwen3.7-Max picks a plausible confusion term. Errors are also carried through dialogue history. The paper uses this to train context-aware ASR and does not validate the confusions against real errors. [full text] — [arXiv 2609.19765](https://arxiv.org/pdf/2609.19765)
- MEDSAGE reports entity damage: Wav2vec2-base transcripts lowered domain-entity F1 by 23 % (22.11 to 16.99) compared with human transcripts. Whisper-large stayed comparable to ground truth. [full text] — [arXiv 2408.14418](https://arxiv.org/pdf/2408.14418)
- Number/format risk at the TTS stage, Chinese news: masked reading errors concentrated in sports scores (20 cases), kW/kWh strings (10) and military model names (9) among 46 MiMo masked cases. This was a targeted, non-random audit. [fetched summary] — [arXiv 2608.10606](https://arxiv.org/html/2608.10606v1)
- ASRU 2019 challenge corpus: 500 h Mandarin and 240 h Mandarin-English intra-sentential code-switching data. [snippet] — [arXiv 2007.05916](https://arxiv.org/pdf/2007.05916)
- Speech-editing augmentation for code-switching and named entities exists at audio level. [snippet, title only] — [arXiv 2306.08588](https://arxiv.org/pdf/2306.08588)
- A Japanese text-simulated dataset has a "number-unit" error category. It is the only number-error category I saw. [snippet] — [mondegreen-asr-errors](https://huggingface.co/datasets/NagaYu/mondegreen-asr-errors)

### Inferences
- Pinyin methods have no native mapping for embedded English. Code-switched spans would need their own model, such as a confusion table learned from real zh/en ASR output, covering English rendered as Chinese characters, misspelled English and dropped words.
- The n/l, s/sh, in/ing swaps coincide with mergers commonly described for Taiwanese Mandarin, but the cited paper does not make that link, and I found no measured weights for zh-TW. Learn the weights from the target ASR.
- For number and entity errors, explicit targeted injection seems necessary because overall WER-matched sampling would rarely hit them; this is reasoning, not a tested result.

### Gaps
- No evidence on Taiwanese Mandarin-specific error distributions, Taiwanese Hokkien mixing, or simulated-vs-real checks for code-switching.
- No Chinese number error rates (digit vs character form, magnitude errors) in any source I read.
- Simplified/Traditional conversion artifacts: nothing found.

## TTS followed by real ASR round trip vs text-level simulation

### Takeaway
Evidence is mixed. Round trips can train correctors nearly as well as real audio, but one direct measure shows they can distort the error mix, and clean TTS underproduces errors. Code-switching results favor synthetic as a complement to real data. I found no study of BreezyVoice round trips or their gap to real meeting errors.

### Cited Findings
**For**
- Apple-affiliated English study: correctors trained on TTS hypotheses vs about 60k h of real speech hypotheses scored 1.7 vs 1.5 % on LibriSpeech dev-clean, and 3.7 vs 4.1 % on dev-other (correction-first decoding). The authors take the small gap as validation. [full text] — [arXiv 2405.15216](https://arxiv.org/pdf/2405.15216)
- Noisier TTS helped: ASR WER on synthesized speech was 6 % for Tacotron, 10 % for YourTTS and 12 % for RichTTS, and the cleanest system gave the worst corrector. They conclude that error diversity matters more than perceptual quality, and that their ingredients are multi-speaker TTS, noise augmentation, 10 % real hypotheses and 10 % random character substitution. [full text] — [arXiv 2405.15216](https://arxiv.org/pdf/2405.15216)
- DARAG: LLM transcripts + voice-cloned TTS + the target ASR gave 8-30 % relative WER improvement in-domain and 10-33 % out-of-domain. Removing voice cloning reduces gains. [fetched summary] — [arXiv 2410.13198](https://huggingface.co/papers/2410.13198)
- Code-switching (CosyVoice2 fine-tuned on SEAME, Whisper-Large-v3, MER DevMan/DevSGE): 100 h real 12.1/17.8; real + 100 h TTS with random speakers 10.1/16.0; real + TTS with original speakers 11.1/17.0; 200 h TTS only 12.2/18.5. The authors say synthetic "works best as a complement rather than a substitute". [fetched summary] — [arXiv 2601.00935](https://arxiv.org/html/2601.00935v1)

**Against**
- Audio-level simulation produced 58.49 % deletions vs 33.01 % in real ASR, partly because reaching a target WER with noise alone leads to too much noise and empty output. The authors also state ASR WER on synthesized speech is typically lower than on real speech. Note this is older TTS and a dialog domain. [full text] — [arXiv 1911.03378](https://arxiv.org/pdf/1911.03378)
- The 2405.15216 authors concede the TTS error distribution "may not perfectly match" real speech and mix in real hypotheses. [full text] — [arXiv 2405.15216](https://arxiv.org/pdf/2405.15216)
- DARAG: synthetic data alone is not effective out-of-domain, and real target-domain hypotheses outperform synthetic ones. [fetched summary] — [arXiv 2410.13198](https://huggingface.co/papers/2410.13198)
- Cross-domain test on ASCEND: zero-shot TTS 25.2 MER, SEAME-tuned TTS 19.1, real 17.8. [fetched summary] — [arXiv 2601.00935](https://arxiv.org/html/2601.00935v1)
- Chinese ASR hides TTS reading errors in context: of 110 high-risk MiMo cases, 46 were masked. Paraformer retained the wrong or noncanonical form in 88/97 masked files and Qwen3-ASR in 56/97, with surface recovery 2/97 and 40/97. The authors call round trip "useful for screening but insufficient as standalone ground truth". This paper evaluates TTS, not error simulation. [fetched summary] — [arXiv 2608.10606](https://arxiv.org/html/2608.10606v1)
- BreezyVoice's abstract claims better performance in general and code-switching contexts and targets polyphone disambiguation, but gives no numbers in the abstract and says nothing on round trips. I did not read the full paper. [fetched summary] — [arXiv 2501.17790](https://arxiv.org/abs/2501.17790)

### Inferences
- The English corrector results may not transfer: LibriSpeech is clean read speech, and meeting noise sources (far-field audio, overlap, disfluency) are absent from single-speaker TTS.
- 2608.10606 implies a concrete hazard for this use. A round trip may label a mispronounced number as correct, or the pair may carry TTS-caused errors that a real speaker would not produce. Comparing clean text with final ASR output does not separate these causes.
- A round trip captures the recognizer's real confusions, which a pinyin table cannot; a text simulator can match error rates cheaply. Calibrating or filtering round-trip output against error statistics from real meeting ASR is a plausible combination, not a tested one.

### Gaps
- No published study measures the TTS-to-real meeting error gap on the same recognizer in Chinese.
- No BreezyVoice + recognizer round trip evidence found. X-ASR or Nemotron-3 round-trip results: none found.
- No cost comparison of round trip vs text-level simulation for long meetings.

## Diarization error simulation: text level and audio simulators

### Takeaway
Text-level speaker-label simulation exists, mainly to train label correctors. The most concrete published recipe (SEC) injects errors at speaker change points; DiarizationLM's deg2ref transfers real system errors onto reference words. Audio simulators are better measured: FastMSS reports synthetic-only performance approaching real on some tests, with mixtures beating real-only. I found no controlled benchmark of speaker-label noise on meeting summaries, and no Chinese text-level speaker-error simulation.

### Cited Findings
**Text level**
- SEC (Speaker Error Corrector): errors simulated at speaker change points (or only at the start/end of single-speaker input). Up to two errors per input: 40 % none, 48 % one, 12 % two. Word errors use alternate-spelling replacement with probability 0.1. WDER: Fisher 2.8 to 2.42 %, TAL 4.25 to 4.11 %. The authors say applying it beyond change points degrades performance. The paper trains on text plus real data; the simulated distribution is not compared with real errors. [full text] — [arXiv 2409.00151](https://arxiv.org/pdf/2409.00151)
- DiarizationLM: deg2ref uses TPST to transfer real hypothesis speaker labels onto reference words, so it needs no hand-set error parameters; hyp2ora keeps ASR words and corrects labels. WDER/cpWER: baseline 5.32/21.19 (Fisher), 7.72/24.39 (Callhome); hyp2ora 2.37/16.93, 4.25/20.22; deg2ref 3.94/18.55, 5.33/21.47; mixed 2.41/16.94, 4.76/20.84. [fetched summary] — [arXiv 2401.03506](https://arxiv.org/html/2401.03506v6); [code](https://github.com/google/speaker-id/tree/master/DiarizationLM)
- Fine-tuning for correction may be limited to transcripts from the same ASR tool used in training. [snippet] — [arXiv 2406.04927](https://www.arxiv.org/pdf/2406.04927)
- Diarization-aware LLM ASR uses embedding replacement, embedding dropout and triplet shuffling to tolerate diarization errors. It names meeting summarization as future work. This augmentation acts on embeddings, not transcript labels. [snippet] — [arXiv 2506.05796](https://arxiv.org/html/2506.05796v1)

**Audio simulators**
- FastMSS (open source, Lhotse integration) models turn-taking with transition probabilities among turn hold, turn switch, interruption and backchannel types, with fitted pause and overlap parameters. It was speed-benchmarked against MMS-MSG and NeMo-MSS. [full text] — [arXiv 2605.15442](https://arxiv.org/pdf/2605.15442); [FastMSS](https://github.com/popcornell/FastMSS)
- Task-dependent recipes: doubling interruption/backchannel probabilities gave DiCoW its best synthetic-only result (22.1 % tcpWER on NSF-1, 2.7 points better than flat) but worsened Sortformer macro DER from 26.1 to 27.6 %. [full text] — [arXiv 2605.15442](https://arxiv.org/pdf/2605.15442)
- Corpus-fitted turn statistics beat a flat prior: DiCoW 24.8 to 23.6 % on NSF-1; Sortformer 24.0 to 22.1 % on NSF-1 MHM. [full text] — [arXiv 2605.15442](https://arxiv.org/pdf/2605.15442)
- Source domain: LibriSpeech-sourced training got 1.7 % on LS1Mix but 30.3 % on NSF-1 real meetings. A combined source was better than real-only on macro tcpWER (10.0 vs 10.9 %), and real + combined reached 8.8 %. [full text] — [arXiv 2605.15442](https://arxiv.org/pdf/2605.15442)
- Sortformer macro DER: best synthetic-only 22.2 %, real-only 17.4 %, real + synthetic 16.3 %, synthetic then real fine-tune 15.5 %. On AliMeeting Far, reverberation cut DER from 36.8 to 25.7 %, and the reference open model was 22.9 vs 32.7 % in a comparison the authors present as out-of-domain. [full text] — [arXiv 2605.15442](https://arxiv.org/pdf/2605.15442)
- NVIDIA's Sortformer card: 2030 h of real conversations and 5150 h of simulated mixtures from the NeMo speech data simulator. [snippet] — [diar_sortformer_4spk-v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
- LibriCSS: six 10-minute mini sessions with overlap ratios of 0-40 % and 8 speakers. One diarization paper reports its best result on artificially reverberated audio, suggesting reliance on reverb structure. [snippet] — [arXiv 2011.02900 or related hit; verify](https://arxiv.org/pdf/2011.02900)
- Metrics may overstate user-perceived errors, per a CHiME-7/8 review. [snippet] — [arXiv 2507.18161](https://arxiv.org/pdf/2507.18161)

### Inferences
- SEC's change-point model covers boundary word shifts. Real meeting output may also have wrong speaker counts, merged or split speakers and long misattributed runs. These are not represented in that recipe, and for a summarizer they are probably the more harmful kind. This is my reasoning, not a measurement.
- A text simulator should have at least two layers: boundary shifts (SEC style) and segment- or cluster-level errors (merge, split, swap). Rates should come from running real diarization on meetings, or use the deg2ref transfer directly when reference and hypothesis are both available.
- AliMeeting is a useful Chinese benchmark because it appears in the FastMSS evaluation, but that evaluates recognizers, not text simulators.

### Gaps
- Is there research simulating speaker-label errors in transcripts? Yes, as correction training data (SEC, deg2ref). I found no validation of simulated label-error distributions against real ones.
- I found no benchmark injecting controlled speaker swaps and measuring meeting-summary quality. MEDSAGE covers ASR noise only.
- I found no direct statistical comparison of NeMo simulated sessions against AMI. FastMSS's comparison is about training outcomes, and I did not extract a table of NeMo-vs-FastMSS accuracy.
- Scope limit: this was a bounded search, and several leads are snippet-only as marked. LibriCSS details and 2406.04927, 2506.05796 and 2412.03230 were not read in full.
