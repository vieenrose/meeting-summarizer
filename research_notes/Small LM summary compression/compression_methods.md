# Methods for compressing an existing bullet-list summary with a small LM

Context: Gemma-4 E2B with LoRA, 4k context, Chinese text, [m:ss]-anchored items grouped by topic, about 600 training chunks, 2 GPUs. The current SFT+DPO student keeps facts but shortens by only about 20 %. The target is 30-50 %.

## 1. Sentence/summary compression: edit-based, hybrid, fusion, densification, multi-pass

### Takeaway
Edit/tagging models (LaserTagger, Felix, EdiT5) are designed for low-data, high-precision rewriting. They beat seq2seq when only hundreds of examples exist, which is our regime. The transferable idea is to make the LM output edits rather than rewrite freely: keep/delete/merge decisions per item. Chain of Density (CoD) shows that iterative densification at a fixed length works and can be distilled into a smaller model.

### Cited Findings
- LaserTagger (Encode, Tag, Realize; 2019) treats text editing (including sentence fusion) as tagging with keep/delete plus a small added-phrase vocabulary. It is "comparable to strong seq2seq baselines with a large number of training examples, and outperforms them when the number of examples is limited" — [Google Research](https://research.google/pubs/encode-tag-realize-high-precision-text-editing/); [Google blog](https://blog.research.google/2020/01/encode-tag-and-realize-controllable-and.html)
- Felix (2020) does tagging plus insertion. On DiscoFuse sentence fusion it was evaluated with training subsets from 450k down to 450 examples. It "outperforms LaserTagger and can be trained on as little as a few hundred training examples", but on the full data BERT2BERT seq2seq beats it — [Google blog](https://www.research.google/blog/introducing-felix-flexible-text-editing-through-tagging-and-insertion/); [arXiv 2003.10687](https://arxiv.org/pdf/2003.10687)
- EdiT5 (2022) is semi-autoregressive editing warm-started from T5. It is comparable to T5 in high-resource settings, clearly better in low-resource settings, and up to 25x faster in decoding steps — [arXiv 2205.12209](https://arxiv.org/pdf/2205.12209)
- Chain of Density (Adams et al., NewSum 2023) has GPT-4 rewrite a summary repeatedly at fixed length, adding missing entities by fusing and compressing. The authors released 500 annotated and 5,000 unannotated CoD summaries — [ACL Anthology](https://preview.aclanthology.org/fix_video/2023.newsum-1.7.pdf)
- Instructor fine-tuned GPT-3.5 on GPT-4 CoD outputs, reporting about 20x lower latency and 50x lower cost while keeping entity density. This is a vendor blog with no independent benchmark — [Instructor blog](https://python.useinstructor.com/blog/2023/11/05/chain-of-density/)
- An extract-to-abstract (E2A) pipeline prompts the LLM to first select a budgeted, low-redundancy set of salient sentences, with the budget scaled to source length, and then abstract them — [arXiv 2512.03503](https://arxiv.org/pdf/2512.03503)
- A caution from multi-document GPT summarization: an extraction step can reduce the abstractive step to "a mere rewriter" — [arXiv 2310.05690](https://arxiv.org/pdf/2310.05690)
- Chinese deletion-based compression corpus: 151k (sentence, compression) pairs built from dependency trees, plus 1,000 human gold compressions (news). Neural deletion and generative models trained on it beat baselines; the data is public — [LREC 2022](https://aclanthology.org/2022.lrec-1.742)
- Chinese compression is hard because of scarce parallel data, segmentation granularity, and imperfect parsing — [SOM-NCSCM, EMNLP 2021](https://preview.aclanthology.org/fix_video/2021.emnlp-main.33.pdf)

### Inferences
- With about 600 chunks, the editing literature says to constrain the output space. Reformulate the task as producing an edit plan per item: KEEP / DROP / MERGE(i,j) / SHORTEN. Deterministic code then applies the plan and carries anchors and numbers through. This is a tagging problem that a 2B LoRA can learn from hundreds of examples, much like Felix/LaserTagger.
- CoD's fixed-length rewrite is the inverse of our need (same facts, fewer characters). An "iso-fact, shrink-length" loop of 2-3 passes is a plausible analogue. Expect diminishing returns after 2 passes, since CoD humans preferred mid-density steps (from the paper; exact numbers not re-verified here).
- Multi-pass at a 4k context is cheap per topic group: compress each topic block independently.

### Gaps
- No found paper measures edit-tag vs. free-rewrite compression of bullet lists specifically, or uses decoder-only models of about 2B.
- Exact EdiT5/Felix sentence-fusion table numbers were not extracted (the PDF table was garbled).

## 2. Length-control tricks

### Takeaway
Plain prompt budgets are followed only about 50-60 % of the time, even after fine-tuning a 7B. Explicit length signals in the training data (target lengths derived from the gold, meta-length tokens) and length-aware preference objectives work better. DPO itself tends to push length up, which may explain our ~20 % ceiling.

### Cited Findings
- Llama-2-7B fine-tuned on GPT-4 synthetic call summaries with six length-specific prompt types (50/100 words, 1-2 sentences, and so on) met the 50-word target in about 56 % of cases and the 100-word target in about 60 %. Training on summarization data without length instructions lowered adherence, in some settings to 0 %. Data: 580 default, 7,248 general, and 3,327 length-specific examples. Factuality matched GPT-4 (4.80 vs. 4.80, GPT-4-judged) — [arXiv 2410.18624](https://arxiv.org/html/2410.18624v1)
- Ruler (Findings EMNLP 2024) adds Meta Length Tokens, trained on a curated dataset. The average gain on target-length generation was +27.97 Precise Match and +29.57 Flexible Match across LLMs. Code is at github.com/Geaming2002/Ruler — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.172); [arXiv 2409.18943](https://arxiv.org/pdf/2409.18943)
- Up-weighting the EOS token in the cross-entropy loss controls summary length with no architecture change, and works on decoder LLMs — [arXiv 2506.05017](https://arxiv.org/pdf/2506.05017v1)
- Length control without specialised fine-tuning, plus an SFT-on-own-outputs variant (Llama-3.1-8B, Qwen3; GovReport) — [arXiv 2601.01768](https://arxiv.org/pdf/2601.01768)
- RL length control with a rule-based length reward (modified PPO) on GPT-2-sized models — [arXiv 2406.10278](https://arxiv.org/pdf/2406.10278)
- DPO shows significant "length hacking" across hyperparameters (out-of-distribution bootstrapping); R-DPO adds a length penalty — [arXiv 2403.19159](https://arxiv.org/pdf/2403.19159)
- The DPO implicit reward correlates strongly with length. LD-DPO cut length by 10-40 % vs. DPO on Llama2-13B, Llama3-8B and Qwen2-7B — [arXiv 2409.06411](https://arxiv.org/pdf/2409.06411); SimPO length normalisation is mentioned in the same survey — [arXiv 2410.15595](https://arxiv.org/pdf/2410.15595)

### Inferences
- Build length-conditioned SFT. For each training chunk, create two or three gold targets at ratios such as 0.5/0.65/0.8. Put the explicit char budget, or a bucketed meta-token like `<len_60%>`, in the prompt. Small models follow buckets better than raw numbers (Ruler's motivation).
- For DPO, pick chosen = shorter, fact-complete and rejected = longer, or use R-DPO/LD-DPO-style length regularisation. Vanilla DPO likely pulls toward longer outputs.
- Countdown/budget tokens: there was no direct evidence for small-model summarization beyond Ruler. Code-side enforcement (a per-topic item cap, truncation, retry if over budget) is cheap and deterministic.
- Two-step "plan then write" is effectively section 1's edit plan. The plan step gives a countable length lever: the number of items kept.

### Gaps
- No found paper reports length adherence for models of 2B or smaller on Chinese.
- EOS-weighting magnitude results were not retrieved.

## 3. Structured/programmatic hybrids

### Takeaway
Clustering or dedup before the LM is an established way to remove redundancy (TF-IDF/embedding clustering, then an abstractive model). It offloads to code the part small models are worst at: global redundancy detection across a long list. Direct evidence specific to small LMs is thin.

### Cited Findings
- TF-IDF + K-means sentence clustering to remove redundancy, then BART abstraction — [IJACSA 2024](https://ftp.saiconference.com/Downloads/Volume15No10/Paper_115-Optimizing_Text_Summarization_with_Sentence_Clustering.pdf)
- Clustering in semantic space to select diverse sentences reduces summary redundancy (BERT scorer, CNN/DM) — [Scientific Reports 2024 (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11222522/)
- Dynamic clustering, then LLM compression to drop redundant details (RAG documents) — [arXiv 2504.03165](https://arxiv.org/pdf/2504.03165)
- Extraction-then-abstraction is standard for large collections, with the caveat about the rewriter role — [arXiv 2310.05690](https://arxiv.org/pdf/2310.05690)

### Inferences (proposed pipeline; untested)
1. Code: embed items with a small Chinese sentence encoder, then flag near-duplicate pairs above a cosine threshold within the same topic and within a time window (for example ±3 min). Consecutive same-speaker, same-topic items are merge candidates.
2. Code: strip Chinese filler/reporting verbs and hedges (表示, 指出, 提到, 認為, 決定要, 進行…的動作, 有關…的部分, 這個部分, 基本上). This is a regex lexicon validated on our gold; it likely yields 5-10 % of the length by itself (estimate; measure it).
3. LM (E2B LoRA): on the candidate groups only, emit one fused item with the earliest anchor, or an edit tag. The input is short, so fusion quality should be higher than whole-list rewriting.
4. Code: enforce the budget by dropping the lowest-salience items (salience = judge score or number/name density) until the target ratio is met. Carry anchors over from the source items.
- This fits the memory note that a code-built list beat end-to-end and that the dense-list cap is the binding lever.

### Gaps
- No source found that quantifies dedup-before-LM gains for a 1-3B model on meeting notes. This needs an in-house A/B (MS-dev, q12, ali20 per the project rule).

## 4. Fact-preserving constraints

### Takeaway
Lexically constrained decoding (forcing keyphrases or entities into the output) improves factual consistency plug-and-play. A cheaper equivalent for our case is post-hoc verification: every number, name and anchor in a compressed item must appear in its source items, otherwise reject or fall back to the source item.

### Cited Findings
- Constrained Abstractive Summarization (Mao et al., 2020): lexically constrained beam decoding with source-extracted keyphrases improves ROUGE and factual consistency on CNN/DM and XSum, by up to +13.8 ROUGE-2 with one manual constraint. It fixed hallucinated entities (BBC→ITV) — [arXiv 2010.12723](https://arxiv.org/abs/2010.12723)
- Pointer/copy behaviour is implicit in the tagging models (LaserTagger/Felix copy source tokens by construction, which gives high precision) — [Google Research](https://research.google/pubs/encode-tag-realize-high-precision-text-editing/)

### Inferences
- With llama.cpp or LiteRT on device, full constrained beam search is costly. Prefer (a) the edit-plan format, where anchors and numbers are copied by code, and (b) a post-check: a set-inclusion test of digits, names and [m:ss] against the merged source items.
- The project memory says string verifiers fail as a reward (AUC 0.62). They can still serve as a hard filter on copy-through tokens, not as a quality score.

### Gaps
- No constrained-decoding results found for Chinese, or for decoder LLMs of 2B or smaller.

## Feasibility ranking for E2B, 600 chunks, 2 GPUs (my judgment)
1. Code pre-pass (dedup candidates + filler regex) and code budget enforcement: hours, no training.
2. Length-conditioned SFT with ratio buckets and multiple gold lengths per chunk (teacher generates 0.5/0.65/0.8 versions, giving ~1,800 examples): one LoRA run.
3. Edit-plan output format (KEEP/DROP/MERGE ids) with code application: needs a teacher relabel and is the most fact-safe.
4. DPO with a length-regularised objective (R-DPO/LD-DPO) or shorter-chosen pairs.
5. 2-pass iterative compression at inference: no training, but double the latency.
