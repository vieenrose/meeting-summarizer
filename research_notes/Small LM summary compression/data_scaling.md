# Scaling training data for summary compression when real inputs are scarce

Setting: Gemma-4-E2B-class on-device model compresses its own zh-TW timestamped bullet lists 30-50 % with little fact loss. ~593 real chunks; Haiku teacher (~$0.001/call), Sonnet for verification (~14x Haiku per local memory note, ~$0.013/call — internal estimate, not a public price).

## 1. Synthetic data for compression/summarization (teacher pairs, reverse generation, noising, distillation papers)

### Takeaway
Distilling a large teacher's summaries into a small student works at scale (InheritSumm, Impossible Distillation), and reverse "back-summarization" (training or prompting a model to expand short text into long, then training long->short) has precedent in low-resource summarization. For this task the cheapest high-yield route is: real inputs -> many Haiku compressions (best-of-n), plus synthetic inputs made by expanding/noising real lists.

### Cited Findings
- InheritSumm (Microsoft, EMNLP 2023 Findings) distilled GPT-3.5 into a compact ZCode++ summarizer using GPTSUMM, >7M document-summary pairs with GPT-written summaries; it matched or beat GPT-3.5 zero/few-shot. — [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.927); [arXiv 2305.13083](https://arxiv.org/pdf/2305.13083.pdf)
- Impossible Distillation (Jung et al., NAACL 2024): builds a sentence summarization/paraphrase dataset (DIMSUM+, 3.4M pairs) from GPT-2-scale LMs by sampling from the "paraphrastic proximity" region and filtering; a 770M student beats GPT-3 175B on quality and controllability. Filtering (entailment, length/compression ratio, diversity) is the central ingredient. — [arXiv 2305.16635](https://arxiv.org/abs/2305.16635v1); [NAACL entry](https://preview.aclanthology.org/setup/2024.naacl-long.250)
- Back-summarization: a backward model trained to predict transcripts from reports generated synthetic transcripts added to forward training data; datasets weighted during training; synthetic outputs selected while avoiding models that copy too much. — [arXiv 2007.15296](https://arxiv.org/pdf/2007.15296)
- German summarization (SwissText 2019): reverse system (summary -> text) generated synthetic sources from Common Crawl; iterative regeneration; synthetic data effective in low-resource condition. — [academia.edu copy](https://www.academia.edu/71151655/Idiap_Abstract_Text_Summarization_System_for_German_Text_Summarization_Task)
- Distilling step-by-step (Hsieh et al., ACL 2023 Findings): adding LLM rationales as multi-task supervision lets small models beat standard fine-tuning/distillation with far fewer examples on 4 benchmarks. — [arXiv 2305.02301](https://arxiv.org/abs/2305.02301); [ACL](https://aclanthology.org/2023.findings-acl.507)
- "DiSCo" as requested does not appear to exist for summarization. Closest: DisCo (2305.12074) — co-training of several distilled small students with different augmentations for semi-supervised text classification and extractive summarization; students ~7.6x smaller, 4.8x faster at comparable performance. A different DiSCo (2410.14609) is conversational-search retrieval, irrelevant. — [arXiv 2305.12074](https://arxiv.org/abs/2305.12074v3); [arXiv 2410.14609](https://arxiv.org/abs/2410.14609v2)
- A small-model summarization study found T5-small (60M) could approach GPT-3.5-Turbo using CNN/DM mixed with GPT-4-generated data. — [eScholarship](https://escholarship.org/uc/item/1n06g01k)

### Inferences
- Reverse generation fits this task unusually well: a "verbose redundant list" is easy for Haiku to create from a gold concise list (duplicate items, split one fact across two timestamps, add filler/hedges, restate), and the concise list is then a *known-faithful* target — fact loss in the target is zero by construction. That avoids the main risk of forward teacher pairs (teacher drops facts). Caveat: synthetic verbosity must resemble the student's real redundancy patterns (repeated topics across segments, near-duplicate items), otherwise distribution shift; seed the expander with examples of real student outputs.
- Rule-based noising (duplicate item with paraphrase, split item, merge adjacent timestamps, shuffle within a window) is free and lets you make ~5-10 variants per real chunk; the concise target stays fixed.
- Forward pairs: run Haiku k=4-8 compressions per real chunk (593 x 8 ≈ 4.7k calls ≈ $5), keep best by fact check + length gate. Cheap; diversity of targets helps.
- Cost envelope: 10k synthetic pairs (expand + compress + Haiku self-check) ≈ 30k Haiku calls ≈ $30; Sonnet-verify a 10 % audit sample (1k) ≈ $13. Training a 2B LoRA on 10k short pairs is hours on 2 GPUs.

### Gaps
- No paper found specifically on list/bullet compression or "expand-then-compress" self-generated data for LLM SFT; evidence is transferred from document/sentence summarization.

## 2. Self-improvement loops (ReST-EM, STaR, self-rewarding, rejection sampling)

### Takeaway
Iterated "sample -> filter by a verifier -> SFT" (ReST-EM) beats single-pass extra data and beats human-data SFT when a reliable binary filter exists; self-rewarding (model as own judge + iterative DPO) works at 70B but depends on judge quality, which is weak at 2B. Use an external judge (Haiku/local judge) as the filter, not the student.

### Cited Findings
- ReST-EM (Singh et al. 2023, PaLM-2, MATH/APPS): sample, keep outputs a binary checker marks correct, fine-tune, repeat; scales with model size and surpasses fine-tuning on human data. 3x more solutions in one iteration gave 40.3 % pass@1 vs 41.0 % (iter 2) and 41.9 % (iter 3) — iterations beat more data in one pass. Even a ~5K-question subset with one model solution each beat human-data SFT. — [arXiv 2312.06585](https://arxiv.org/abs/2312.06585)
- Self-Rewarding LMs (Yuan et al., ICML 2024): model generates candidates, judges them via LLM-as-judge prompt, trains with DPO on resulting pairs; 3 iterations on Llama 2 70B outranked Claude 2 / GPT-4 0613 on AlpacaEval 2.0; authors call it preliminary. — [arXiv 2401.10020](https://arxiv.org/abs/2401.10020v3)
- LIMA: 1,000 curated examples sufficient for strong style alignment of a 65B model (equal or preferred to GPT-4 in 43 % of cases) — quality over quantity, but for a large model. — [arXiv 2305.11206](https://arxiv.org/pdf/2305.11206)
- LoRA for multilingual summarization is competitive with full FT at high data and excels in low-data and cross-lingual transfer. — [NAACL 2024 Findings](https://preview.aclanthology.org/naacl24-info/2024.findings-naacl.77)

### Inferences
- Concrete loop for this project: student samples n=8 compressions per chunk (real + synthetic inputs) at temperature ~0.8 -> filter by (a) length ratio 0.5-0.7, (b) code-checked timestamps/numbers preserved, (c) Haiku fact-loss judge -> SFT on survivors (or DPO best vs worst) -> repeat 2-3 rounds. Student generation is free (local GPUs); judge cost ≈ 593x8 ≈ $5/round on real chunks.
- Memory note: a programmatic string verifier had AUC 0.62 vs the judge in this project, so the LLM judge must be the gate; a code check is only a pre-filter.
- Prior project result (OPD round 1 helped, round 2 null) matches ReST-EM's diminishing per-iteration gains; expect 1-2 useful rounds.
- Example counts: for a narrow transform skill on a 2B LoRA, low thousands of filtered pairs is the plausible regime (inference from LIMA/ReST-EM 5K subset); 593 real chunks x several variants reaches that.

### Gaps
- No controlled study found of data-size vs gain for small-LM LoRA summarization/compression; numbers above are inference.
- STaR not separately fetched (rationale bootstrapping for reasoning; mechanism same as ReST-EM).

## 3. Quality control of synthetic pairs and model-collapse risk

### Takeaway
Collapse arises when synthetic data *replaces* real data across generations; accumulating real + synthetic avoids it. With scarce real data, a modest synthetic share helps; gate pairs on faithfulness, length and diversity.

### Cited Findings
- Gerstgrasser et al. "Is Model Collapse Inevitable?": if data accumulates and models train on real + synthetic mixtures, collapse does not occur (vs replacement). — [arXiv 2404.01413](https://arxiv.org/abs/2404.01413v2)
- Kazdan, Schaeffer, Gerstgrasser et al. "Collapse or Thrive?": when real data are scarce, a small amount of synthetic data can reduce test loss; when real data are ample, any synthetic data increases test loss on real data. — [arXiv 2410.16713](https://arxiv.org/html/2410.16713v4)
- Dohmatob, Feng, Kempe argue adding synthetic data is not harmless (regression setting). — [The Register summary](https://www.theregister.com/2024/05/09/ai_model_collapse/)
- Impossible Distillation relies on filtering for entailment/compression/diversity to get its quality. — [arXiv 2305.16635](https://arxiv.org/html/2305.16635v4)
- Back-summarization selected synthetic models avoiding excessive copying. — [arXiv 2007.15296](https://arxiv.org/pdf/2007.15296)

### Inferences
- Gates: (1) compression ratio band; (2) every timestamp in output exists in input, numbers/names subset of input (code); (3) Haiku "which input facts are missing/changed" judge, reject on any contradiction (binding errors are this project's dominant failure); (4) near-dup dedupe across synthetic inputs (MinHash on chars); (5) Sonnet audit 5-10 % to measure judge precision.
- Always keep the 593 real chunks in every round, upsampled; never train round t+1 only on round-t student outputs.
- Hold out real MS-dev / q12 / ali20 per validate-on-all-domains rule; never generate synthetic from eval sessions.

### Gaps
- No direct evidence on collapse for short-horizon (2-3 round) LoRA self-training; theory papers use many generations.

## 4. Real vs synthetic mixing and out-of-domain Chinese corpora

### Takeaway
Mix with real data upsampled (e.g., real ≥ 20-30 % of steps) and use out-of-domain Chinese corpora only as a light warm-up; VCSum is the only real Chinese meeting summary set and is small.

### Cited Findings
- VCSum (ACL 2023 Findings): 239 real Chinese meetings, >230 h, with topic segmentation, headlines, segment summaries, overall summaries, salient sentences. — [ACL](https://aclanthology.org/2023.findings-acl.377); [arXiv 2305.05280](https://arxiv.org/abs/2305.05280v1)
- CNewSum: 304,307 Toutiao news documents with human summaries (2015-2020), avg doc 730 chars; CLTS ~185k. — [arXiv 2110.10874](https://arxiv.org/abs/2110.10874)
- Back-summarization weighted real vs synthetic datasets via sampling frequency. — [arXiv 2007.15296](https://arxiv.org/pdf/2007.15296)
- "Collapse or Thrive?": synthetic helps only when real is scarce — supports a small-to-moderate synthetic share. — [arXiv 2410.16713](https://arxiv.org/html/2410.16713v4)

### Inferences
- News corpora (CNewSum, LCSTS) teach doc->summary, not list->shorter list, and are simplified Chinese; risk shifting output style/script away from zh-TW bullets. Low value; if used, convert them to the target format (Haiku writes a verbose bullet list from the article, then the concise list) — i.e., use them only as a source of diverse *content* for reverse generation.
- VCSum segment summaries could be turned into bullet lists for extra meeting-domain inputs (license check needed); AliMeeting is already in-house.
- Suggested starting mix: ~600 real (x3 upsample) + 3-5k reverse-generated + 2-3k filtered forward/self-sampled pairs; ablate synthetic share 0/50/80 % on the 3 eval domains.

### Gaps
- LCSTS size (~2.4M Weibo pairs, Hu et al. 2015) not verified in this session.
- No published optimal real:synthetic ratio for summarization SFT; must be tuned empirically.
