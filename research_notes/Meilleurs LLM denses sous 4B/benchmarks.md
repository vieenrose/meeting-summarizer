# Independent evidence: small LLMs (<~4B) on long-document and meeting summarization in one pass

**Bottom line.** I found no primary benchmark that measures a sub-4B LLM on one-pass summarization of long meetings (about 10k words or more), with faithfulness and coverage scored separately. Sub-4B numbers exist only for short inputs (up to 1,500 tokens) or a leaderboard with unpublished length breakdowns. Long-input numbers exist only for models of 6B and up.

**Reading depth.** Items marked [abstract/snippet] were seen only via a search summary or abstract page, not the full paper. All others were read in full text or tables, through an automated extraction. Percent-change figures under Inferences are my own arithmetic.

## Which benchmarks measure long-input summarization or long-context faithfulness, and which small models appear?

### Takeaway
Long-input benchmarks (FABLES, CNNSum, MSumBench, Wan et al.) contain no sub-4B model. Two sources do include sub-4B models: Zhou et al. (19 small models) caps inputs at 1,500 tokens, and the Vectara leaderboard mixes lengths up to 24k words with no length breakdown.

### Cited Findings

**Benchmarks with sub-4B models**

- Zhou et al. (NAACL 2025) tested 19 small models on news of 500-1,500 tokens only. The paper names longer articles as future work, and some models have a 2,048-token limit — [Evaluating SLMs for News Summarization](https://arxiv.org/html/2502.00641v1)
- Selected averages from that paper, across four datasets (BertScore is reference similarity, a rough proxy for content; "factual consistency" is scored by HHEM-2.1-Open, not humans) — [same source](https://arxiv.org/html/2502.00641v1):

| Model | Params | BertScore | Factual consistency % |
|---|---|---|---|
| Llama3.2-3B-Ins | 3.2B | 74.41 | 94.7 |
| Phi-3-Mini | 3.8B | 74.01 | 96.7 |
| Llama3.2-1B-Ins | 1.2B | 72.16 | 92.4 |
| Qwen2-1.5B-Ins | 1.5B | 71.40 | 92.5 |
| Gemma-1.1 | 2.5B | 71.22 | 95.7 |
| Qwen2-0.5B-Ins | 0.5B | 68.42 | 89.0 |
| InternLM2-1.8B-Chat | 1.8B | 67.91 | 89.5 |
| MiniCPM | 2.4B | 65.35 | 85.5 |
| LiteLlama | 460M | 39.19 | 64.1 |

- Vectara leaderboard, table dated October 22, 2026. Documents run from 50 to 24K words, across over 7,700 articles in a non-public dataset, and the page lists no parameter counts — [Vectara](https://github.com/vectara/hallucination-leaderboard/). Small-looking entries:

| Model | Hallucination rate | Answer rate |
|---|---|---|
| qwen3-4b | 5.7% | 99.9% |
| gemma-3-4b-it | 6.4% | 67.3% |
| ministral-3b-2410 | 7.3% | 99.9% |
| Phi-4-mini-instruct | 23.5% | 92.5% |
| ministral-3-3b-2512 | 24.2% | 74.3% |

- An older leaderboard snapshot (December 2024), reported second-hand, gave Gemma-1.1-2B-it 27.8%, Qwen2.5-0.5B-Instruct 25.2% and GPT-4o 1.5% — [HalluLens](https://arxiv.org/pdf/2504.17550) [abstract/snippet]

**Meeting benchmarks**

- Tiny Titans compared fine-tuned FLAN-T5 (780M), TinyLLaMA and LiteLLaMA with zero-shot LLaMA-2, GPT-3.5 and PaLM-2. Most small models stayed below the larger zero-shot models even after fine-tuning. FLAN-T5 was the exception — [Fu et al. 2024](https://arxiv.org/abs/2402.00841v1) [abstract/snippet; no scores seen]
- A two-stage (not one-pass) QMSum system using LFM2.5-1.2B reached ROUGE-1 35.41 on query-focused summaries. Hosted models given the full transcript peaked at 32.43, but their outputs ran 3-4x longer than references and no factuality was measured — [Yang, single-author preprint](https://www.alphaxiv.org/abs/2609.25028.md)
- Laskar et al. used QMSum (filtered, 10,546 average transcript length), AMI (7,194) and ICSI (13,998). LLaMA-2-7B, just above the size range, was given the first 2,500 words. ROUGE-1 was 25.48 / 30.22 / 17.72 respectively — [Laskar et al.](https://arxiv.org/html/2310.19233v3)
- In QMSum-Mistake error detection (not generation), Phi-3-mini and Gemini trailed GPT-4 — [arXiv 2407.11919](https://arxiv.org/pdf/2407.11919) [abstract/snippet]

**Benchmarks with no sub-4B model**

- MSumBench scores faithfulness and completeness separately, including a meeting domain drawn from MeetingBank. Its smallest LLM is Gemma 2 27B. Faithfulness and completeness were reported for English — [Min et al. 2025](https://arxiv.org/pdf/2506.00549):

| Summarizer | Faithfulness | Completeness |
|---|---|---|
| Claude 3.5 Sonnet | 89.42 | 52.67 |
| Qwen 2.5 72B | 87.95 | 50.87 |
| Gemma 2 27B | 87.02 | 37.06 |
| Llama 3.1 70B | 83.50 | 39.19 |

- FABLES covers 26 books averaging 121,467 tokens, with human-rated claims. Summaries were made by hierarchical merging, so it is **not a one-pass result**. Faithful claims ranged from 70.04% (Mixtral) to 90.66% (Claude-3-Opus). Summaries flagged for omissions ranged from 52.0% (Claude-3-Opus) to 84.6% (GPT-3.5-Turbo) — [Kim et al.](https://arxiv.org/html/2404.01261v1)
- FaithBench has human labels on 10 LLMs from 8 families, and annotation limits prevented exploring sizes within a family. Best detectors are near 50% accuracy — [FaithBench](https://ar5iv.labs.arxiv.org/html/2410.13210) [abstract/snippet]
- HalluMix benchmarks detectors, not summarizers. The best detector reached 0.82 accuracy and 0.84 F1, with performance gaps between short and long contexts — [HalluMix](https://arxiv.org/html/2505.00506v1) [abstract/snippet]
- LongNovel is a bilingual detection benchmark on 29 Chinese novels, 16k-100k tokens. The abstract names no models and gives no numbers — [LongNovel](https://arxiv.org/abs/2608.18082) [abstract/snippet]

### Inferences
- Small-model faithfulness near 95% on short news says nothing reliable about two-hour meetings. It should not be extrapolated.
- Faithfulness and coverage diverge sharply in MSumBench: Gemma 2 27B is close to the top on faithfulness but about 15 points behind on completeness. A faithfulness-only leaderboard would hide that.
- The Vectara rates depend on answer rate and an automatic judge, and the mix of lengths is not broken out. They rank models only loosely for this use.

### Gaps
- No sub-4B result found on full-transcript one-pass QMSum, MeetingBank or VCSum. MeetingBank and QMSum searches returned no Gemma results.
- I did not retrieve Tiny Titans score tables or any human-rated faithfulness figures for sub-4B models.
- LongBench: not examined, and it is not a summarization-specific benchmark as far as I can confirm from this search.

## How does quality degrade with input length, and at what lengths? Position bias, lead bias, attribution errors?

### Takeaway
All measured degradation comes from models of 6B and up. Chinese novels lose ROUGE-L steadily from 16k to 128k tokens, and non-summarization tasks show large drops well inside the claimed context. Position effects are U-shaped or lead-biased, with the middle neglected. I found no numeric attribution-error rate by length.

### Cited Findings
- CNNSum ROUGE-L by input size, 16k / 32k / 64k / 128k tokens — [CNNSum](https://arxiv.org/html/2412.02819v2):

| Model | 16k | 32k | 64k | 128k |
|---|---|---|---|---|
| ChatGLM3-6B-128K | 17.2 | 16.1 | 14.8 | 13.7 |
| Yi-6B-200K | 9.9 | 9.4 | 8.8 | 4.0 |
| Yi-6B (4k context) | 8.8 | 4.4 | 2.7 | 2.3 |
| InternLM2.5-7B-Chat-1M | 18.0 | 17.1 | 14.7 | 13.0 |
| Qwen2.5-7B-Instruct | 15.7 | 14.0 | 12.7 | 9.6 |
| GLM4-9B-Chat-1M | 19.0 | 17.9 | 16.5 | 15.4 |
| Qwen2.5-72B-Instruct | 19.6 | 17.6 | 13.6 | 13.4 |
| Yi-1.5-34B-Chat-16K | 13.8 | 12.3 | 10.9 | 0 |

- Du et al. report that with perfect retrieval, performance still falls 13.9%-85% as input length grows, within claimed limits. This holds with whitespace or masked filler. Tested models include Llama-3.1-8B and Mistral-7B; the tasks are QA, math and code. "VarSum" there appears to be a variable-summing task, not summarization (my reading) — [Du et al., Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1264.pdf)
- Ravaut et al.: LLM summaries show significantly stronger lead bias than references on all datasets. Bigrams concentrate in the first 20% of source words, and distributions differ statistically (p<0.001) in all but 4 of 55 dataset-model setups. Models visible in the text include Flan-UL2, Llama-2-7B/13B, Xgen-7B and Mistral-7B, with context windows of 2k-8k tokens — [Ravaut et al., v6](https://arxiv.org/pdf/2310.10570). A search listing described this as 4 LLMs and 10 datasets under an earlier title; I could not confirm those counts in the v6 text I read.
- The same paper reports a U-shape, where the first and last 10% of the context are much more represented. Focus varies by model: Flan-UL2 favours the end, Xgen-7B and Mistral-7B the beginning, Llama-2 and GPT-3.5 both — [same source](https://arxiv.org/pdf/2310.10570)
- Wan et al.: faithfulness curves are U-shaped on ArXiv, PubMed, Multi-News and MultiXScience, and closer to linear on DiverseSumm. Models were GPT-3.5, GPT-4o, Llama-3.1-8B/70B and Mixtral variants, on documents from 805 to 87,913 words. Position-focused prompting raised faithfulness to neglected positions; hierarchical merging and incremental updating scored below the original prompt on all datasets — [Wan et al.](https://arxiv.org/html/2410.23609v2)
- Length is non-monotonic in that paper: on PubMed and ArXiv, faithfulness drops as documents are added, then improves past a threshold, while MultiNews rises steadily. No numbers appear in the text — [same source](https://arxiv.org/html/2410.23609v2)
- Longer input does not reliably help on meetings. Laskar et al. saw gains on datasets over 10,000 words (QMSum Filtered, ICSI) but drops on AMI — [Laskar et al.](https://arxiv.org/pdf/2310.19233) [abstract/snippet for this claim]
- Laskar et al.'s LLaMA-2-7B rewrite-style chaptering beat first-2,500-word truncation on ROUGE-1 (QMSum 27.99 vs 25.48, AMI 37.62 vs 30.22, ICSI 26.59 vs 17.72). Truncation discards content, so this mostly reflects coverage — [Laskar et al.](https://arxiv.org/html/2310.19233v3)
- FABLES: most unfaithful claims concern events and character states, and invalidating them requires indirect reasoning. Key events are missing in 33.3%-65.4% of summaries across models — [Kim et al.](https://arxiv.org/html/2404.01261v1)

### Inferences
- From 16k to 128k tokens, ChatGLM3-6B-128K loses about 20%, GLM4-9B about 19%, and Qwen2.5-7B about 39% of ROUGE-L. Yi-1.5-34B reaching 0 suggests context-limit failure, not gradual decline.
- Model size is not the main driver in this table: 6B-9B long-context models hold up as well as or better than Qwen2.5-72B at 128k. Effective context support matters more. This does not establish behaviour under 4B.
- ROUGE-L is coverage-like and cannot show faithfulness decline. CNNSum therefore answers only half the question.
- A 2-hour meeting (commonly tens of thousands of Chinese characters) falls near the bottom of the CNNSum range, but novels and meetings differ, so this is only a rough analogy.

### Gaps
- No faithfulness-by-length curve found for any sub-4B model, and no numeric values for Wan et al.'s length figure in the text.
- I found no primary source quantifying speaker-attribution errors against length. MSumBench reports factuality error types, but I did not extract per-type values. The project's own contradiction data is the closest evidence available and is not independent.
- Position effects were not measured on real meeting transcripts in the papers read.

## Any evidence for Chinese or mixed Chinese-English?

### Takeaway
Chinese evidence exists but stops at 6B and larger models, and it is novels or translated text. I found nothing on mixed Chinese-English or on zh-TW meetings. MSumBench shows Chinese lowers both faithfulness and completeness, more so for open models.

### Cited Findings
- MSumBench English-to-Chinese averages for open models: faithfulness 86.16 to 78.64, completeness 42.37 to 32.63. Proprietary models: faithfulness 87.23 to 80.45, completeness 52.5 to 48.11 — [Min et al. 2025](https://arxiv.org/pdf/2506.00549)
- Important caveat: MSumBench's Chinese documents are translations of English sources, using an LLM pass with screening and human review, including the meetings — [same source](https://arxiv.org/pdf/2506.00549)
- News shows higher key-fact coverage than Meeting in both languages, and Chinese shows larger imbalance across key-fact categories — [same source](https://arxiv.org/pdf/2506.00549)
- Gemma 2 27B in Chinese: faithfulness 78.53, completeness 32.18. Qwen 2.5 72B: 80.29 and 40.94 — [same source](https://arxiv.org/pdf/2506.00549)
- CNNSum (695 human-annotated samples, Chinese novels, 16k-128k tokens) has no model under 4B. The smallest are 6B — [CNNSum](https://arxiv.org/html/2412.02819v2)
- VCSum has 239 real Chinese meetings, over 230 hours, with overall summaries of about 200-250 words. Its original baselines predate modern LLMs, using 512-2048 token chunks — [VCSum](https://ar5iv.labs.arxiv.org/html/2305.05280) [abstract/snippet]
- Zhou et al.'s small-model study includes Chinese-origin models (Qwen, InternLM, MiniCPM), but on news summarization as summarized above; I did not confirm any Chinese-language data — [Zhou et al.](https://arxiv.org/html/2502.00641v1)

### Inferences
- VCSum is the natural public test for this use, yet I found no modern small-LLM result on it. Running one would be new evidence, not replication.
- Because MSumBench Chinese is translated, it probably understates difficulties of real spoken Chinese and ASR noise. That is my judgement, not a measured finding.

### Gaps
- No primary benchmark found for code-switched Chinese-English summarization, Traditional Chinese meetings, or ASR-noisy Chinese at any model size in this search. The search was limited, so this is "not found", not "does not exist".

## Does model size, thinking mode or fine-tuning change one-pass long summarization among small models?

### Takeaway
Size: on short inputs, larger small models tend to do better, but not strictly. Thinking: no sub-4B summarization test found. Fine-tuning: evidence is mixed and comes from 6B+ on long inputs or short-output meeting comparisons.

### Cited Findings
- **Size.** Larger and newer models generally do better, not strictly; Llama3.2-1B-Ins (1.2B) outscores several larger models. All on inputs up to 1,500 tokens — [Zhou et al.](https://arxiv.org/html/2502.00641v1)
- **Instruction tuning.** Instruct versions gain large BertScore but not always factual consistency: Llama3.2-3B 64.31 vs -Ins 74.41 (consistency 95.2 vs 94.7); Llama3.2-1B 60.17 vs -Ins 72.16 (94.2 vs 92.4) — [same source](https://arxiv.org/html/2502.00641v1)
- **Prompts.** Complex prompts can hurt smaller models. Qwen2-0.5B-Ins consistency falls from 89.6 (simplest) to 78.2 (most detailed), and summary length rises from 65 to 151 words — [same source](https://arxiv.org/html/2502.00641v1)
- **Fine-tuning, long input.** Training Yi-6B and Qwen1.5-7B on concatenated ~16k short-summary data substantially improved L and XL scores. I did not capture reliable values from Table 5 — [CNNSum](https://arxiv.org/html/2412.02819v2). Chat or instruct variants can also hurt the base model on long inputs, per the same paper [abstract/snippet for this claim]. In its table, though, Yi-6B-Chat beat Yi-6B at 16k (13.5 vs 8.8) and Qwen2-7B-Instruct beat Qwen2-7B at all four lengths.
- **Fine-tuning, meetings.** Most small models stay below larger zero-shot models after fine-tuning — [Tiny Titans](https://arxiv.org/abs/2402.00841v1) [abstract/snippet]. On QMSum (spans, not one-pass), fine-tuning the same base added +5.29 ROUGE-1 [+4.02, +6.56], and swapping a 4,500-word truncated transcript for 2,000 retrieved words added +1.55 [+0.58, +2.51] — [Yang](https://www.alphaxiv.org/abs/2609.25028.md). That paper reports automatic metrics only.
- **Thinking.** On large reasoning models (O1, O3, GPT-5), raising internal reasoning budget did not reliably improve summarization and could reduce factual consistency. Explicit reasoning prompts tended to raise reference scores at the cost of faithfulness — [Yuan & Zhang](https://arxiv.org/abs/2512.03503v2) [abstract/snippet; large models only]
- **Thinking, detection only.** Qwen3 thinking mode raised recall and reduced uncertainty in hallucination detection, not summary generation — [arXiv 2611.08231](https://arxiv.org/html/2611.08231) [abstract/snippet]

### Inferences
- No direct support exists for assuming thinking mode helps small models on long summaries; available evidence on large models points to no reliable gain.
- Fine-tuning seems to mostly raise reference similarity and coverage-like metrics. No source here shows it improves human-rated faithfulness on long input for sub-4B models.

### Gaps
- No primary study found of thinking on vs off for any sub-4B model on summarization.
- No primary study found of fine-tuning effects on sub-4B one-pass long meeting faithfulness, or of size effects within sub-4B on inputs above 1,500 tokens.
