# Evidence: dense open-weight LLMs of 4B-7B on one-pass summarization of long documents and meetings

**Bottom line.** I found one 2025-26 source that scores a 4B model on full meeting summarization with hallucination and omission as separate dimensions (Re-FRAME: Gemma 3 4B, single pass, QMSum). I found one that scores Qwen2.5-7B one-pass on ~10k-word QMSum (segment tree search paper). I found no length curve for faithfulness at 4-7B, no Chinese faithfulness result at 4-7B, and no result for Qwen3.5-4B, Gemma 4 E4B, Hunyuan-4B, Mellum-4b or Spark-X2.6-4B on long summarization.

**Reading depth.** Re-FRAME and Evaluation-as-Search were read from locally extracted PDF text (tables included). Papers marked [automated extraction] were read through a page-extraction model, so their numbers should be spot-checked before being quoted in a final report. Items marked [snippet] were seen only in a search summary. This was a limited search (about 25 tool calls), so "not found" does not mean "does not exist". Scope limits: LongBench, VCSum's own tables and FABLES were not re-examined at 4-7B beyond searches; earlier notes record FABLES as hierarchical merging with no model in this size range.

**Independence.** Everything below is independent of the model vendors unless marked otherwise. None of the summarization numbers found comes from a vendor. The T5Gemma 2 and LFM-7B RULER entries trace back to their developers' papers or posts.

## Which 4B-7B models have results on long summarization?

### Takeaway
Direct results exist for Gemma 3 4B (Re-FRAME, QMSum) and Qwen2.5-7B (QMSum), on top of the already known CNNSum table. Qwen3-4B has only a leaderboard number with mixed lengths. The long-context benchmarks AA-LCR and RULER are not summarization and give little usable data at this size.

### Cited Findings

**Re-FRAME: single-pass baseline for Gemma 3 4B** (independent; Findings of EMNLP 2025)

- Backbones compared under identical protocols, FRAME pipeline versus "single-pass summarization with the same backbone". The single-pass prompt asks for a summary of at most 250 tokens. Sample: 50 English samples each from QMSum and FAME for the main experiments. Reported QMSum average length is 7,303 (unit not stated), so it sits just under the 10k threshold — [Kirstein et al., Re-FRAME](https://aclanthology.org/2025.findings-emnlp.1094.pdf)
- Table 15, single-LLM columns, median on a 1-5 Likert scale from MESA, an LLM-based metric; lower is better. The table caption does not name the dataset, but the GPT-4o columns match the QMSum column of Table 2, so I read it as QMSum (my inference) — [same source](https://aclanthology.org/2025.findings-emnlp.1094.pdf):

| Single LLM | Hallucination | Omission | Coreference | Repetition | Irrelevance | ROUGE-1 | ROUGE-L | BERTScore F1 |
|---|---|---|---|---|---|---|---|---|
| GPT-4o | 3 | 3 | 0 | 4 | 2 | 37.73 | 21.39 | 81.61 |
| Gemini 1.5 Pro | 4 | 3 | 3 | 3 | 3 | 39.61 | 27.55 | 80.64 |
| Llama 3.1 8B | 5 | 4 | 1 | 3 | 3 | 20.56 | 18.69 | 85.31 |
| Gemma 3 4B | 4 | 4 | 4 | 2 | 4 | 20.10 | 19.14 | 84.66 |

- The same table for the multi-step FRAME pipeline (not one-pass): Gemma 3 4B hallucination 2.5, omission 2; Llama 3.1 8B hallucination 2.5, omission 2; GPT-4o hallucination 1, omission 1 — [same source](https://aclanthology.org/2025.findings-emnlp.1094.pdf)
- Standard deviations on hallucination are large for Gemma 3 4B single-pass (1.82), so a one-point median gap is weak evidence — [same source](https://aclanthology.org/2025.findings-emnlp.1094.pdf)
- The medians above were split from strings merged by PDF extraction (for example "41.82" as median 4, std 1.82). The split agrees with the paper's prose where it can be checked (2-2.5 point hallucination improvement, open-source FRAME hallucination 2.5).

**Segment tree search paper: one-pass Qwen2.5-7B on ~10k words** [automated extraction]

- QMSum documents average about 10.4K words (2.3K-23.9K). "Base" is one zero-shot summary-level pass; the extraction says full-transcript input is implied rather than stated. G-Eval scores (1-5, higher is better) — [Segment-level Tree Search](https://arxiv.org/html/2606.08445):

| Model, Base | Coherence | Consistency | Fluency | Relevance | Average | ROUGE-1 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 4.01 | 4.22 | 4.90 | 4.36 | 4.37 | 0.287 |
| Gemma-3-12B | 4.07 | 4.31 | 4.92 | 4.41 | 4.43 | 0.254 |
| Qwen2.5-72B | 4.19 | 4.43 | 4.95 | 4.58 | 4.54 | 0.256 |
| Reference summaries | 2.62 | 3.00 | 4.02 | 2.87 | 3.13 | n/a |

- Summary lengths differ: reference 64.7 words, Qwen2.5-7B 162.9, Qwen2.5-72B 238.8, and the S3 pipeline on 7B 486.9 — [same source](https://arxiv.org/html/2606.08445)

**Vectara leaderboard** (independent; table dated October 22, 2026; documents ~50 to ~24K words, over 7,700 non-public articles, no length breakdown) — [Vectara](https://github.com/vectara/hallucination-leaderboard/) [automated extraction]

| Model | Hallucination | Answer rate | Avg. summary words |
|---|---|---|---|
| qwen3-4b | 5.7% | 99.9% | 104.7 |
| qwen3-8b | 4.8% | 99.9% | 83.6 |
| gemma-3-4b-it | 6.4% | 67.3% | 77.4 |
| ministral-3b-2410 | 7.3% | 99.9% | 167.9 |
| ministral-8b-2410 | 7.4% | 99.9% | 196.0 |
| ministral-3-3b-2512 | 24.2% | 74.3% | 119.4 |
| ministral-3-8b-2512 | 21.7% | 99.1% | 139.4 |
| granite-3.3-8b-instruct | 10.6% | 100.0% | 131.4 |
| glm-4.7-flash | 9.3% | 91.6% | 71.8 |

- Hunyuan and InternLM do not appear on that page, according to the extraction. Gemma 4 E4B and Qwen3.5-4B did not appear in the rows returned, though I did not check the raw table for them — [Vectara](https://github.com/vectara/hallucination-leaderboard/)

**Long-context benchmarks that are not summarization**

- AA-LCR has 100 questions over documents of 10k-100k tokens, and the public page highlights only top models such as Kimi K3 at 88.7% — [Artificial Analysis](https://artificialanalysis.ai/evaluations/artificial-analysis-long-context-reasoning)
- The Artificial Analysis page for Qwen3 4B shows no AA-LCR score, with index values "N/A" and a 32k-token window — [Artificial Analysis](https://artificialanalysis.ai/models/qwen3-4b-instruct). An aggregator lists Qwen3 4B (Reasoning) at 0.0% — [BenchmarkList](https://benchmarklist.com/models/qwen3-4b-2/) [snippet]; that site's small-model pages looked inconsistent, so this number is unconfirmed.
- RULER, as listed by an aggregator: Qwen3-4B-Base with In-Place Test-Time Training 96.1 (context unstated), LFM-7B at 4K context 91.3, T5Gemma 2 4B-4B post-trained at 32K 83.1, and T5Gemma 2 4B-4B at 128K 57.6 — [Papers with Code mirror](https://paperswithcode.co/benchmark/ruler). The TTT figure is not in the abstract, which claims only superior performance "on tasks with contexts up to 128k" — [In-Place TTT](https://arxiv.org/abs/2604.06169). These are modified or non-standard architectures, not stock dense models.

**Community results, excluded as evidence**

- Search surfaced a personal blog giving a "summarization-faithfulness" of 5.3% for E4B and 7.5% for Gemma 3 4B on about 50 cases — [blog](https://aiexplorer-blog.vercel.app/post/gemma-4-e4b-enterprise-benchmark) [snippet]. Method and metric are unclear, so it should not be cited as benchmark evidence.

### Inferences
- Gemma 3 4B one-pass on meetings is rated as frequently hallucinating and omitting (median 4 of 5 on each). That is far from the 6.4% Vectara figure, but the two scales are not comparable.
- MESA hallucination and omission do separate faithfulness from coverage, though only as coarse LLM-judged Likert medians.
- A 0.0% AA-LCR for a 32k-window model on documents up to 100k tokens, if real, could reflect a context limit as much as ability.

### Gaps
- No long-summarization result found for Qwen3.5-4B, Gemma 4 E4B, Hunyuan-4B, Mellum-4b, Spark-X2.6-4B, Ministral or Granite at 4-7B, beyond the Vectara rows above.
- No MeetingBank, VCSum, FABLES or MSumBench result found at 4-7B. Earlier notes put MSumBench's smallest model at 27B.
- No stock-model RULER score found for Qwen3-4B, Gemma 3 4B or Ministral.
- Re-FRAME does not state how Gemma 3 4B handled context limits; a text search found no mention of truncation. Its figures may therefore not reflect the whole transcript.
- No faithfulness-by-length curve found for any 4-7B model. CNNSum (known) remains the only length curve, and it is ROUGE-L only.

## Any faithfulness or speaker-attribution results on meetings? Any Chinese or Chinese-English results?

### Takeaway
Meeting faithfulness at 4B exists only as Re-FRAME's MESA medians, which also include a coreference score. I found no 4-7B speaker-attribution rate. The nearest number is from question answering on larger models, and it shows misattribution rising as capability falls. I found no 4-7B Chinese faithfulness result and nothing on Chinese-English.

### Cited Findings
- Re-FRAME MESA coreference, single pass: Gemma 3 4B 4, Llama 3.1 8B 1, GPT-4o 0 (medians, lower is better; the FRAME pipeline brings Gemma 3 4B to 2). Coreference is not the same as speaker attribution, though it is the closest dimension — [Re-FRAME](https://aclanthology.org/2025.findings-emnlp.1094.pdf)
- MeetingProbe (Microsoft): over 3,000 annotated Q&A pairs from 20 transcripts. This tests question answering, not summarization. Speaker misattribution is 16.0% of 1,049 findings. As a share of each model's failures it is GPT-5.2-chat 10.7%, GPT-4.1 13.5%, GPT-4.1-mini 19.5%. These percentages are category shares, not error rates. Finding rates on hard questions run from 32.4% (GPT-5.2-chat) to 64.4% (Llama-3.3-70B-Instruct) and 76.4% (GPT-4.1-mini) — [Khairy et al.](https://arxiv.org/pdf/2608.20392). No model below 70B among the open models.
- Long-meeting summaries are hard for LLM judges too, with low correlation with human preference and many false positives on factual errors. The same paper notes that ASR transcripts add difficulty in speaker attribution — [CREAM, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/gong25c_interspeech.pdf) [snippet]
- DIAL-SUMMER defines a speaker misattribution error category for dialogue summaries — [arXiv 2602.08149](https://arxiv.org/pdf/2602.08149) [snippet]. I could not read its body, so I have no per-model values.
- Chinese: searches returned no modern LLM results on VCSum (239 real meetings, about 230 hours) — [VCSum](https://aclanthology.org/2023.findings-acl.377).
- Re-FRAME's FAME dataset includes German, but its main experiments as read here use English samples — [Re-FRAME](https://aclanthology.org/2025.findings-emnlp.1094.pdf)

### Inferences
- The MeetingProbe gradient is suggestive only. Extending it to 4-7B is my extrapolation from Q&A on much larger models.
- For Chinese at 4-7B, CNNSum (novels, ROUGE-L, coverage-like) is still the only evidence, and it says nothing on faithfulness.
- Running VCSum at 4-7B, scored for faithfulness and coverage separately, would be new evidence.

### Gaps
- No primary source found with speaker-attribution error rates for any 4-7B model on meetings.
- No Chinese meeting faithfulness at 4-7B, and no Chinese-English code-switched result at any size.

## Does 4-7B beat under-4B on the same long test? Size effect, thinking mode, fine-tuning?

### Takeaway
I found no long-input test containing both a 4-7B model and an under-4B model, apart from Vectara's mixed-length table, which does not break out long inputs. Within 4B and up, one-pass size effects are small. Pipeline design moved scores more than size. No thinking-mode evidence exists at this size. Fine-tuning has a strong ROUGE effect on long Chinese input but no faithfulness measure.

### Cited Findings

**Size**
- Single pass on QMSum, Gemma 3 4B and Llama 3.1 8B: hallucination 4 and 5, omission 4 and 4 — [Re-FRAME](https://aclanthology.org/2025.findings-emnlp.1094.pdf). The doubled size does not improve either median.
- One-pass G-Eval consistency runs 4.22 (Qwen2.5-7B), 4.31 (Gemma-3-12B), 4.43 (Qwen2.5-72B). Yet ROUGE-1 is highest at 7B, 0.287 versus 0.254 and 0.256 — [Tree Search paper](https://arxiv.org/html/2606.08445) [automated extraction]
- Qwen2.5-7B with S3 averages 4.56, above Qwen2.5-72B Base at 4.54, but its ROUGE-1 falls to 0.148 and summaries are about 3x longer at 486.9 words — [same source](https://arxiv.org/html/2606.08445)
- Vectara on mixed lengths: qwen3-4b 5.7% versus qwen3-8b 4.8%; ministral-3b 7.3% versus ministral-8b 7.4% — [Vectara](https://github.com/vectara/hallucination-leaderboard/)
- Across the 4B and 8B backbones, FRAME improved hallucination by 2-2.5 points and omission by 2 points, and the authors state the benefits "persist regardless of model scale" — [Re-FRAME](https://aclanthology.org/2025.findings-emnlp.1094.pdf). FRAME is multi-step, not one-pass.

**Fine-tuning**
- CNNSum, L / XL subsets: Yi-6B rises from 8.8 / 4.4 to 16.8 / 15.6, and Qwen1.5-7B from 12.1 / 10.9 to 18.4 / 16.1 (RoPE variant) after training on data averaging ~16k. The extracted table was scrambled and the row mapping is partly inferred, so verify against the PDF — [CNNSum](https://arxiv.org/html/2412.02819v2) [automated extraction]
- The paper states that within each series the best results were "almost always achieved by base models", which it calls better suited for fine-tuning — [same source](https://arxiv.org/html/2412.02819v2) [automated extraction]. The earlier notes flagged exceptions in its table (Yi-6B-Chat at 16k, Qwen2-7B-Instruct at all four lengths).

**Thinking mode**
- No study found of thinking on versus off for a 4-7B model on summarization. The only related item is the unconfirmed AA-LCR 0.0% for the Qwen3 4B reasoning variant above.

### Inferences
- The available evidence does not show that moving from under 4B to 4-7B improves long one-pass faithfulness. It also does not show the opposite. The comparison has simply not been published.
- One-pass 4-8B medians for hallucination and omission sit at 4-5 and 4. That suggests size alone in this range does not fix either, though a sample of 50 with an LLM judge and large spread limits confidence.
- ROUGE and judged consistency move in opposite directions across both size and pipeline in the tree search table, so a reference-based score alone can mislead when summary length differs.
- Re-FRAME's ROUGE drop alongside improved MESA points the same way, consistent with its authors' reading that structure diverges from references.

### Gaps
- No same-test comparison on long input of 4-7B against under-4B.
- No thinking-mode study at 4-7B on summarization.
- No study of fine-tuning effects on faithfulness for 4-7B on long input. CNNSum measures ROUGE-L only.
