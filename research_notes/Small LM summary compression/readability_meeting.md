# Readability evaluation/optimisation for bullet summaries + concise meeting summarization

Scope note: about 10 searches, nearly all at snippet or abstract level. No full papers were fetched, so the numbers below are as the abstracts report them.

## (a) Measuring readability/scannability beyond pairwise preference

### Takeaway
Fine-grained, decomposed judging scores per sentence or per key fact, not a single holistic preference. FineSurE's conciseness score (the share of summary sentences that align to a key fact) is the most directly usable readability-adjacent metric for bullet lists. Rubric judges also have a position bias, which balanced permutation of the score options reduces. Classic Chinese readability formulas target textbook grading and are a poor fit for bullet notes.

### Cited Findings
- FineSurE (ACL 2024) runs two LLM tasks: fact-checking each summary sentence, and aligning key facts to the source. It reports three scores. Faithfulness is the share of sentences that are correct. Completeness is the share of key facts covered. Conciseness is the share of sentences tied to key facts. It beats NLI-, QA- and LLM-Likert baselines, especially on completeness and conciseness, and Llama3-70B-Inst comes close to proprietary backbones — [arXiv 2407.00908](https://arxiv.org/abs/2407.00908v3); [ACL](https://aclanthology.org/2024.acl-long.51.pdf); code at DISL-Lab/FineSurE.
- Rubric (pointwise) judges show position bias over the ordering of score options. The fix is 10 balanced cyclic orderings (5 forward, 5 reverse) of a 1–5 rubric, averaged. This improved agreement with humans for GPT-4.1, Qwen3-8B/32B and GPT-OSS-120B — [arXiv 2602.02219](https://arxiv.org/abs/2602.02219v1). It was not confirmed whether summarization datasets were included.
- CREAM (2024): a reference-free, comparison-based, Elo-ranked evaluator for meeting summaries. It notes that G-Eval and FineSurE were not validated on long-context dialogue — [arXiv 2409.10883](https://ar5iv.labs.arxiv.org/html/2409.10883).
- Chinese readability work uses lexical, syntactic, semantic and discourse/cohesion features (AlphaReadabilityChinese has 9 indices; one formula for simplified Chinese uses 18 of 22 features). Most of it is calibrated on textbooks or the HSK graded lexicon — [PolyU](https://research.polyu.edu.hk/en/publications/alphareadabilitychinese%E6%B1%89%E8%AF%AD%E6%96%87%E6%9C%AC%E5%8F%AF%E8%AF%BB%E6%80%A7%E5%B7%A5%E5%85%B7%E5%BC%80%E5%8F%91%E4%B8%8E%E5%BA%94%E7%94%A8/); [ROCLING O13-3001](https://preview.aclanthology.org/moar-dois/O13-3001.pdf).
- Scanning: NN/g's 1997 finding (most users scan pages rather than read them) and its 2009 F-pattern eyetracking study, as cited by secondary sources. The claims that bullets beat paragraphs for more than 2 points, and that long items need whitespace, are design guidance, not controlled studies — [UXMatters](https://uxmatters.com/mt/archives/2015/06/scannability-principle-and-practice.php); [UXPin](https://www.uxpin.com/studio/blog/website-design-for-scannability/).

### Inferences
- Pairwise ties are expected when two outputs differ mostly in packaging. Switching to decomposed per-bullet labels gives a continuous signal: aligned to a key fact, redundant with another bullet, or off-topic. FineSurE-style conciseness plus a redundancy rate fits this.
- Readability for skim-reading notes is better proxied by structure features (item length in characters, bullets per heading, duplicate-entity rate) than by Chinese grade-level formulas.
- If a rubric judge is used, permute the order of the score options (or randomize A/B order for pairwise) and average.

### Gaps
- No controlled human study was found on what makes bullet summaries skimmable (item length, grouping, headings). The NN/g original was not retrieved.
- No validated Chinese (zh-TW) summary-readability metric was found.

## (b) Optimising readability with RL/preferences; reward-hacking risks

### Takeaway
Length and conciseness rewards are well known to be hackable. Additive length penalties let the model win by being short. Multiplicative or gated shaping (length counts only when the task reward is met) and learned conciseness reward models are the stated fixes.

### Cited Findings
- Reward-driven length inflation is common in RL. GR³ argues that additive length penalties reward shortening regardless of correctness, and proposes multiplicative rescaling. It reports more than 40% token reduction on math and code — [arXiv 2603.10535](https://arxiv.org/html/2603.10535v1).
- GRPO-LEAD uses a length-dependent accuracy reward plus penalties on wrong answers — [arXiv 2504.09696](https://arxiv.org/html/2504.09696v1).
- A paper that trains a conciseness reward model reports "length collapse" or training collapse when length is scored only from in-batch token counts — [arXiv 2511.09158](https://arxiv.org/pdf/2511.09158).
- A DeepLearning.AI GRPO course demonstrates a capped length penalty for summarization (a 1024-character target, with the penalty capped at −10) in its lesson on reward hacking — [DeepLearning.AI](https://learn.deeplearning.ai/courses/reinforcement-fine-tuning-llms-grpo/lesson/xxwlq/reward-hacking).
- Kirstein et al. (COLING 2025): an LLM identifies meeting-summary errors with high accuracy, and a refinement step improves relevance, informativeness, conciseness and coherence. They release QMSum Mistake (200 annotated summaries) — [arXiv 2407.11919](https://arxiv.org/html/2407.11919v1).

### Inferences
- For a 2B model, gate any conciseness or redundancy reward on coverage. One option is reward = coverage × (1 + λ·conciseness), not coverage − λ·length. This avoids buying brevity with dropped facts.
- A critique-then-refine pass (Kirstein) is a candidate alternative to RL for compression.

### Gaps
- No paper was found that applies RL with readability or structure rewards specifically to meeting bullet summaries.

## (c) Meeting summarization datasets and LLM-era findings

### Takeaway
The useful references are segment-level datasets: MeetingBank (minutes aligned to segments) and VCSum (Chinese, with headlines, segment summaries and an overall summary). LLM-era papers stress refinement and evaluation over new architectures. No dedicated study of the conciseness-versus-coverage trade-off was found.

### Cited Findings
- MeetingBank (ACL 2023): 1,366 US city-council meetings, about 3,579 hours, averaging 2.6 hours and more than 28k tokens. Minutes are split and aligned to segments, giving 6,892 segment-level instances (CC BY-NC-SA 4.0) — [arXiv 2305.17529](https://arxiv.org/abs/2305.17529v1); [Zenodo](https://zenodo.org/records/7983743); [HF](https://huggingface.co/datasets/huuuyeah/meetingbank/blob/main/README.md).
- VCSum (Findings ACL 2023): 239 real Chinese meetings, more than 230 hours. Annotations cover topic segmentation, headlines, segment summaries, an overall summary and salient sentences. It supports segment-based, multi-granularity and retrieve-then-generate summarization (GitHub hahahawu/VCSum) — [ACL](https://aclanthology.org/2023.findings-acl.377); [arXiv 2305.05280](https://ar5iv.labs.arxiv.org/html/2305.05280).
- QMSum (NAACL 2021): 1,808 query–summary pairs over 232 meetings. It proposes locate-then-summarize and finds long meetings remain hard — [arXiv 2104.05938](https://arxiv.org/abs/2104.05938v1).
- ELITR Minuting Corpus (LREC 2022): 113 English and 53 Czech meetings, often with several independently written minutes per meeting. AutoMin 2025 (the third edition) added QA over transcripts and drew only 1 minuting team and 2 QA teams — [ACL LREC](https://aclanthology.org/2022.lrec-1.340); [arXiv 2509.13814](https://arxiv.org/html/2509.13814v1).
- Laskar et al. (EMNLP Industry 2023): closed models beat open ones on business meetings, and LLaMA-2-7B is the practical trade-off — [arXiv 2310.19233](https://arxiv.org/pdf/2310.19233v2).
- Multi-source and personalized meeting summarization (2024) is rated with 5-point LLM Likert scores on informativeness, relevance and factuality — [arXiv 2410.14545](https://arxiv.org/pdf/2410.14545).

### Inferences
- VCSum's headline-plus-segment-summary format is the closest public analogue to zh-TW grouped bullet lists. It is worth using as a structural template and possibly as eval data (the license is non-commercial).
- Multiple-reference minutes (ELITR) show references vary widely. This supports reference-free, key-fact-based coverage over ROUGE.

### Gaps
- AliMeeting/M2MeT summary annotations were not checked; to my knowledge that corpus is ASR/diarization only.
- No 2025–2026 paper on on-device (≤2B) meeting summarization was found within this budget.

## (d) Information-loss evaluation: atomic facts and QA

### Takeaway
Key-fact alignment (FineSurE) is the best-supported cheap option, with open 70B backbones close to proprietary ones. QA-based methods (QAGS) and FActScore-style decomposition are older or costlier, and their reliability on long Chinese dialogue is unverified.

### Cited Findings
- FineSurE beats QA-based (QAGS-type) and NLI baselines on completeness and conciseness — [arXiv 2407.00908](https://arxiv.org/abs/2407.00908v3).
- LLM evaluators are under-validated on long meeting dialogue, which motivated the comparison-based CREAM — [arXiv 2409.10883](https://ar5iv.labs.arxiv.org/html/2409.10883).

### Inferences
- The project's existing key-fact coverage plus local judge matches the FineSurE design. Adding FineSurE's conciseness term would extend it to readability at no extra judging cost.

### Gaps
- No primary sources were fetched for FActScore or QAGS cost and reliability, or for the MeetingBank LLM-judge setup.
