# Data preprocessing, dataset sourcing and long-context training for one-pass meeting summarization (zh-TW + English)

Evidence labels used below. "Local measurement 2026-11-05" means I downloaded the data or ran the tool for these notes, and the method is stated. "Local project note" means the figure comes from the project's memory files (`lfm3-onepass-ft.md`, `lfm3-more-data.md`) and was not re-measured. "Snippet only" means I read a search excerpt, not the paper.

## Which public datasets contain long multi-speaker meetings or analogous transcripts, and which suit zh-TW?

### Takeaway
MeetingBank's full-meeting archive is the only public English corpus I found that spans the target length range (median 19k words, max 82k), and it has ASR text, diarization and word-level times. Its licence is self-contradictory, and that must be resolved before any public weight release. For Chinese, VCSum (MIT in its repo, median 12.7k chars) and AliMeeting4MUG (654 sessions, licence unstated) are the usable additions, but neither has timestamps in the fields I checked (VCSum verified, AliMeeting4MUG not inspected), and both need Traditional conversion. Published human summaries do not fit the ~500-token anchored-prose target, so these corpora should be treated as transcript pools for the teacher.

### Cited Findings

| Dataset | Lang | Size | Length | Reference type | Timing / speakers | Licence as stated | Downloadable today? |
|---|---|---|---|---|---|---|---|
| MeetingBank full archive | en | 1,366 meetings, 3,579 h | Measured: median 19,260 words | Segment-level minutes only | Word-level offsets, diarization | Conflicting, see below | Yes, downloaded from Zenodo and md5 matched |
| MeetingBank HF configs | en | 6,892 segments | 3,800 words avg | ~87-word segment summary | None in the 4 columns | CC BY-NC-SA 4.0 | Yes (viewer/parquet) |
| VCSum | zh (examples are Simplified) | 239 meetings, >230 h | Measured: median 12.7k chars | 232-token overall summary, segment summaries, highlights | Speaker labels, no timestamps | MIT (repo) | Yes, files fetched |
| AliMeeting4MUG | zh | 654 sessions, 15-30 min | Not measured | Extractive key sentences only | Manual speaker labels | Not stated | ModelScope page given, not tested |
| QMSum | en | 232 meetings, 1,808 query pairs | Not stated in text | Query answers plus a general query | Not listed | MIT (repo) | Repo lists data folders, not tested |
| ELITR Minuting | en, cs | 120 en, 59 cs | 7,550 words avg | Minutes | Turns | CC BY-NC-SA 4.0 (LINDAT link, snippet) | Not tested |
| AMI | en | 137 | 6,008 words avg | 297 words | Not checked | CC BY 4.0 | Official page reachable; HF mirror gated |
| ICSI | en | 59 | 13,317 words avg | 489 words | Not checked | Not verified | Not tested |
| MediaSum | en | 463.6k interviews | Not provided | Short overview | Not checked | No licence named; "research purpose only" | Repo has data folder, not tested |
| YTSeg | en | 19,299 video transcripts | Not checked | Chapters, not summaries | Not checked | CC BY-NC-SA 4.0; a smaller CC BY subset exists | HF listing, not downloaded |
| BookSum | en | 12.5k rows on the HF mirror | Not checked | Chapter/book summaries | n/a | BSD-3-Clause tag on mirror | Yes (viewer/parquet) |

Sources and details for the table:
- MeetingBank has 1,366 meetings and 3,579 hours, averaging 2.6 hours and over 28k tokens per transcript, with 6,892 segment-level instances — [Zenodo record](https://zenodo.org/record/7989108).
- Minutes are split into passages and aligned to meeting segments, so the published task is segment summarization, not whole-meeting summarization — [MeetingBank paper](https://arxiv.org/abs/2305.17529).
- The Hugging Face config has one row per segment (5.2k/861/862 train/validation/test) — [HF card](https://huggingface.co/datasets/huuuyeah/meetingbank).
- Preview rows show reference "summaries" that restate the legal text of a resolution, and they show ASR confusions such as "Madam Court" for "Madam Clerk" — [HF preview](https://huggingface.co/datasets/huuuyeah/meetingbank).
- **Licence conflict on MeetingBank:** the Zenodo page says CC BY 4.0 — [Zenodo](https://zenodo.org/record/7989108); the HF card says CC BY-NC-SA 4.0 — [HF card](https://huggingface.co/datasets/huuuyeah/meetingbank); `uploaded/LICENSE.txt` inside the Zenodo zip is headed "Attribution-NonCommercial-NoDerivatives 4.0 International" (local measurement 2026-11-05 of [the archive](https://zenodo.org/record/7989108)).
- **MeetingBank full transcripts, local measurement 2026-11-05** (1,366 JSON files in [the archive](https://zenodo.org/record/7989108), md5 `9c8303b0…` matches the record; counted `nbest[0].words`):
  - Words: min 362, p10 5,632, p25 10,882, median 19,260, p75 33,284, p90 45,711, p99 69,168, max 82,369, mean 23,112.
  - Meetings with ≥11k words: 1,019. With ≥22k: 587. With ≥37k: 278. With ≥56k: 50. With ≥73k: 6.
  - City medians: Seattle 10.8k (327 files), Denver 16.7k (401), King County 16.5k (132), Boston 18.6k (32), Long Beach 31.8k (310), Alameda 38.8k (164). Median distinct speaker labels per file: 9.
- MeetingBank transcripts come from Speechmatics speech-to-text and include word-level alignment, casing, punctuation and diarization — archive `README.md`, [Zenodo](https://zenodo.org/record/7989108). The README describes `offset` units as microseconds, while the sample file shows values consistent with 100-ns ticks (duration 40,619,999,232); check the unit before generating `[m:ss]` anchors (local measurement 2026-11-05).
- `MeetingBank.json` holds 1,250 meeting entries against 1,366 transcript files, so metadata does not cover every transcript (local measurement 2026-11-05 of [the archive](https://zenodo.org/record/7989108)).
- Cross-corpus statistics (words per transcript / per summary): AMI 6,007.7/296.6 (137 docs), ICSI 13,317.3/488.5 (59), MeetingBank segments 3,800.3/87.2 (6,892), VCSum 14,106.9/231.9 (239), ELITR 7,549.9/327.9 (179) — [FREDSum Table 1](https://ar5iv.labs.arxiv.org/html/2312.04843).
- VCSum is built from public Chinese roundtable videos (2017-2022, 10-200 minutes, 1-10 participants), with transcripts from Feishu Minutes ASR that annotators could correct; sampled WER was 8%, against 30% reported for AMI — [VCSum paper](https://ar5iv.labs.arxiv.org/html/2305.05280).
- VCSum's overall summaries are 200-250 words, single-annotated and then checked by a second annotator and an inspector — [VCSum paper](https://ar5iv.labs.arxiv.org/html/2305.05280).
- **VCSum, local measurement 2026-11-05** ([repo](https://github.com/hahahawu/VCSum) `vcsum_data/overall_context.txt`; repo licence API returns MIT; last pushed 2023-07):
  - 239 lines with keys `id, av_num, eos_index, context, speaker`, and no timestamp field.
  - Characters per meeting: min 1,076, p25 8,339, median 12,684, p75 18,859, p90 27,502, max 44,098. 93 meetings have ≥15k chars and 13 have ≥30k.
  - Sampled text is Simplified Chinese, and it has embedded English terms.
- AliMeeting4MUG has 654 Mandarin sessions, 524 with all five tasks and 130 with topic segmentation only. Transcripts are manual, ASR is out of scope, and session-level abstractive summarization is listed as future work — [MUG paper](https://ar5iv.labs.arxiv.org/html/2303.13939). Each meeting is 15-30 minutes with 2-4 participants (snippet only) — [MUG](https://arxiv.org/abs/2303.13939v2). It is hosted at [ModelScope](https://modelscope.cn/datasets/modelscope/Alimeeting4MUG/summary) (from the paper; the page was not opened).
- QMSum has 1,808 query-summary pairs over 232 meetings in Academic, Product and Committee domains under MIT; the general query summarizes a whole meeting — [QMSum repo](https://github.com/Yale-LILY/QMSum).
- ELITR has 120 English and 59 Czech meetings, with 256 English minutes of which 111 are aligned; the record links CC BY-NC-SA 4.0 (snippet only) — [LINDAT](https://lindat.mff.cuni.cz/services/catalog/view/http:__hdl_handle_net_11234_1-4692). AutoMin 2025 used only the English part (snippet only) — [AutoMin findings](https://arxiv.org/pdf/2509.13814).
- AMI and its annotations are CC BY 4.0 — [AMI licence](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml). A knkarthick HF mirror exists but is gated — [HF](https://huggingface.co/datasets/knkarthick/AMI).
- MediaSum has 463.6K NPR and CNN interview transcripts, restricted by its authors to "research purpose only" — [MediaSum repo](https://github.com/zcgzcgzcg1/MediaSum). An HF loader exists but runs arbitrary code, so the viewer refuses it — [ccdv/mediasum](https://huggingface.co/datasets/ccdv/mediasum).
- YTSeg is CC BY-NC-SA 4.0 with a separate CC BY subset of size class 1K-10K — [ytseg](https://huggingface.co/datasets/retkowski/ytseg), [ytseg-cc-by](https://huggingface.co/datasets/retkowski/ytseg-cc-by). Its 19,299 transcripts have been used to study length-controlled summarization — [Retkowski & Waibel](https://arxiv.org/html/2501.00233v2).
- BookSum on the kmfoda mirror has 12.5k rows and a BSD-3-Clause tag — [HF](https://huggingface.co/datasets/kmfoda/booksum). It is narrative text, not dialogue — [same card](https://huggingface.co/datasets/kmfoda/booksum).
- A recent synthetic set of 100k English meeting conversions (22 meeting types, Apache-2.0) exists — [stindardlogic](https://hf.co/datasets/stindardlogic/meeting-summarization-sft-100k). I did not inspect its lengths or quality.
- **TW legislative sources:**
  - A community API (ly.govapi.tw) sources from ppg.ly.gov.tw and data.ly.gov.tw (snippet only) — [Apify listing](https://apify.com/chamarix/taiwan-legislator-monitor).
  - The ly-mcp project exposes gazette and committee meeting-record queries via "API v2" (snippet only) — [lymcp](https://pypi.org/project/lymcp/).
  - g0v's early pipeline converted gazette `.doc` files to text and JSON (snippet only) — [Project TWLY](https://www.github.com/g0v/dev/blob/gh-pages/Project-TWLY.html).
  - Other Legislative Yuan data on data.gov.tw carries 政府資料開放授權條款第1版, but the pages I found were accounting reports, not gazettes — [data.gov.tw example](https://data.gov.tw/dataset/116051).
- **s2twp, local measurement 2026-11-05** (`opencc` 1.4.2 in `~/.venvs/cu13`, config `s2twp`, the same config used by [OpenCC](https://github.com/BYVoid/OpenCC) and the project's `scripts/aishell4_prepare.py`):
  - Damaging conversions on meeting vocabulary: 立法程序→立法程式, 审议程序→審議程式, 这个程序要走完→這個程式要走完, 支持这个法案→支援這個法案, 会议文件→會議檔案, 恋爱对象→戀愛物件, 项目预算→專案預算, 姓范→姓範, 姓于→姓於, 姓后→姓後, 联系→聯絡.
  - Left in mainland form: 质量→質量, 渠道→渠道, 土豆→土豆, 高考→高考.
  - Handled correctly: 头发→頭髮, 干部→幹部, 干净→乾淨, 皇后→皇后, 视频会议→視訊會議, 短信→簡訊.
  - 台湾→臺灣 instead of 台灣. A fork PR also reports this and proposes a fix — [frankslin/OpenCC PR 8](https://worker-github.zxx930427.workers.dev/frankslin/OpenCC/pull/8).
- **The corruption is already in the local training pool (local measurement 2026-11-05 of `data/aishell4/transcripts`, 149 files):** raw counts are 專案 468, 支援 111, 程式 28, 檔案 28, 物件 24. Examples include "嚴格的按照程式", "他的法律是程式", "支援國貨" and "政策支援". Many other hits are legitimate (程式設計 in particular); I did not measure the false-positive share. Mainland erhua also survives conversion ("這邊兒", "軟體兒").
- OpenCC phrase conversion depends on segmentation, and its CLI has `--segmentation` and `--inspect` diagnostics (snippet only) — [OpenCC README](https://cdn.jsdelivr.net/gh/byvoid/opencc@master/README.md).

### Inferences
- **English priority:** use MeetingBank's full transcripts through the Qwen teacher, not its segment summaries. About 1,019 meetings have ≥11k words. Assuming roughly 1.2-1.4 tokens per word (paper mean 28k tokens versus my mean 23.1k words gives about 1.2), that is about the 15k-token floor, and the 82k-word maximum is about the 98k-token ceiling. Check this with the LFM3 tokenizer.
- **Sample by city.** Medians differ 3.6x, so city is the natural stratification variable. A held-out city (Boston, n=32) would make a cleaner English dev set than random meetings, because recurring councillors and agenda language leak across same-city splits.
- **Licence decision needed from the user:** the project publishes weights publicly. An NC-ND reading would be a problem for distributing derived work; whether teacher-summarized targets and trained weights count as derivatives is a legal question that I cannot settle. Contacting the MeetingBank authors is the cheap fix. If the strictest reading holds, CC BY AMI and MIT QMSum are clean but too short or small for long-context exposure.
- **VCSum's value is mid-length conversational variety.** Most of it falls under or near the 15k floor, depending on chars per token. It has no timestamps, so `[m:ss]` anchors cannot be generated from text alone. Options are re-running ASR on the source videos via `av_num` (rights unverified) or inventing times from character offsets, which I would reject because it teaches false anchors. Without real times, rows would have to be excluded from anchor learning.
- **AliMeeting4MUG at local AliMeeting density (616 tok/min, local project note) implies about 9-18k tokens per session.** That is useful bulk but only partly long. Check overlap with the local AliMeeting 237 before counting it as new. Its manual transcripts would also shift distribution away from ASR text (see the ASR question).
- **The s2twp damage is probably invisible to the current pipeline.** The teacher reads the corrupted text, and the judge compares against the same corrupted text, so 程式-for-程序 would look "supported". The most consequential case is 支持→支援, which alters stance wording, and 程序→程式, which is core to legislative vocabulary. Suggested preprocessing:
  - Use s2twp with a protected-phrase list applied first (程序, 支持, 文件, 项目, 对象, surnames), or s2tw plus a curated Taiwan phrase table.
  - Re-convert AISHELL-4 and VCSum from source rather than patching the output.
  - Review with `--inspect` on a sample.

### Gaps
- LongSumm, CSDS, MSAMSum and other short Chinese dialogue sets were not checked; they did not appear in my searches and I have no verified figures for them.
- ICSI's licence, QMSum's and AMI's timestamps, and whether AliMeeting4MUG overlaps the local AliMeeting set are unverified.
- ModelScope licence terms for AliMeeting4MUG were not read. The paper does not state one.
- I found no verified Traditional Chinese long-meeting corpus with abstractive references. The gazette's licence, API availability, verbatim quality and alignment with IVOD video timing are all unconfirmed.
- Untested leads with no verification in this research: US and UK public-record hearing transcripts as permissively licensed long English text.
- The VCSum source-video rights are unknown. MIT on the repo does not settle rights in the underlying videos.

## How much long-context exposure is needed? Do short windows or curricula generalize to long inputs?

### Takeaway
There is no direct evidence on length curricula for summarization; I found none. The closest evidence is ProLong, where short SFT sufficed only after heavy long-context pre-training, which is a different situation from a 1.7B model given a small SFT budget. Local data so far points to adding long rows not helping, but it is weak and confounded, so this needs a length-stratified experiment rather than an assumption.

### Cited Findings
- ProLong's takeaways: mix long data (code, books) with high-quality short data; train beyond evaluation length; SFT on short-context instruction data is sufficient, and long synthetic instruction data does not help "in our setting" — [Gao et al.](https://arxiv.org/abs/2410.02660), accepted to ACL 2025.
- ProLong Table 8 (percentage synthetic long data at 0/1/3/10/50%): average score 55.7/54.1/53.5/53.9/43.3; Summ. column 42.1/41.5/39.5/39.4/33.3 — [Gao et al.](https://arxiv.org/abs/2410.02660).
- The authors offer two explanations for the disagreement with earlier work: earlier models may have had too little long-context training, and a much larger short instruction set might itself need synthetic long data to avoid degrading on long tasks — [Gao et al.](https://arxiv.org/abs/2410.02660).
- ProLong's base received 20B tokens at 64K and 20B at 512K before SFT, and it used about 5% as many long-context training tokens as Llama-3.1-8B-Instruct — [Gao et al.](https://arxiv.org/abs/2410.02660).
- Training at 512K improved performance when evaluating at 64K, compared with continuing at 64K — [Gao et al.](https://arxiv.org/abs/2410.02660).
- RoPE base change improves long-context performance (10^5 to 8×10^6 for 64K, 1.28×10^8 for 512K), though training-free position extrapolation hurt short-context performance on Llama-3-8B — [Gao et al.](https://arxiv.org/abs/2410.02660).
- NExtLong (HELMET average at 128K on Llama-3-8B): random concatenation 52.85, KNN 50.97, Quest 55.25, hard-negative extension 62.58. RoPE base was raised to 2×10^8, and about 32k synthesized 128K samples were used — [NExtLong](https://arxiv.org/html/2501.12766v2). It reports no summarization results — [same paper](https://arxiv.org/html/2501.12766v2).
- Segmented execution (TBPTT): carries a fixed KV tail of 512 across 4,096-token segments, and truncation gives the exact gradient of a truncated objective. Training context was only 8K for K=1, with evaluation to 80K — [arXiv 2605.11744](https://arxiv.org/html/2605.11744).
- Its "Misaligned" ablation, full-context training then segmented evaluation, scored LongBench-E 11.91 versus 24.17 aligned. On LongBench-E summarization it scored 12.10 versus 3.09-4.60 at 32K, but 8.70 versus vanilla 11.35 at 80K — [arXiv 2605.11744](https://arxiv.org/html/2605.11744).
- Local project note (12-session selection, Haiku judge, contradicted %, ms/ali/ivod; n=4 per domain):
  - p500a, 154 rows at ≤32k: 48/36/41.
  - p500b, 324 rows with AISHELL-4 and meetings to 98k: 49/55/79.
  - Zero-shot QAD: 33/35/29, though 39-90% uncited.
  - In the same note, the later 500F round reached 31/40/26 with 478 rows, attributed to a better teacher prompt rather than to length exposure.

### Inferences
- ProLong's "short SFT suffices" should **not** be read as "skip long meetings". It rests on a base trained for 40B tokens on long data, and LFM3's own long-context training is unverified. It also conflicts with the user's rule and with the deployment need to attribute late-meeting content. It does justify keeping many shorter rows in the mix rather than making every row long.
- p500a→p500b does not isolate length, because it added a new domain (AISHELL-4) and long rows simultaneously. A clean experiment on fixed teacher targets:
  - Arm A: all lengths, natural frequency.
  - Arm B: short-then-long curriculum on the same rows.
  - Arm C: oversampled ≥32k.
  - Report contradiction and coverage per input-length bucket (≤15k, 15-32k, 32-64k, 64-98k) with position-in-meeting of cited anchors. Per-bucket reporting, already planned locally, is the only way to tell whether long inputs generalize.
- A cheap "late-content" diagnostic: the share of anchors in each meeting decile. A student that underweights the last third would show a problem here even if contradiction looks fine. This is my suggestion, not a published metric.
- A segmented-execution recipe is a poor fit for the one-pass goal. The paper's own misaligned result warns that a training regime and a different inference regime can diverge sharply, in its case segmented evaluation of a full-context model. Reversing the direction (windowed gradients, full-context llama.cpp inference) is untested. The local memory-efficient attention already trains to 98k, so there is little reason to accept this risk.
- If LFM3 uses RoPE-like positions, a RoPE-base change is the one known position intervention, but it would also change inference and needs support in the llama.cpp fork. I did not verify LFM3's position scheme.

### Gaps
- No study found on length curriculum, length bucketing or truncated-BPTT analogues for summarization, in any language.
- No study found of how meeting-summary quality varies with transcript length; the Göttingen evaluation papers surfaced, but the excerpts do not treat length as a variable — [Kirstein et al.](https://arxiv.org/html/2411.18444v1).
- All cited long-context numbers come from 7-8B models, not ~1.7B. Effect sizes may not transfer.

## How do you force a fixed output length regardless of input length?

### Takeaway
Tested, training-time methods can reach near-exact length, but they need inference-time machinery (an injected counter or an added embedding), and none of them tests invariance to input lengths of 15k-98k tokens. The cheapest route for ~500 tokens is to keep targets in a tight length band and express the budget in units models follow well (sentences, or words), then verify per input-length bucket.

### Cited Findings
- **DcLM (ACL Findings 2026):** markers `<L | l | L-l>` are placed in context with a decaying insertion schedule and masked from the loss, and an external counter injects them at inference — [Chen et al.](https://aclanthology.org/2026.findings-acl.1158.pdf).
- DcLM results on LLaMA-3.2-3B (MAE base / plain SFT / DcLM) — [Table 1](https://aclanthology.org/2026.findings-acl.1158.pdf):
  - CNN/DM: 4.40 / 3.32 / 0.43.
  - XSum: 6.07 / 1.77 / 0.23.
  - HANNA: 88.5 / 59.0 / 2.57.
  - LongBench: 932 / 948 / 235 (targets up to 6,000 words).
  - Text-quality scores are comparable, though lower than base on CNN/DM (4.671 vs 4.432).
- DcLM ablation on HANNA: inference-only markers LD 0.104 (Hit@5 0.218); training without loss mask LD 2.454 and quality 3.146; full method LD 0.003 — [Table 2](https://aclanthology.org/2026.findings-acl.1158.pdf).
- **Length-difference positional encoding (LDPE/ORPE):** adds a scaled reverse-position sinusoid to token embeddings, reporting mean token error under 3 — [Butcher et al.](https://arxiv.org/abs/2412.11937). The same paper's "Max New Tokens++" offers upper-bound control instead of an exact target, and it criticizes EOS suppression as coarse and potentially unnatural — [same paper](https://arxiv.org/abs/2412.11937).
- **Retkowski & Waibel, zero-shot on Llama-3-8B, YTSeg and CNN/DM** — [paper](https://arxiv.org/html/2501.00233v2):
  - Compliance by target: 50 words 79.7%, 100 words 84.0%, 150 words 55.6%, 200 words 26.8%. The main model under-generates above about 125 words.
  - Structural units are near-perfect: sentences about 96-99%, bullet points about 99%.
  - Character and token targets are poor: 150 characters 7.0%, 50 tokens 0.8%. Converting them to word targets raised these to 52.1% and 51.8%.
  - Sample filtering with 8 samples reached 74.2% at 200 words. Five automated revisions reached 92.8%.
  - Quality held: AlpacaEval win rates were about 50% against baseline, and 61.9% for length approximation.
- Other published routes (snippet only): Plan-and-Write prompt planning across seven LLMs — [arXiv 2511.01807](https://arxiv.org/html/2511.01807v1); CAPEL countdown prompt suffix — [arXiv 2508.13805](https://arxiv.org/pdf/2508.13805v1); RL with length rewards — [Jie et al.](https://arxiv.org/pdf/2308.12030v1).
- Local project note: Qwen targets for ~500 tokens have medians of 438-487 tokens with a maximum of 774. Bolt-74B failed to respect length, while Gemma-4-31B respected it (650-990 tokens at the 1k-style prompt).

### Inferences
- With a fixed target, SFT learns length as a distribution rather than a variable, so **target-band filtering is the primary lever**. Reject teacher samples outside about 400-600 tokens during k-sample selection, and check independently that target length has near-zero correlation with input length in the kept rows; otherwise the student can learn "longer meeting → longer summary". This costs nothing at inference. The evidence is indirect (plain SFT reduced MAE in DcLM for CNN/DM and XSum, but not on LongBench).
- **Prompt in sentences.** "N sentences" is the best-followed unit in Retkowski & Waibel and fits the existing 500F design of one fact plus one anchor per sentence. Character or token budgets in Chinese are the weakest choice given these English results; I found no Chinese measurement.
- DcLM is practical only if the fork's inference loop can inject counter markers. It suits a 1.7B model on a phone since injection is cheap, but it is worth trying only if the band filter fails, and "words" need a Chinese definition (characters are likely). LDPE requires an embedding change in both training and the llama.cpp fork, making it the least attractive.
- Truncating targets is not supported by any study I found, and it would teach endings without conclusions. Rejection is preferable.
- Generating multiple samples at inference on an A53 is ruled out by decode time (4 tok/s, local project note), so sample filtering and revisions belong to teacher-side selection only.

### Gaps
- No method I found was evaluated for invariance across input lengths at 15k-98k tokens. Tests used news, stories and short YTSeg targets.
- No Chinese or zh-TW measurement of length adherence was found.
- Butcher et al.'s results tables were not read beyond the abstract and method pages. Hansel, RULER and PositionID appear only as secondary mentions in DcLM.

## Target selection and augmentation: what has measured benefit, and how do you avoid a gap between chosen targets and hard meetings?

### Takeaway
Filtering targets for faithfulness has real but modest published support, with a documented loss of data diversity. Name-swap augmentation alone is nearly useless in its one direct test. Stitching has no summarization evidence. To avoid the distribution gap, select per meeting (best of k, then more samples) rather than discarding hard meetings, and track kept rates by domain and length.

### Cited Findings
- **Entity-precision filtering (Nan et al.):** the model's source precision improved from 93.9 to 98.2 on XSUM, 97.2 to 98.1 on Newsroom, and 99.5 to 99.9 on CNNDM; ROUGE moved at most 0.3 — [Nan et al.](https://ar5iv.labs.arxiv.org/html/2102.09130). Data retained: XSUM about 66.4%, Newsroom about 92.8%, CNNDM about 99.9% — [same paper](https://ar5iv.labs.arxiv.org/html/2102.09130).
- A later paper notes that filtering reduces training size and target diversity, its filtered XSUM model using 24.6% of the original data (snippet only) — [CaPE](https://ar5iv.labs.arxiv.org/html/2110.07166).
- **Multi-candidate ranking (SCURank, April 2026):** with distilled BART on small sets, it gains ROUGE-1 of +1.0 to +1.3 over GPTRank; XSum and CNN/DM BASE were significant, CNN/DM LLMs-9 not significant. Direct LLM-based ranking was unstable under shuffling. Test sets were 53-54 articles — [SCURank](https://arxiv.org/html/2604.19185v1).
- Using nine LLMs' summaries made outputs more abstractive (density 10.34→6.73) — [SCURank](https://arxiv.org/html/2604.19185v1).
- Second-stage rerankers such as SummaReranker report ROUGE gains on news and Reddit (snippet only) — [SummaReranker](https://arxiv.org/abs/2203.06569v1). Beam-style candidates are redundant, and plan-guided candidates are proposed instead (snippet only) — [Adams et al.](https://arxiv.org/abs/2305.17779).
- **Speaker names (Jia et al.), SAMSum, in-distribution names:** BertScore / D-BertS: Vanilla 74.90 / 2.49; name-swap Aug 74.95 / 2.57; Ins (Aug plus consistency losses) 75.48 / 1.71 — [Jia et al.](https://ar5iv.labs.arxiv.org/html/2305.13833). SAMSum dialogues are short, and Ins's cross-attention loss is built for encoder-decoder models — [same paper](https://ar5iv.labs.arxiv.org/html/2305.13833).
- **Concatenation** for long-context pre-training is weak unless documents are chosen deliberately (HELMET: random 52.85, Quest 55.25, NExtLong 62.58) — [NExtLong](https://arxiv.org/html/2501.12766v2). Those are pre-training next-token losses, and the paper reports no summarization results — [same paper](https://arxiv.org/html/2501.12766v2).
- Local project notes:
  - Haiku selection at maxbad 0.20 kept 154 of 448 sessions (164 too contradicted, 100 over 32k).
  - The 500F teacher prompt cut contradiction from 19/43/24 to 7/15/11% (MS-dev/ali20/q12), producing 478 rows with kept mean 7.7%, and student dev 31/40/26%.
  - A string verifier scored AUC 0.62 against the judge, and binding errors (張冠李戴) dominate.
  - Epoch counts beyond 1-2 do not help.

### Inferences
- The local data suggest prompt quality moved results more than row count or filtering threshold: 500F cut student contradiction, while earlier additional rows did not. Teacher-side prompt iteration likely has better return than more aggressive rejection.
- **Avoiding the distribution gap (my reasoning, no direct study found):**
  1. Select within each meeting (argmin of contradiction over k) rather than applying a global threshold that drops whole meetings.
  2. If the best of k fails, escalate k or teacher prompt for that meeting rather than dropping it, consistent with the user's rule on long meetings.
  3. Log kept rate and mean residual contradiction per domain and length bucket. A kept set dominated by easy short meetings is the failure signature.
  4. Reweight remaining hard or long rows.
  5. Normalize the selection score per sentence so short targets are not favoured, and apply the length band at the same step.
- **Sentence-level repair** (drop or regenerate only the contradicted sentences) could keep hard meetings while lowering target error, though it risks the length band and needs testing.
- For binding errors, plain name swapping in the transcript would not teach attribution, per Jia et al. The more relevant idea is paired consistency: same transcript with permuted speaker labels, with targets permuted accordingly. Since local transcripts use S1/S2-style labels (observed in AISHELL-4), permutation is mechanically easy and label-preserving, but this is untested. Masking numbers has no evidence that I found.
- **Stitching:** low priority. A stitched meeting has no real continuity, needs a teacher pass on it, and the ProLong result warns that small shares of synthetic long SFT data can hurt. If tried, stitching same-domain sessions is closer to the better-performing retrieved-document setups than random concatenation, and it should be a separate arm evaluated only on real long meetings. MeetingBank and IVOD provide real long data anyway, so stitching should not be needed.
- Ensembling teacher outputs into one target has no support in what I found. Merged text could also break anchor correctness. Selection is safer.

### Gaps
- No published study found on selection bias from teacher-judged rejection sampling on hard examples.
- No measured benefit found for synthetic long meetings in summarization, nor for speaker permutation or number masking in meeting summarization.
- Filtering evidence is from news. Meeting-specific figures were not found.

## ASR noise and multilingual training

### Takeaway
Train on real ASR text, not clean text. The strongest available evidence (a small medical study) shows clean-only fine-tuning is unreliable, moderate noisy augmentation helps, and LLM denoising before summarizing usually hurts, which fits the user's no-correction rule. For languages, joint training has supportive but indirect evidence; a zh-dominant mix with zh-TW regression gates is the defensible starting point. No study directly measures zh/en share for a small LLM.

### Cited Findings
- **MEDSAGE (AAAI 2025), 57 Primock57 dialogues, DSE F1** — [paper](https://arxiv.org/html/2408.14418v3):
  - Zero-shot on ground truth versus ASR: Llama-3-8B 22.11 vs 21.42 at Whisper-large (25% WER, -3%), 19.86 at Whisper-tiny (44%, -10%), 16.99 at Wav2vec2 (45%, -23%). Mistral-7B: -2%, -11%, -30%.
  - Results on the ASR test set, against zero-shot: LLM denoising -23.0%, -14.0%, -10.9%; fine-tuning on clean text +2.6%, -19.3%, -0.4%; synthetic noisy 1x +5.2%, +15.0%, +7.2%; 2x +14.8%, +16.4%, +5.5%; 3x +13.1%, +6.5%, -1.6%.
  - The sole denoising gain in its Table 1 was Mistral on Wav2vec2 (17.06→20.62).
  - Heuristic corruption is argued not to mimic ASR errors, so errors were LLM-generated.
- A 2024 study injected learned ASR-like errors at WER bands under 10% up to 30-40% and measured decline, on MMLU rather than summarization (snippet only) — [arXiv 2404.09754](https://arxiv.org/pdf/2404.09754). A spoken-language paper argues for ASR-plausible noise injection over correction (snippet only) — [arXiv 2410.15609](https://arxiv.org/pdf/2410.15609v1).
- ASR errors affected user satisfaction in a 2009 AMI extrinsic study, though users adapted — [Murray et al.](https://www.cstr.ed.ac.uk/downloads/publications/2009/murray-acm09.pdf). A Whisper-based summarizer reported most ASR errors on named entities (snippet only) — [Minuteman](https://arxiv.org/pdf/2309.05272).
- Corpus noise levels differ: VCSum about 8% WER with annotator fixes, AMI about 30% as reported by VCSum — [VCSum](https://ar5iv.labs.arxiv.org/html/2305.05280). AliMeeting4MUG is manual — [MUG](https://ar5iv.labs.arxiv.org/html/2303.13939). MeetingBank is raw Speechmatics ASR — archive README, [Zenodo](https://zenodo.org/record/7989108).
- **Language balance:**
  - In cloned-language experiments, a dominant language improved the less frequent one, and with enough scale 90/10 beat 50/50 on both. Evidence for real languages is suggestive, not conclusive — [Schäfer et al.](https://arxiv.org/abs/2404.07982).
  - Mixed-lingual pretraining on English-Chinese cross-lingual summarization gained 3.27 ROUGE-1 in zh→en and 1.15-1.28 in the other figures quoted, with larger gains on smaller data subsets (1K, 10K) — [Mixed-lingual pre-training](https://arxiv.org/pdf/2010.08892). That is an older encoder-decoder cross-lingual setup.
  - mT5 multilingual transfer beat per-language fine-tuning for less-resourced languages (snippet only) — [arXiv 2512.24410](https://arxiv.org/html/2512.24410v1).
  - Fine-tuning with monolingual data can reduce the ability to generate in other languages (snippet only) — [arXiv 2403.13240](https://arxiv.org/pdf/2403.13240.pdf).

### Inferences
- Use raw ASR for IVOD, MoneyShow and MeetingBank, as they are. No injection is needed where natural ASR is available. Noise augmentation matters mainly for manual transcripts (AliMeeting4MUG, part of VCSum). There, MEDSAGE's non-monotonic 1x-3x result suggests caution about the noisy share, and its finding on heuristic corruption argues against naive character swaps. An option for Chinese is to pass audio through the deployment ASR rather than simulate errors, where audio exists. Pure text corpora remain clean; keep them a minority or measure the gap.
- Student evaluation on ASR text only, stratified by ASR quality where known, is consistent with the [no-correction rule] in local notes. Do not use correction during training for targets either: the teacher reads the same noisy text the student will read. A consequence is that the judge cannot detect teacher errors caused by ASR errors, which local notes already say to handle in evaluation.
- **Language mix starting point (my judgement):** by rows, zh-TW dominant at about 80-90%, English 10-20%. Then compare zh-only, 90/10 and 70/30 arms with zh-TW contradiction as the gate; adopt English only if zh-TW does not regress beyond the noise band (the project's quant notes give ±8 pts on Ali-20 and ±2 on IVOD-38). English needs its own dev domain per the project's validate-on-all-domains rule, for example held-out MeetingBank Boston. Prompt language should equal transcript language, and output-language drift should be checked explicitly.
- Teacher quality on English is unmeasured: the 500F prompt is Chinese. Port and screen it on a small sample with the same judge before generating large volumes.

### Gaps
- No published comparison found of training on ASR versus manual transcripts for meeting summarization in particular. MEDSAGE is medical, small and uses synthetic training dialogues.
- No Chinese ASR-noise study found, including homophone errors, and no zh-TW figure.
- No direct measurement found of zh/en share in fine-tuning a ~2B LLM for summarization.

## Compute-budget implications: input length, training memory and mixed lengths

### Takeaway
Long rows cost attention and time out of proportion to supervised tokens, since each row still has only ~500 target tokens. The public guidance on batching is thin; a token-budgeted sampler with at-least-once coverage of every long meeting per epoch is my recommendation. Local memory-efficient attention already removes the hard ceiling up to 98k, so the constraint is now wall-clock time.

### Cited Findings
- Local project note: `distill/memeff_attn.py` (flex sliding, chunked MLP, bucket 4096) fits 98k tokens on 32 GB, while a 143k row was excluded. SFT of 478 rows took 38 minutes for 2 epochs. IVOD's median is 47k tokens, and building rows at 65,536 context gave 244 rows versus 154 at 32k.
- ProLong sorts minibatches by the sum of squared document lengths to balance GPUs, without changing gradients or loss, and reports diminishing efficiency with more GPUs — [Gao et al.](https://arxiv.org/abs/2410.02660). It uses a 4M-token batch size — [same paper](https://arxiv.org/abs/2410.02660). NExtLong used the same 4M-token batch for 128K samples — [NExtLong](https://arxiv.org/html/2501.12766v2).
- Segmented execution reports inference prefill memory of 18.56 GB vs 23.61 GB at 16K and 19.06 GB vs 34.67 GB at 32K against full context, and about 6x lower peak at 128K, but no measured training-memory savings — [arXiv 2605.11744](https://arxiv.org/html/2605.11744).
- Long-context pre-training results are all token-budgeted at billions of tokens (ProLong 40B, NExtLong about 4B) — [Gao et al.](https://arxiv.org/abs/2410.02660), [NExtLong](https://arxiv.org/html/2501.12766v2). Those budgets are far beyond an SFT of a few hundred rows.
- Inference is capacity-limited on A53: prefill 12.3 tok/s, decode 4.0 tok/s, 2.24 GB at 18.3k tokens (local project note), which is a separate constraint from training memory.

### Inferences
- A 98k row costs about 6.5x a 15k row in forward tokens (more with any superlinear attention term) for the same ~500 supervised tokens. A natural-frequency MeetingBank add-on would be sizable: its mean of 23.1k words is roughly 28k tokens per meeting, so 300 rows are about 8.4M input tokens per epoch, compared with whatever the current run uses. Estimate epoch time from this before generating teacher targets.
- **Mixed-length recipe (my proposal):**
  1. Batch size 1 with gradient accumulation by row count, which avoids padding and keeps memory equal to the current recipe.
  2. A length-stratified sampler that sees every ≥64k row once per epoch, because rule and generalization both require it, with extra short and mid rows drawn to fill the budget.
  3. Normalize loss per target token, not per input token, so long rows do not dominate through accumulation.
  4. Keep at least some rows beyond the production-length ceiling only if memory permits, because of ProLong's train-beyond-eval result, which is unverified at this scale.
- Keep validating on full-length meetings, because a per-bucket score is the only signal that long-context training is paying its time cost.
- Since 1-2 epochs already saturate locally, more sessions probably buy more than more epochs: more distinct long meetings per unit compute. Two GPUs can run parallel arms per the project's GPU note.

### Gaps
- No published memory or runtime curves found for SFT of ~2B models at 15k-98k tokens. The local recipe appears to be the best data available.
- No published comparison found of length-bucketed versus shuffled batching for long-input summarization.
- LFM3's actual positional mechanism and any training-time context limit were not verified here.
