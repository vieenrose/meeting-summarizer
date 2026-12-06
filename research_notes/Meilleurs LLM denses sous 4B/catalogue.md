# Catalogue: dense open-weight LLMs under 4B for one-pass long-meeting summarization (as of 2026-11-06)

Evidence rules used here:
- Architecture, parameter counts and dates come from each repo's `config.json` and the Hub API, read on 2026-11-06.
- "Created" is the Hub repo creation date, not always the announced release date.
- Parameters are the Hub safetensors total, which can include vision or audio towers.
- "KV@100k" is my own calculation, not a published figure (method in Question 2).
- Project measurements come from the local memory files in `/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/`. They are not primary public sources and are labelled as such.

## Which recent families qualify (dense, under 4B, no MoE; loop architectures flagged)?

### Takeaway
Ten plain-attention or hybrid dense models with Chinese support are real candidates. Those with a low KV cost at 100k tokens and a stated context above 100k are LFM3-1.7B, Spark-X2.6-1.7B, Qwen3.5-2B and 0.8B, and LFM2.5-2.6B and 1.2B. Gemma 4 E2B/E4B also have low KV cost, but they pass the 4B limit only on their mobile text-graph count. No model card states zh-TW capability for summarization.

### Cited Findings

**Main table: candidates**

Sources are linked once per row in the Sources column. Phone figures come from the LiteRT cards, at 1,024-token prefill and 256-token decode. "Runs" means the longest context published as actually run. It does not mean a run at 100k.

| Model | Params (Hub) | Created | Licence | Stated ctx | What is shown running | zh / en | Thinking toggle | GGUF / LiteRT | Measured phone figures | KV@100k (calc, fp16) | Sources |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM3-1.7B | 1.729B | 2026-10-23 (blog 10-27) | LFM Open v1.0 | 256K | LiteRT 2k/4k; llama.cpp at 32K on edge devices; 128K/256K vLLM bf16 benchmarks only | Chinese listed, en | Yes, on by default; `enable_thinking=False` "can be inconsistent" | Official GGUF / community LiteRT | Galaxy S26, int4, 4k: GPU 1,160 prefill, 29.9 decode, 896-912 MB; CPU 275, 28.2, 2,640-2,678 MB. Pixel 8a, 4k: GPU 266, 15.1, 1,173-1,181 MB; CPU 91, 12.4, 2,265-2,268 MB | 1.23 GB (card: 1.6 GB at 128K) | [card](https://huggingface.co/LiquidAI/LFM3-1.7B), [blog](https://www.liquid.ai/blog/lfm3), [LiteRT](https://huggingface.co/litert-community/LFM3-1.7B-LiteRT), [GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) |
| Spark-X2.6-1.7B | 1.708B | 2026-10-19 | Apache-2.0 | Config 1,048,576; card's server example uses that value | LiteRT files with a 4k-class cache; 1M is only a config and serving setting here | zh, en tags | Yes: `reasoning_effort` levels, thinking off renders a no-think prompt | Official GGUF / community LiteRT | S26: int4-mlp GPU 305, 27.4; int8 CPU 242, 13.8. Pixel 8a: int8 GPU 145, 10.0. Peak memory not extracted | 1.43 GB | [card](https://huggingface.co/XHToken/Spark-X2.6-1.7B), [LiteRT](https://huggingface.co/litert-community/Spark-X2.6-1.7B), [GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF) |
| Qwen3.5-2B | 2.274B (includes vision) | 2026-02-28 | Apache-2.0 | 262,144 | No small-context phone data found | Not checked in card detail; C-Eval reported, en | Yes; card warns of more thinking loops than other Qwen3.5 models | Community GGUF expected but not confirmed for this size; no LiteRT found | No public phone figures found | 1.23 GB, plus linear-attention state not counted | [card](https://huggingface.co/Qwen/Qwen3.5-2B) |
| Qwen3.5-0.8B | 0.873B (includes vision) | 2026-02-28 | Apache-2.0 | 262,144 | Not checked | Not checked in card detail | Yes | Not checked | Not found | 1.23 GB, plus linear state | [card](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| LFM2.5-2.6B | 2.697B | 2026-07-28 | LFM (other) | 131,072 | Card: 128K context window; under 2.5 GB on laptop-class CPUs | Chinese listed, en | Card says it always thinks | Official GGUF not checked / [LFM2-2.6B LiteRT](https://huggingface.co/litert-community/LFM2-2.6B) is the older LFM2 version | LFM2-2.6B, not 2.5: S26 int8 GPU 1,122, 20.4, 784 MB; int8 CPU 323, 17.1, 4,158 MB | 1.64 GB | [card](https://huggingface.co/LiquidAI/LFM2.5-2.6B) |
| Gemma 4 E2B | 5.12B full repo; 2.336B [mobile text repo](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers) | 2026-03-02 | Apache-2.0 | 128K; LiteRT "up to 32k" | LiteRT benchmarks at 2,048 | Multilingual, 140+ pre-trained; no zh-TW claim; en | Yes | Official QAT GGUF exists for E4B; [LiteRT official](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) | S26 Ultra at 2k: CPU 557, 46.9, 1,733 MB; GPU 3,808, 52.1, 676 MB CPU memory | 0.72 GB | [card](https://huggingface.co/google/gemma-4-E2B-it) |
| Gemma 4 E4B | 8.00B full repo; 3.375B [mobile text repo](https://huggingface.co/google/gemma-4-E4B-it-qat-mobile-transformers) | 2026-03-02 | Apache-2.0 | 128K; LiteRT "up to 32k" | LiteRT benchmarks at 2,048 | As E2B | Yes | [GGUF](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) / [LiteRT](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm) | S26 Ultra at 2k: CPU 195, 17.7, 3,283 MB; GPU 1,293, 22.1, 710 MB CPU memory | 1.43 GB | [card](https://huggingface.co/google/gemma-4-E4B-it) |
| MiniCPM5-2B | 2.517B | 2026-09-06 | Apache-2.0 | 131,072 | Long Context benchmarks on card | zh and en expected from vendor; language tags not read in detail | Yes, `enable_thinking` | [Official GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF); no LiteRT found | Not found | 4.3 GB (Liquid: 5.6 GB at 128K) | [card](https://huggingface.co/openbmb/MiniCPM5-2B) |
| MiniCPM5-1B | 1.081B | 2026-05-21 | Apache-2.0 | 131,072 | Not checked | As above | Yes, documented think and no-think | Not checked | Not found | 2.46 GB | [card](https://huggingface.co/openbmb/MiniCPM5-1B) |
| G9v3-3B | 2.989B | 2026-07-21 | Apache-2.0 | 131,072; 4,096 in LiteRT files | LiteRT 4k | en, zh | Yes, `enable_thinking` | Community GGUF / community LiteRT | S26 at 4,096 cache: int4 GPU 403, 18.5, 1,182 MB; int8 CPU 134, 11.8, 4,095 MB. Pixel 8a: int4 GPU 125, 9.0, 1,639 MB | 5.3 GB | [card](https://huggingface.co/AI9Stars/G9v3-3B), [LiteRT](https://huggingface.co/litert-community/G9v3-3B) |
| Hunyuan-1.8B-Instruct | 1.791B | 2025-07-30 | Hub metadata empty; [secondary report](https://www.notebookcheck.net/Tencent-unveils-four-compact-open-source-Hunyuan-models-with-0-5B-1-8B-4B-and-7B-parameters.1078162.0.html) of Apache-2.0 not verified at source | 256K | Long-context benchmarks on card | Chinese reported, en | Yes, `enable_thinking=False`, `/no_think` | Community GGUF only found | Not found | 6.6 GB | [card](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct) |

**Secondary table: under 4B but weak on 100k, licence or language**

| Model | Params | Created | Limit that matters | Source |
|---|---|---|---|---|
| Granite 4.2 3B | 3.660B | 2026-08-07 | Apache-2.0. Natively 128K, "long-context extension to 512K". Chinese tested. Thinking modes include low effort. All 40 layers are full attention, so KV@100k is 8.2 GB. Official GGUF | [card](https://huggingface.co/ibm-granite/granite-4.2-3b) |
| Granite 4.1 3B / 4.0 Micro | 3.403B | 2026-04-06 / 2025-09-16 | 128K, all full attention. Micro on S26: int8 GPU 225.8, 14.8, 969 MB; int4 GPU 232.7, 20.8, 1,382 MB; int8 CPU 88.1, 8.4, 5,649 MB. Pixel 8a: int4 GPU 91.5, 7.0, 2,210 MB | [4.1](https://huggingface.co/ibm-granite/granite-4.1-3b), [Micro LiteRT](https://huggingface.co/litert-community/granite-4.0-micro) |
| Granite 4.0 Nano 1B | 1.632B | 2025-10-07 | 128K; 40 full-attention layers, about 8.2 GB. Chinese listed. Project: 350M variant unusable | [card](https://huggingface.co/ibm-granite/granite-4.0-1b) |
| Granite 4.0 Nano 350M | 0.352B | 2025-10-07 | 32K limit, under 100k | [config](https://huggingface.co/ibm-granite/granite-4.0-350m) |
| Granite-SWASH-2B | 2.144B | 2026-07-01 | 8,192 positions, English-language base preview, no chat | [card](https://huggingface.co/ibm-granite/granite-swash-2b) |
| SmolLM3-3B | 3.075B | 2025-07-08 | Trained at 64k, up to 128k with YaRN extrapolation. 6 languages; card not checked for Chinese. `/no_think`. KV@100k about 7.4 GB | [card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), [LiteRT](https://huggingface.co/litert-community/SmolLM3-3B) |
| Phi-4-mini-instruct | 3.836B | 2025-02-19 | MIT, 128K, Chinese listed. About 13.1 GB KV at 100k | [card](https://huggingface.co/microsoft/Phi-4-mini-instruct) |
| Phi-4-mini-flash-reasoning | 3.853B | 2025-06-19 | Card: designed and tested for math reasoning only; 64K | [card](https://huggingface.co/microsoft/Phi-4-mini-flash-reasoning) |
| EXAONE 4.0 1.2B | 1.279B | 2025-07-11 | 64K. Licence file limits use to research and education. en/ko/es tags, no zh | [card](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) |
| Ministral 3 3B | 3.849B (includes vision) | 2025-10-31 | Apache-2.0, 256K, Chinese listed. About 10.6 GB KV | [card](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) |
| Kanana-2 1.3B / 3B | 1.291B / 3.509B | 2026-07-24 | 32K limit, Korean focus | [card](https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct) |
| Hy-MT2-1.8B | 2.039B | 2026-05-11 | Translation model, not a general assistant; lists Traditional Chinese as a translation language | [card](https://huggingface.co/tencent/Hy-MT2-1.8B) |
| Nemotron 3 Nano 4B | 3.974B | 2026-03-07 | Mamba2-Transformer hybrid with four attention layers, context up to 262K. English only. Dense but not plain attention | [card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) |
| d1-2B / d1-3B | 1.918B / 3.123B | 2026-10 | Liquid's blog calls the 2B line decision models; not general text models | [d1-2B](https://huggingface.co/LiquidAI/d1-2B), [blog](https://www.liquid.ai/blog/lfm3) |

**Excluded or flagged**

| Model | Reason | Source |
|---|---|---|
| Nemotron Labs Dory1.0-4B (3.975B) | **Loop architecture**: "looped (latent-recurrent)", English only, OpenMDW-1.1. S26 int4 GPU: 12.09 decode, process 1.90 GB plus GPU 5.43 GB | [card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16), [LiteRT](https://huggingface.co/litert-community/NVIDIA-Nemotron-Labs-Dory1.0-4B) |
| Granite-SWASH-3B-A600M | **MoE**: 48 experts in config | [config](https://huggingface.co/ibm-granite/granite-swash-3b-a600m) |
| Trinity Nano Preview | **MoE**: 128 experts; 6.12B total | [config](https://huggingface.co/arcee-ai/Trinity-Nano-Preview) |
| Mellum2 family | **MoE** by name (12B-A2.5B); no small dense Mellum2 repo found | [example](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP) |
| Mellum-4b | 4.019B, over the limit; code completion; 8,192 context | [card](https://huggingface.co/JetBrains/Mellum-4b-base) |
| Spark-X2.6-4B | 4.112B, over the limit | [card](https://huggingface.co/XHToken/Spark-X2.6-4B) |
| Qwen3-4B / Hunyuan-4B | 4.022B / 4.222B, just over | [Qwen](https://huggingface.co/Qwen/Qwen3-4B), [Hunyuan](https://huggingface.co/tencent/Hunyuan-4B-Instruct) |
| Qwen3.5-4B | 4.660B total on the Hub, which includes vision. Text-only count not read. Useful as a reference: RULER 128K 84.63 in Liquid's table | [card](https://huggingface.co/Qwen/Qwen3.5-4B), [blog](https://www.liquid.ai/blog/lfm3) |
| Nemotron 3.5 Bolt E4B | 7.996B repo; post-trained from Gemma 4 E4B. Input up to 64K. Project closed this line | [card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) |
| Granite 4.0 H-350M / H-1B | Mamba hybrids (28/4 and 36/4). Dense but not plain attention | [H-1B](https://huggingface.co/ibm-granite/granite-4.0-h-1b) |

**Project measurements (local memory files, not public sources)**
- LFM3-1.7B zero-shot, one-pass: 31 of 40 outputs copied the transcript; real summaries were 28-32 % contradicted (`lfm3-zero-shot-copies.md`).
- In the agent harness, LFM3 zero-shot scored 22/20/29 % contradicted, against E4B OPD1 at 11/10/12 % (`lfm3-1.7b-screen.md`).
- Qwen3.5-2B screen: 19 % contradicted. LFM2.5-2.6B screen: 26 %, n=12. MiniCPM5-1B fine-tuned: 50 %. Granite 4.0 350M fine-tuned: 59 % (`edge-compat-2b-screen.md`, `small-students-2026-10-01.md`). These were windowed agent runs, not one-pass runs at 100k.
- Reno7 CPU at 4k: E2B 2.28 GB stock, 1.26 GB with the fused attention engine. E4B 4.58 GB stock, 2.97 GB fused (`mobile-fused-engine.md`).

### Inferences
- **Parameter limit for Gemma 4 E2B/E4B:** they pass 4B only on the mobile text-graph count (2.336B, 3.375B). The full repos are 5.12B and 8.00B. Whether those totals are mainly multimodal towers or per-layer embeddings was not verified here. The report should state which count it uses.
- **Shortlist for testing at 100k:** LFM3-1.7B and Spark-X2.6-1.7B are the newest candidates with low KV cost and Chinese support. Spark is untested in this project and has the more permissive licence.
- **Project results temper the card claims:** LFM3 has the best card numbers among the small models but scored worse on contradiction than E2B and E4B OPD1 in this project's evaluation; those Gemma figures are after fine-tuning and LFM3's are zero-shot, so this is not a like-for-like comparison.

### Gaps
- No model card claims zh-TW summarization. Only Hy-MT2 names Traditional Chinese, and only for translation.
- No small dense Hunyuan chat model newer than the 2025 series was found. A web search turned up only large Hy3 models. Absence is not proof.
- No Phi-5 or small Nemotron 3.5 Nano repos were found at the names I tried; these were name guesses plus Hub search, so a differently named repo could exist.
- I read Chinese and language support at tag or list level only for several models, as noted in the table cells.
- Community-repo existence was not checked for every model and quantization.

## What do model cards or architecture details imply for 100k-token input?

### Takeaway
What sets memory at 100k is the number of global-attention layers, not total size. Hybrid SWA or convolution designs need about 0.7-1.6 GB of KV at fp16, while all-global models need about 4-13 GB. The bigger obstacle on phones is that no published phone run comes near 100k: published LiteRT runs stop at 2-4k, and vendor llama.cpp phone tests at 32K.

### Cited Findings

**Layer layouts from config**

| Model | Layout | KV heads × head dim | Window | Max positions | KV vals/token (calc) |
|---|---|---|---|---|---|
| LFM3-1.7B ([config](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)) | 6 global, 5 SWA, 13 conv | 4 × 128 | 256 | 262,144 | 6,144 |
| Spark-X2.6-1.7B ([config](https://huggingface.co/XHToken/Spark-X2.6-1.7B/raw/main/config.json)) | 7 global, 21 SWA | 2 × 256 | 512 | 1,048,576 | 7,168 |
| Gemma 4 E2B ([config](https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json)) | 7 global, 28 SWA | 1 × 256 | 512 | 131,072 | 3,584 |
| Gemma 4 E4B ([config](https://huggingface.co/google/gemma-4-E4B-it/raw/main/config.json)) | 7 global, 35 SWA | 2 × 256 | 512 | 131,072 | 7,168 |
| Qwen3.5-2B and 0.8B ([config](https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/config.json)) | 6 global, 18 linear attention | 2 × 256 | none | 262,144 | 6,144 + linear state |
| LFM2.5-2.6B ([config](https://huggingface.co/LiquidAI/LFM2.5-2.6B/raw/main/config.json)) | 8 global, 22 conv | 8 × 64 (head dim derived from local memory formula; config field absent) | none | 131,072 | 8,192 |
| MiniCPM5-2B ([config](https://huggingface.co/openbmb/MiniCPM5-2B/raw/main/config.json)) | 42 global | 2 × 128 | none | 131,072 | 21,504 |
| G9v3-3B ([config](https://huggingface.co/AI9Stars/G9v3-3B/raw/main/config.json)) | 52 global | 2 × 128 | none | 131,072 | 26,624 |
| Hunyuan-1.8B ([config](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct/raw/main/config.json)) | 32 layers, no window | 4 × 128 | none | 262,144 | 32,768 |
| Granite 4.2 3B ([config](https://huggingface.co/ibm-granite/granite-4.2-3b/raw/main/config.json)) | 40 layers, no window | 8 × 64 (hidden/heads) | none | 131,072 | 40,960 |

**Published statements**
- Liquid states 128K context needs 1.6 GB of KV cache for LFM3, 4.3 GB for Qwen3.5-4B and 5.6 GB for MiniCPM5-2B. It also says LFM3 fits in about 1 GB at 4-bit, at Q4_0 and 32K context on llama.cpp — [Liquid blog](https://www.liquid.ai/blog/lfm3).
- LFM3 uses partial RoPE on global layers, while SWA layers keep full RoPE — [Liquid blog](https://www.liquid.ai/blog/lfm3).
- The LFM3 LiteRT files have a 2,048 or 4,096 token cache — [LiteRT card](https://huggingface.co/litert-community/LFM3-1.7B-LiteRT). The [16K repo](https://huggingface.co/litert-community/LFM3-1.7B-LiteRT-16K) holds only `.gitattributes` as of today.
- Google's LiteRT Gemma 4 cards say the model "can support up to 32k context length", with benchmarks at 2,048 tokens — [E2B LiteRT](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm).
- SmolLM3 was trained at 64k and reaches 128k through YaRN extrapolation, so its 100k is beyond the trained range — [SmolLM3 card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B).
- Dory's last-loop KV caching keeps one cache per recurrent attention layer — [Dory card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16).

**Project measurement (local)**
- On LiteRT, XNNPACK allocates about 18-20 workspaces of ctx² × 4 B × kv_heads each. E4B anonymous memory reached 6.08 GB at 8k, so stock LiteRT CPU cannot scale to long context regardless of KV size (`litert-memory-anatomy.md`).

### Inferences
- **Method:** KV vals/token = global layers × 2 × KV heads × head dim. KV@100k multiplies that by 100,000 × 2 bytes (fp16). SWA layers add a constant, small amount.
- **Check of the method:** at 128K it gives 1.57 GB for LFM3 (Liquid: 1.6), 4.19 GB for Qwen3.5-4B (Liquid: 4.3) and 5.5 GB for MiniCPM5-2B (Liquid: 5.6). That is close enough to use for ranking, but real runtimes will differ with KV quantization.
- **Long-range information path:** with SWA or convolution layers, tokens more than a window apart interact only through the 6-8 global layers. That design saves memory, but the fact that it saves memory says nothing about recall quality at 100k. The Long-context scores below test this more directly.
- **Prefill time:** LFM3 on a Pixel 8a CPU at 91 tok/s would imply about 18 minutes for 100k, but this is a naive extrapolation from a 4k-cache test and is likely optimistic, since prefill slows with depth.
- **Runtime for 100k:** stock LiteRT CPU appears ruled out by the ctx² behaviour measured here. llama.cpp is the only runtime with a published run at tens of thousands of tokens on edge devices. This project's fused attention engine could be another route, but it has not been tested near 100k.

### Gaps
- **No primary source reports a 100k-token run on a phone for any candidate**, in memory or speed. This is the largest gap in the catalogue.
- Memory for Qwen3.5 linear-attention layers was not quantified.
- Liquid's blog names the Galaxy S26 Ultra and OnePlus 15 as test phones, but the phone memory values are in an image I did not read.
- Whether Spark's 1,048,576 positions reflect training at that length was not verified.

## Which have published long-context or long-document claims?

### Takeaway
Long-context scores exist, but only for retrieval or reasoning benchmarks, not for meeting summarization, and mostly in English. They are vendor-run, and they conflict across vendors for at least one model.

### Cited Findings

**Liquid's comparison** ([LFM3 card](https://huggingface.co/LiquidAI/LFM3-1.7B), [blog](https://www.liquid.ai/blog/lfm3)), bf16 on vLLM at each model's full context:

| Benchmark | LFM3-1.7B | LFM2.5-2.6B | MiniCPM5-2B | Gemma 4 E4B | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|---|---|---|---|
| AA-LCR | 52.83 | 6.00 | 49.34 | 39.33 | 52.67 | 62.00 |
| RULER 128K | 65.56 | 1.15 | 37.96 | 18.82 | 84.63 | 87.11 |

**Other claims**
- Qwen's own table gives Qwen3.5-2B AA-LCR 25.6 and LongBench v2 38.7, and Qwen3.5-0.8B 4.7 and 26.1, in thinking mode — [Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B). The column order in the extracted text was Qwen3-4B-2507, Qwen3-1.7B, Qwen3.5-2B, Qwen3.5-0.8B.
- MiniCPM5-2B's card has a Long Context section with AA-LCR, NoLiMa, LongBenchPro and LongBench v2 — [card](https://huggingface.co/openbmb/MiniCPM5-2B). Its first AA-LCR column reads 59.0 and its RL work targets 128K reasoning, per the card. I could not map the columns from the HTML, so **the attribution of 59.0 to MiniCPM5-2B is unverified**. If correct, it conflicts with Liquid's 49.34.
- The vendor Hunyuan card reports PenguinScrolls, LongBench v2 and FRAMES as 53.9/34.7/41.9 for its smallest column up to 82/43/78.6 — [Hunyuan-1.8B card](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct). Column mapping to model size is assumed from the listed 0.5B-7B order and not confirmed.
- Spark-X2.6-1.7B claims "state-of-the-art performance among open-source models of comparable size" for reasoning over extended contexts — [card](https://huggingface.co/XHToken/Spark-X2.6-1.7B). I found no numeric long-context score in the sections I read.
- Granite 4.2 3B claims a "512K Context Window" for long documents — [card](https://huggingface.co/ibm-granite/granite-4.2-3b). No score extracted.
- Gemma 4 reports MRCR v2 8-needle 128k from 66.4 % down to 13.5 % across its family — [E2B card](https://huggingface.co/google/gemma-4-E2B-it). Column mapping to E2B and E4B not confirmed.
- Dory1.0-4B reports AA-LCR 63 — [card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16). It is a loop architecture, listed only as a reference. The first numeric column is assumed to be Dory itself.

### Inferences
- **Reading the scores:** LFM2.5-2.6B's RULER 1.15 and AA-LCR 6.00 suggest its 128K window does not translate to usable long-context performance, at least in Liquid's test of a competitor-adjacent older model. Its card still recommends "long-context workflows".
- **Weight of evidence:** Liquid's table is vendor-run with its own model on top, although Qwen3.5-4B still beats LFM3 on RULER. Benchmarks such as RULER measure retrieval and tracking, not faithful compression, so they do not predict contradiction rates. This project's LFM3 results show that gap.

### Gaps
- **No candidate publishes a meeting-summarization score at long context, and none publishes a zh-TW long-context result.** Long-document benchmarks found here are general-purpose.
- AA-LCR values reported by different vendors should not be compared without checking run conditions.
- Independent third-party long-context evaluation of these small models was not searched exhaustively.
