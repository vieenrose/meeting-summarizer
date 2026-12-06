# Frameworks and Liquid AI vendor guidance for fine-tuning LFM3-1.7B on long-document summarization

Checked 2026-11-05. Evidence reading:
- **Read directly:** cookbook notebook code, llama.cpp, Unsloth, vLLM and TRL GitHub data.
- **Read through a summarising fetch tool, not raw:** the model cards, `config.json`, liquid.ai blog and docs pages. Quoted numbers from these should be spot-checked before they are relied on.
- **Limits of the GitHub searches:** empty results for "LFM" in a repo mean only that the search found nothing, not that a bug does not exist.

## What Liquid AI officially publishes on fine-tuning, and what LFM3 looks like

### Takeaway
LFM3-1.7B is fully public: weights, Base checkpoint, config, blog and four text notebooks dated 2026-10-27. The practical vendor recipe is TRL 1.16.0 + LoRA with `enable_thinking=False`, on sequences of 8k tokens at most. Liquid publishes no fine-tuning guidance for 15k-98k sequences, no LFM3 technical report that I could find, and no reproducible recipe for its own post-training or QAD.

### Cited Findings

**Public status and identity**
- Announced 2026-10-27 as open weights. Base and post-trained weights are on Hugging Face; the first release is 2B-class models. — [Liquid blog](https://www.liquid.ai/blog/lfm3)
- `LiquidAI/LFM3-1.7B`: 1,728.8M parameters, arch `lfm3`, custom code, licence "other", created 2026-10-23, updated 2026-11-03. `LFM3-1.7B-Base` was created 2026-10-26. — [HF](https://hf.co/LiquidAI/LFM3-1.7B); [Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- Official formats also include GGUF, ONNX, MLX and NVFP4. — [HF repos](https://hf.co/LiquidAI/LFM3-1.7B-GGUF)

**Architecture (specific to LFM3, not substituted from LFM2)**
- 24 layers: 13 gated short convolutions (kernel 7, up from 3 in LFM2), 5 sliding-window attention layers (256-token window), 6 global attention layers. — [blog](https://www.liquid.ai/blog/lfm3)
- Head-wise sigmoid-gated attention. Partial RoPE on global layers (highest-frequency half of each head); SWA keeps full RoPE. Sandwich norm. 128K vocabulary. Found by hardware-in-the-loop search. — [blog](https://www.liquid.ai/blog/lfm3)
- The gate "can help suppress activation outliers that hurt quantization". — [HF blog by Liquid](https://huggingface.co/blog/LiquidAI/lfm3)
- Config: hidden 2048, intermediate 7680, 16 query heads, 4 KV heads, head_dim 128, max positions 262,144, partial rotary factor 0.5, theta 1,000,000 (full attention) / 10,000 (SWA), conv cache 7, tied embeddings, BF16. BOS 124894, EOS 124900, PAD 124893. — [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json)

**Context and sequence lengths**
- 256K-token context, input plus output. — [model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- Mid-training extended the context to 256K. Full 128K needs 1.6 GB of KV cache. On-device benchmarks used 32K context and Q4_0 in llama.cpp. — [blog](https://www.liquid.ai/blog/lfm3)
- Long-context scores for LFM3-1.7B: AA-LCR 52.83 (Gemma 4 E4B 39.33, Qwen3.5 4B 52.67, Qwen3.5 9B 62.00, LFM2.5-2.6B 6.00); RULER 128K 65.56 (Qwen3.5 9B 87.11). These are vendor-reported. — [blog](https://www.liquid.ai/blog/lfm3)
- Vendor long-document numbers do not cover meeting-summary faithfulness. Local one-pass LFM3 results are on MS-dev/q12/ali20 in the [local memory file](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/lfm3-onepass-ft.md).

**How Liquid post-trained the instruct model (described, not reproducible)**
- 22T pre-training tokens; the final 3.5T are curated mid-training data. Post-training has four stages:
  1. SFT, 1.75T tokens.
  2. Mixed RL across math, code, SQL and structured outputs, with a **length penalty** in the reward.
  3. Multi-domain on-policy distillation (MOPD), distilling six specialist RL teachers including long context.
  4. Agentic RL in real harnesses.
  — [blog](https://www.liquid.ai/blog/lfm3)
- LFM2 substitute, since I found no LFM3 report: post-training was SFT, then **length-normalized preference optimization**, then model merging. Models were 350M-8.3B with 32K context. — [LFM2 Technical Report, arXiv 2511.23404, 2025-11-28](https://arxiv.org/abs/2511.23404)

**Sampling and template**
- General use: temperature 0.1, top_k 50, repetition_penalty 1.1. Math/STEM: temperature 1.0, top_p 0.95, top_k 20. — [card](https://huggingface.co/LiquidAI/LFM3-1.7B); same values in [GGUF card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- ChatML style; generation prompts end with `<think>`. Reasoning is on by default. `enable_thinking=False` disables it, but the card warns this can be inconsistent, especially on reasoning-heavy tasks. — [card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- All three LFM3 text training notebooks (SFT, DPO, GRPO) use non-reasoning mode. SFT/DPO evaluation uses greedy decoding with `repetition_penalty=1.1`. Padding is left. — [SFT notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb); [DPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_dpo_with_trl.ipynb); [GRPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb)
- Card positioning: not recommended for agentic coding or complex multi-step reasoning. — [card](https://huggingface.co/LiquidAI/LFM3-1.7B)

**Exact LFM3 notebook recipes** (added to the cookbook 2026-10-27). All pin torch 2.14.1, trl 1.16.0, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, datasets 5.1.0, and all start from `LiquidAI/LFM3-1.7B` with `trust_remote_code=True`.

| Setting | [SFT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb) | [DPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_dpo_with_trl.ipynb) | [GRPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb) | [CPT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_cpt_with_trl.ipynb) |
|---|---|---|---|---|
| Task | JSON extraction | grounded QA / abstain | 108-tool phone assistant | Turkish raw text |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 | r not captured / 32 / 0.05 | 32 / 64 / 0.0 | 64 / 64 / 0.0 |
| LR | 2e-4 cosine, 5 % warmup | 2e-5 | 1e-5, constant, 5 warmup steps | 2e-4 cosine, 5 % warmup |
| Batch × accumulation | 4 × 4 | 2 × 8 | 2 × 16 (32 answers/step) | 2 × 4 |
| Length | 1 epoch | 1 epoch | 150 steps | 1 epoch |
| Sequence | max_length 4096 | max_length 3072 | prompts ~8,000 tok, completion 256 | max_length 2048, wrapped packing |
| Method-specific | | beta 0.1 | 8 generations, generation_batch 8, T 1.0, beta 0.04 | |

- LoRA targets in SFT/GRPO/CPT: `q_proj k_proj v_proj o_proj in_proj out_proj w1 w2 w3`, with `gate_proj` commented as optional. The DPO notebook has a `target_modules` list that I did not capture; verify it.
- GRPO details: no supervised warm start. Reward is 1.0 for an exact match, else 0.2 × tool-name F1. The KL penalty is explained as stopping rarely rewarded behaviours from fading; with LoRA, TRL gets the reference by disabling the adapter. Generation uses Transformers, with vLLM described as faster "when your vLLM version supports the model". 200 steps reach about 80 % / 76 % on train / held-out tools. — [GRPO notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb)
- Merge route: `merge_and_unload()` then `save_pretrained`, which copies the modeling code. — [SFT notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb)

**Docs pages (still LFM2.5, no LFM3 mention when fetched)**
- TRL page: `trl>=0.9.0`, `transformers>=4.55.0`, `torch>=2.6`. LoRA is labelled recommended; full fine-tuning (LR 2e-5) is for when GPU memory suffices. LoRA r=16/alpha=32 on `q,k,v,o` only. DPO LR 5e-7 and beta 0.1. Tips: SFT 1e-5 to 5e-5, DPO 1e-7 to 1e-6. No GRPO guidance and no text sequence length. — [docs TRL](https://docs.liquid.ai/lfm/fine-tuning/trl)
- Unsloth page: `max_seq_length=2048`, QLoRA, r=16/alpha=32, targets `q,k,v,o,gate_proj,up_proj,down_proj`. Advice to include MLP layers for better quality on smaller models. — [docs Unsloth](https://docs.liquid.ai/docs/fine-tuning/unsloth)
- Conflict: LFM3 DPO notebook LR 2e-5 vs docs DPO LR 5e-7 / range 1e-7 to 1e-6. The notebook's is the LFM3-specific value and is 40× higher.
- `LFM3-1.7B-Base` is recommended only for heavy customization, through continued pre-training or full post-training with TRL; it points chat, tools and agents to LFM3-1.7B. — [Base card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)
- The cookbook also holds `grpo_for_verifiable_tasks.ipynb`, `antidoom_with_trl.ipynb`, `grpo_with_trl_ifstruct.ipynb` and Unsloth notebooks without the `lfm3_` prefix. I did not open them. — [cookbook directory](https://github.com/Liquid4All/cookbook/tree/main/finetuning/notebooks)

### Inferences
- Applying the LFM2.5 docs' `q,k,v,o` targets to LFM3 would leave the 13 conv layers and all MLPs frozen. LFM3 module names also differ (`w1-3`, `in/out_proj`, not `up/down_proj`). Use the notebook list, not the docs list.
- KV arithmetic: 6 global layers × 4 KV heads × 128 × 2 = 6,144 values/token. At 2 bytes that is 12.3 KB/token, or 1.57 GB at 128K, which matches the blog's 1.6 GB. So the blog figure corresponds to 16-bit KV: about 393 MB at 32K, about 98 MB with 4-bit KV. SWA adds a roughly constant 1.3M values.
- The vendor's length-penalty reward and length-normalized preference step are the most task-relevant details published, because local work needs a fixed ~500-token output. Neither comes with coefficients.
- Liquid's RL used on-policy distillation with RL teachers, a stage the project's OPD work resembles. The published evidence says nothing about whether it helps summarization.

### Gaps
- No LFM3 technical report found. MOPD hyperparameters, length-penalty form, and mid-training method for 256K are unpublished as far as I could find.
- Nothing from Liquid on fine-tuning with 15k-98k sequences, and no summarization notebook.
- QAD recipe and whether QAD safetensors are public: not established. The GGUF card calls Q4_0 a QAD checkpoint but gives no method.
- No statement from Liquid on zh-TW; only `zh` in the language tags.

## Framework comparison

### Takeaway
TRL is the only framework with vendor-tested LFM3 recipes for SFT, DPO and GRPO. It has no evidence at 15k+ tokens, which is why the local custom loop stays relevant. verl and OpenRLHF depend on or favour vLLM rollouts, and vLLM's LFM3 PR is still open. Unsloth's LFM3 fix found so far covers Studio/GGUF loading, not training. torchtune is unmaintained.

### Cited Findings

| | TRL | Unsloth | Axolotl | torchtune | verl | OpenRLHF | NeMo-RL |
|---|---|---|---|---|---|---|---|
| Latest found | [v1.17.1, 2026-10-30](https://github.com/huggingface/trl/releases) | [v0.1.915-beta, 2026-11-04](https://github.com/unslothai/unsloth/releases) (GitHub tag; PyPI not checked) | [v0.21.1, 2026-10-27](https://github.com/axolotl-ai-cloud/axolotl/releases) | [wound down in 2025](https://github.com/pytorch/torchtune) | [v0.9.1, 2026-09-20](https://github.com/verl-project/verl/releases) | [v0.11.2, 2026-09-14](https://github.com/OpenRLHF/OpenRLHF/releases) | [v0.7.0, 2026-07-29](https://github.com/NVIDIA-NeMo/RL/releases) |
| LFM evidence | LFM3 notebooks from Liquid | LFM2.5 "fully supported" per Liquid; LFM3 see below | [`examples/LiquidAI`](https://github.com/axolotl-ai-cloud/axolotl/tree/main/examples/LiquidAI): LFM2-350M full FT, LFM2-8B LoRA, LFM2-VL LoRA; no LFM3 file | none | no hit | no hit | no hit |
| SFT / DPO | yes, both | SFT per Liquid docs | not verified | n/a | not verified | [SFT per README](https://github.com/OpenRLHF/OpenRLHF) | not verified |
| GRPO / on-policy | yes, [v1.17.1 docs](https://huggingface.co/docs/trl/en/grpo_trainer) | GRPO notebook exists for LFM2.5 per [docs](https://docs.liquid.ai/docs/fine-tuning/unsloth) | not verified | n/a | yes, [DAPO, VAPO, others per README](https://github.com/verl-project/verl) | yes, including [FlashREINFORCE and ProRL V2](https://github.com/OpenRLHF/OpenRLHF) | not verified |
| Rollout engine | Transformers, continuous batching or vLLM | not verified | n/a | n/a | [vLLM, SGLang, HF Transformers](https://github.com/verl-project/verl) | [Ray + vLLM + DeepSpeed](https://github.com/OpenRLHF/OpenRLHF) | not verified |
| External judge | `async def` reward, documented for remote services | via TRL (Liquid: it uses TRL's trainers) | n/a | n/a | [custom reward file path](https://github.com/verl-project/verl/blob/main/docs/preparation/reward_function.rst) (doc dated 2025-06) | [`agent_func_path`, custom rewards](https://github.com/OpenRLHF/OpenRLHF) | not verified |

**TRL (v1.17.1 docs)**
- Reward receives prompts, completions, completion_ids and dataset columns. `asyncio.gather` overlaps I/O, and "calling a remote service" is a documented case. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- vLLM is optional. `use_transformers_continuous_batching=True` is the in-process alternative. Server mode should use different GPUs from the trainer to avoid NCCL errors. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- `max_completion_length` defaults to 512. `num_generations` defaults to 8. `vllm_max_model_length` must cover prompt plus completion. Multi-GPU goes through `accelerate launch`. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- Defaults: `num_iterations=1`, which reduces to the on-policy objective, and KL `beta=0.0`. Docs warn the vLLM train/inference mismatch can destabilize training. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- Docs state compatibility with all LLMs is not guaranteed and list tested families; the part I saw named no LFM family. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- Local pitfalls on TRL 0.24 with Gemma-4, not retested on 1.x: `max_prompt_length` silently left-truncated at 512, and EOS mismatch made samples run to max length. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/trl-gemma4-grpo-pitfalls.md)

**vLLM blocks several routes**
- `[Model] Add LiquidAI LFM3` is open (2026-11-01) and `[Kernel] Support width-7 causal conv1d` is open (2026-10-30). The main-branch registry lists Lfm2 classes but no Lfm3. Latest release found: v0.33.0rc3 (2026-11-02). — [PR 64959](https://github.com/vllm-project/vllm/pull/64959); [PR 64647](https://github.com/vllm-project/vllm/pull/64647); [issue 64645](https://github.com/vllm-project/vllm/issues/64645); [registry](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py)

**Comparative performance (weak evidence)**
- Secondary sources only: OpenRLHF's own paper reports beating verl across 1.5B-14B and 1K-8K context on 8 H200s; TRL GPU utilisation can fall to about 60 % on long chains. — [Spheron blog](https://www.spheron.network/blog/rlhf-training-infrastructure-verl-openrlhf-trl-gpu-cloud/); [liner review](https://liner.com/review/openrlhf-easytouse-scalable-and-highperformance-rlhf-framework). Vendor-favourable, on hardware and contexts far from this case; I did not read the paper.
- verl's showcased LoRA/GRPO runs are at a very different scale (64 H800s for a trillion-parameter model). — [verl README](https://github.com/verl-project/verl)

**Local long-sequence and parallel setup**
- `distill/lfm3_sft.py` uses a custom loop with `torchrun` manual data parallel, gradient checkpointing, an `--memeff` linear-memory attention and chunked MLP for rows over 65k, default rank 32, and all Linear modules except `lm_head` as targets. — [local code](/home/luigi/meeting-summarizer/distill/lfm3_sft.py)
- torchtune: "no longer actively maintained". — [README](https://github.com/pytorch/torchtune)

### Inferences
- **Very long sequences:** I found no framework documenting 15k-98k gradient-checkpointed LFM training; this is a real gap in all of them. Liquid's largest training prompt is about 8k.
- **Logit memory:** 128K vocab × 98k tokens × 2 bytes is about 25 GB of logits alone in BF16. Any framework needs loss-position-only logits at this length, as the project already did for Gemma ([local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/trl-gemma4-grpo-pitfalls.md)). I did not confirm whether `lfm3_sft.py` restricts logits; I read only its first 140 lines.
- **Multi-GPU:** all listed active frameworks can use multiple GPUs. For a 1.7B model, plain two-process data parallel fits the local need and the local script already does it.
- **Online judge reward:** TRL's async reward is the best documented fit. Local memory also records that string verifiers fail and rewards need the LLM judge ([local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/string-verifier-fails.md)).

### Gaps
- vLLM LFM3 merge date unknown; verl and OpenRLHF LFM3 runs were not tested or found.
- Not verified this session: Axolotl's DPO/GRPO coverage, NeMo-RL's capabilities beyond repo status, verl's DPO and external-HTTP reward behaviour, and whether TRL shares a prompt prefill across the 8 generations of a group or during loss.
- Did not check whether TRL 1.17.1 still has the 512 prompt default; it did not appear in the part of the docs I read, which covered 100k of 114k characters.
- No head-to-head benchmark covers these frameworks on 2 GPUs or long sequences.

## Known version conflicts, bugs, and the GGUF route

### Takeaway
The GGUF route is upstream and working: `conversion/lfm3.py`, merged 2026-10-27, so no real fork is needed. The main version trap is that Unsloth still caps transformers below what LFM3 needs. A second check: the local LFM3 venv runs transformers 5.21.1, which is not Liquid's tested version and falls in a reported save/reload regression window.

### Cited Findings

**GGUF / llama.cpp**
- LFM3 text support merged 2026-10-27; conformance verified against HF (text/chat logprobs, tool calls, structured output) and F32/Q8_0/Q4_0 smoke-tested on Mac and CUDA. — [PR 31252](https://github.com/ggml-org/llama.cpp/pull/31252)
- Converter registers `Lfm3ForCausalLM`. Conversion now lives in `conversion/lfm3.py`; root `convert_hf_to_gguf.py` has no literal LFM3 string. — [lfm3.py](https://github.com/ggml-org/llama.cpp/blob/master/conversion/lfm3.py)
- Later LFM3 merges: tensor split ([31431](https://github.com/ggml-org/llama.cpp/pull/31431), 2026-10-30), NVFP4 ([31608](https://github.com/ggml-org/llama.cpp/pull/31608), 2026-11-03), spec-dec layer inputs ([31598](https://github.com/ggml-org/llama.cpp/pull/31598), 2026-11-03). Bug: `response_format` grammar failure, closed ([31328](https://github.com/ggml-org/llama.cpp/issues/31328)). Latest release v0.9.0, 2026-11-04.
- Card requires build b11960 (v0.8.0) or newer, and b12088+ for NVFP4, where older builds load but output wrong results. Q4_0 (~1.28 GB) is the QAD checkpoint; Q4_K_M is ~1.05 GB. — [GGUF card](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- Local: `~/llama.cpp-lfm3` has origin `ggml-org/llama.cpp`, branch master, HEAD 7df8b87 (2026-10-29). I did not check for uncommitted patches. It predates the three merges above. `~/llama-lfm3`, named in memory as the Android build location, was not present in the home directory where I looked.

**Unsloth**
- [Issue 15588](https://github.com/unslothai/unsloth/issues/15588) closed 2026-11-02 "as implemented": GGUF runtime support, and the Transformers load error "addressed on main by #16096, pending a Desktop release". This supersedes the "still open" comment in [HF discussion 3](https://huggingface.co/LiquidAI/LFM3-1.7B/discussions/3). That original error was `Class 'Lfm3Config' must be a dataclass before applying @strict`.
- [PR 16096](https://github.com/unslothai/unsloth/pull/16096) is titled "Studio: load LFM3 custom-code models". It states LFM3 is not in transformers yet and loads from Liquid's code, which needs transformers 5.19 or later.
- Unsloth main `pyproject.toml` pins `transformers<=5.17.0`, `trl<=1.15.0`, `datasets<5.0.0`. — [pyproject](https://github.com/unslothai/unsloth/blob/main/pyproject.toml)
- Liquid's tested pins are transformers 5.20.2, trl 1.16.0, datasets 5.1.0, all above those caps. — [SFT notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb)
- Local memory says Unsloth pins `trl<=0.24.0` and `datasets<4.4.0` (checked 2026-09-15). The main-branch TRL cap has since moved. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/trl-unsloth-version-conflict.md)

**Local environments (`pip list`, run 2026-11-05)**
- Default env: trl 0.24.0, transformers 5.17.0, peft 0.19.1, datasets 4.3.0, unsloth 2026.8.11, torch 2.10.0+cu128.
- `~/.venvs/lfm3`: trl 1.16.0, transformers 5.21.1, peft 0.21.2, accelerate 1.15.0, datasets 5.1.0, torch 2.10.0+cu128.
- Local memory states `trust_remote_code` needs transformers 5.12 (2026-10-29), vs 5.19 in PR 16096. The Hub repo was updated after that date, which may explain it; not confirmed. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/lfm3-1.7b-screen.md)

**Transformers**
- [Issue 50177](https://github.com/huggingface/transformers/issues/50177), open since 2026-10-30: 5.21.0 regression (also 5.22.0 and main as of 2026-10-31), where end-anchored `WeightRenaming` rules save corrupted keys that silently fail to reload; 5.18-5.20 work. It surfaced in a search for "Lfm3", but the part I read names `mask_embedding$` and no LFM3 text checkpoint. Applicability to LFM3-1.7B is **unconfirmed**.

### Inferences
- The local TRL/Unsloth conflict is sidestepped by the separate venv and does not constrain LFM3. The rule "do not upgrade TRL" remains valid only for the Unsloth environment.
- `~/.venvs/lfm3` differs from Liquid's tested set in transformers (5.21.1 vs 5.20.2) and torch (2.10 vs 2.14.1, with the host limited to CUDA 12.8). A cheap check: merge, save, reload, and compare logits on one prompt; or pin transformers to 5.20.2.
- A merged fine-tune re-quantized with `llama-quantize` will not inherit Liquid's QAD benefit. Local data shows a small post-training quantization gap on p500f1 (86 vs 89 contradicted sentences, BF16 vs Q4_0, n = 12 sessions), so this is not urgent. Local 2026-10-30 runs did see higher KL (0.19-0.22).
- Rebuilding `~/llama.cpp-lfm3` from master is low risk and gets later LFM3 fixes. It would need a re-check that results match before comparing to older numbers.

### Gaps
- No public report found of Unsloth `FastLanguageModel` actually training LFM3-1.7B, in success or failure, at the pins above.
- PyPI Unsloth's current pins were not checked; only the main branch. PR 16096's body was truncated at the version detail.
- Whether LFM3 is natively in transformers main was not established; my grep was inconclusive. PR 16096 says not yet, as of 2026-10-30.
- Q4 on phones under 3 GB: local data is 2.24 GB VmHWM at 20k context on A53; no vendor figure for 3 GB budgets beyond "about 1 GB at 4-bit" for the model.

## LoRA vs full-weight training for a 1.7B model; rank and target modules

### Takeaway
Vendor guidance and most evidence favour LoRA in low-data settings. With about 500 local rows, rank 16-32 on the full LFM3 module list is the defensible default. Full-weight training has evidence for small models in some tasks but no direct evidence for this model. Rank is unlikely to be the current bottleneck.

### Cited Findings
- Liquid: LoRA is labelled recommended for SFT and DPO. Full fine-tuning is conditioned on sufficient GPU memory, at LR 2e-5. — [docs TRL](https://docs.liquid.ai/lfm/fine-tuning/trl)
- Liquid's LFM3 ranks scale with objective: r=16 for SFT, r=32 for GRPO, r=64 for CPT. — [SFT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb); [GRPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb); [CPT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_cpt_with_trl.ipynb)
- Whitehouse et al.: for multilingual summarization, LoRA lags full fine-tuning with full data but excels in low-data settings and cross-lingual transfer. On small PaLM 2-XXS, LoRA scored worse on ROUGE-L at high data but was consistently better on **faithfulness and conciseness**. Read through search snippets only. — [arXiv 2311.08572, NAACL 2024 Findings](https://arxiv.org/abs/2311.08572)
- Baseten (Qwen3-4B, clinical scribing, 1K-30K examples): at 1K all ranks 1-64 and full fine-tuning were similar; at 30K ranks 1 and 4 fell behind and ≥8 matched full. Default advice is r=8-16, with 32 if saturation is seen. No target-module findings. Industry write-up, and the loss-to-eval correlation was only a trend (p = 0.08). — [Baseten, 2025-10-10](https://labs.baseten.co/articles/practical-lora-research)
- Faroese study (small models, adaptation through CPT plus fine-tuning): LoRA gave better acceptability and slightly higher human evaluation; full fine-tuning gave better comprehension and more robust downstream fine-tuning. — [arXiv 2510.00810](https://arxiv.org/abs/2510.00810). A snippet from the PDF reports full fine-tuning's advantage as strongest on summarization at 135M/360M, which was not in the abstract I read.
- Opposing evidence on a less comparable model: Flan-T5-Large medical summarization, LoRA 43.52 vs full 40.67 ROUGE-1, seen only through an aggregator. — [opentrain mirror of arXiv 2603.21970](https://www.opentrain.ai/papers/parameter-efficient-fine-tuning-for-medical-text-summarization-a-comparative-stu--arxiv-2603.21970/)
- Local: `data/lfm3_p500f_rows.jsonl` has 478 rows; 4 epochs did not beat 1 (contradicted sentences 91/101/93 vs 89). — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/lfm3-onepass-ft.md)
- Local: a Liquid-recipe arm (`sft2`) gave no gain vs zero-shot in the earlier agent-task round, 2026-10-30. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/lfm3-1.7b-screen.md)
- Local, on a Gemma mobile grid: LoRA deltas were below half a low-bit quantization step, so rounding onto a fixed grid erased them. This applies to grid-preserving deployment, not to ordinary Q4_0 re-quantization of merged weights. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/trl-gemma4-grpo-pitfalls.md)

### Inferences
- 478 rows sits firmly in the regime where studies report little difference by rank or method. Rank sweeps are unlikely to fix a contradiction rate of 26-40 %. The local `--rank 32` already matches the vendor's RL setting.
- The Whitehouse faithfulness and conciseness result is the most task-aligned evidence and favours LoRA on a small model, though it is from an older model family with different metrics.
- Local defaults differ from Liquid's in three ways: all Linear modules, which likely includes `gate_proj` (Liquid calls it optional); LR 1e-4 vs 2e-4; dropout 0.0 vs 0.05 for SFT. None of these has published evidence for summarization. Confirm from the run log's printed target list.
- Full-weight training is worth one arm only if data grows substantially, for example with the AISHELL-4 addition. It is memory-feasible in principle, but the 2.6B DDP OOM recorded locally for LFM2.5 argues for measuring first.

### Gaps
- No LFM3- or LFM2-specific LoRA vs full comparison found, and no target-module ablation for hybrid conv/attention models.
- No study found on how merged LoRA survives Q4_0 for summarization.
- Whitehouse, Faroese summarization detail and the Flan-T5 figures were not read in full text.

## What a small team with 2 local 32 GB GPUs would use

### Takeaway
TRL 1.16.0 in a dedicated venv pinned to Liquid's tested set for standard-length work, with the existing custom loop for sequences beyond roughly 16k. GRPO, if tried, would use Transformers generation plus an async judge reward, since vLLM does not yet merge LFM3. verl and OpenRLHF add Ray/cluster machinery for a scale not needed here.

### Cited Findings
- Liquid: "Every model can be fine-tuned on a single GPU". — [HF blog](https://huggingface.co/blog/LiquidAI/lfm3)
- TRL generation via Transformers is the path used in the vendor GRPO notebook, which recommends a Colab A100 because generation dominates the cost of RL. — [GRPO notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb)
- TRL docs recommend larger-scale tooling (DeepSpeed ZeRO-3, vLLM) for 70B+ models, not for this size class. — [GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer)
- OpenRLHF's architecture is Ray + vLLM + DeepSpeed. — [README](https://github.com/OpenRLHF/OpenRLHF)
- Secondary positioning: TRL is the low-barrier option; verl for research RL; OpenRLHF for production small-to-medium scale. No source addresses this exact setup. — [Spheron](https://www.spheron.network/blog/rlhf-training-infrastructure-verl-openrlhf-trl-gpu-cloud/)
- Local: judged-reward GRPO + QAD was recorded as "left untried" for LFM3. — [local memory](/home/luigi/.claude/projects/-home-luigi-meeting-summarizer/memory/lfm3-1.7b-screen.md)

### Inferences (recommendation, not a sourced fact)
| Need | Choice | Why |
|---|---|---|
| SFT up to ~16k tokens | TRL or existing `lfm3_sft.py` | same library family as vendor pins; custom loop already works |
| SFT beyond 16k, up to 98k | existing custom loop with `--memeff` | no framework found with evidence at this length |
| DPO | TRL DPOTrainer, or local script | start at vendor beta 0.1; LR is contested, 2e-5 vs 1e-6 or below |
| On-policy RL, judge reward | TRL GRPO + Transformers generation, async judge | documented remote reward; no vLLM dependency |
| Later, high-throughput RL | revisit OpenRLHF/verl after vLLM PR 64959 merges | speed gain only then |
| Export | merge, `conversion/lfm3.py` on current llama.cpp, Q4_0 | upstream route |

GRPO starting point copied from the vendor: r=32/alpha=64, LR 1e-5, beta 0.04 (TRL's default is 0, which the notebook explicitly overrides), 8 generations, temperature 1.0. Changes needed for this task:
- `max_completion_length` near 700 rather than 256, given the target median of 438-487 tokens with a maximum of 774.
- A length term in the reward, following Liquid's published idea; coefficient unknown.
- Explicit checks on prompt truncation and EOS (id 124900, from config), the two silent failures seen locally on TRL 0.24.

Rough memory check: an 8-generation group needs 8 KV caches at 12.3 KB/token, about 1.6 GB at 16k and 9.6 GB at 98k in BF16. KV is therefore not the limit at 16k; the backward pass over the full prompt is. Generation and judge calls will be the time cost. Group-shared prompt prefill would help but I could not confirm TRL provides it.

### Gaps
- No published throughput for LFM3 GRPO at 16k+ prompts; the first run has to measure it. Vendor run time for the 8k-prompt notebook was not recorded in what I read.
- No evidence that any of these choices improves contradiction rates on summarization; existing local results on SFT and DPO are mixed or null, and GRPO is untested on this model and task.
