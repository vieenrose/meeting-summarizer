# Prime8 `day4e` — freeze notes (2026-12-06)

**Status: frozen by owner arbitrage. Not a passed release gate. Not published to Hugging Face; sha256 manifest pending owner OK.**

## Artifact
- `model_split_lm_v8_d4e.tflite` — 2,661,121,280 B
- sha256 `35a131e2c45cb58566105af89bf2728ecb68fe3a96ec688322e7fce43016fe67` (re-verified 2026-12-06)
- Lineage: Bolt bf16 base + DPO LoRA (13 pairs, 34.9 M trainable params, 6 steps); K = 31,735 ids; 0 NaN/Inf on 2,077 tensors.

## Numbers (Hydrogen single scale, 12 judgements × 14 answerable `dev20` items, host-side `.tflite`, not on device)
- Exact `[[k]]` citations 12/14 = 85.7 % (12/13 = 92.3 % without broken gold `dev20_en_ans_01`).
- Correctness 12/14 after the gold fix (`dev20_zh_s_02`: gold 6310 vs transcript 6301; all six candidates were penalised). Do not quote 11/14.
- Check A 7/7, Check B-11 7/7 (EN 2/2), abstention 6/6, false abstention 4.8 %, 0 loops / timestamp leaks / bleed.

## Known limits
- Lock-128 never built → Carbon stop criterion not evaluated.
- Correctness proxy not a gate (86.8 % agreement, κ 0.649 vs 92 % / 0.85).
- Judge is a model, not a human, and did not review the gold fixes.
- Numeric guards abandoned (engine: no chunk info; caller: 0 corrections, p95 4.82 → 9.82 s).
- Mobile RAM/speed for Prime8 `day4e` unmeasured.

## Owner decisions (2026-12-06, item 90)
- **Factuality rule: Mixed** — strict on numbers and units, tolerant on phrasing/synonyms (Hydrogen judge rubric). The proxy is still not a gate.
- **Corrected dev20 gold adopted as official** (`eval/v8_day4/dev_rag_20.json`; only value change `dev20_zh_s_02` 6310 → 6301; previous gold kept as `dev_rag_20.original.json`). Numbers quoted before this date used the original gold.
- **HF publication of `day4e`: later** (no upload, no sha256 manifest now).
- **PR #6 stays open** until the Prime6-2GB Radar 2 update is folded in.
- Still open: fate of `dev20_zh_2h_01` (currently flagged `exclude_from_rank`, diagnostic only).

Details: `eval/v8_day4/` (harness, genealogy, labels, notes).
