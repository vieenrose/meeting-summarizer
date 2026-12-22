> **存檔（2026-12-22）：** 五模型版 Radar 2 報告（自 reports/radar2_report.md，commit d7d15d02）。下文的 docs/img/radar2.svg/png 即本資料夾的 [img/radar2_5models.svg](img/radar2_5models.svg)；產生腳本為同一 commit 的 scripts/radar2.py。

# Radar 2 report (251 Gemini Web judging replies)

Judge: Gemini Web Task Hydrogen (`reports/v5_contr_hydroW`). Inputs: `~/.cache/v6_radar_replies/replies_251/` (251 files).
**Parsed 251/251, unparsed replies 0, unparsed units 0** (12,220/12,220 reply units match cache.jsonl; per-run reports have 0 `unparsed` rows).
Replies per arm: Prime4 67, Google Gemma 4 E4B Mobile（原版） 78, Prime6-3.5GB 61, Nvidia Nemotron 3.5 Bolt 4GB 45.

## 4-arm (+Prime6-2GB) comparison (3-set mean over msdev, q12, ali20)

| arm | units | contr % | chars/contr (3-set) | contr/1000ch | unsupported % | d3 | unparsed |
|---|---|---|---|---|---|---|---|
| Prime4 | 3572 | 9.04 | 345 | 2.90 | 0.12 | 0.6940 | 0 |
| Google Gemma 4 E4B Mobile（原版） | 4246 | 9.17 | 358 | 2.79 | 0.29 | 0.6197 | 0 |
| Prime6-3.5GB | 3016 | 7.64 | 449 | 2.23 | 0.14 | 0.6980 | 0 |
| Nvidia Nemotron 3.5 Bolt 4GB | 1409 | 14.49 | 310 | 3.22 | 1.21 | 0.5930 | 0 |
| Prime6-2GB | 3268 | 14.37 | 225 | 4.44 | 0.56 | 0.6145 | 0 |

Definitions: contr % = contradicted units / judged units; chars/contr = 1000 / (contradictions per 1000 chars of judged sentences); d3 = 3-set mean from the d3 logs (Prime4 .692/.744/.646, Google Gemma 4 E4B Mobile（原版） .602/.653/.604, Prime6-3.5GB .677/.682/.735, Nvidia Nemotron 3.5 Bolt 4GB .526/.619/.634).
Prime6-2GB (LiteRT): d3 0.6145 (msdev 0.5990, q12 0.5417, ali20 0.7027), crit2 53/54, crit7 54/54 (`/media/big-disk-2/bolt/tmp/p62gb_lt/lt_s12.log`, `runs/student/ltP62GBML07Gm6NL-n32k-*`). Hydrogen verdicts: 67 lots (`reports/v5_contr_hydroW/p62gb_verdicts.json`, 3,268 units, 0 problems; `minor` counted as supported): contr/1000ch 5.38 / 4.26 / 3.67 (msdev / q12 / ali20), unsupported 0.78 / 0.61 / 0.31 %. Radar 2 crit 3/6 are measured on the Galaxy A53 (`SM_A5360`, 8 GB, 4 threads; cold 4k: Prime6-2GB VmHWM 1.913 GB, prefill 30.4 tok/s). The Galaxy Note 10+ figures (RAM 1.96 GB at 4k, prefill 36.5 tok/s) are a separate measurement, shown in the Note 10+ table of the README.

Caveat: chars/contr uses this script's definition (judged sentence chars incl. citations); it is lower than the constants in `scripts/readme_radar.py` (C1K, older judge runs), so compare within this table.

## Files
- Per-run verdicts: `reports/v5_contr_hydroW/*.json` (+ `cache.jsonl`), metrics `reports/v5_contr_hydroW/radar2_metrics.json`
- Scripts: `scripts/radar2_metrics.py`, `scripts/radar2.py`, `scripts/radar2_crit2.py` (plus tooling copied untracked from master: `eval/judge_hydrogen.py`, `eval/gw_tool.py`, `scripts/readme_radar.py`)
- Chart (5 models, zh-TW): `docs/img/radar2.svg`, `docs/img/radar2.png`. All five models are closed polygons. Nvidia Nemotron 3.5 Bolt 4GB crit 3/6 use the A53 `mfa_engine` run (`bolt_fused_m65537.tflite`, 3,599 tokens: VmHWM 2.598 GB, prefill 27.2 tok/s), the same runtime as Prime4; its official stock graph is capped at 2048 tokens. Google Gemma 4 E4B Mobile（原版） OOM-rebooted the A53 at 4k, so crit 3/6 have no value: they are drawn at the centre (✕, labelled OOM) to mean "cannot run", not a measured score, and they do not enter the per-axis min-max scale.
