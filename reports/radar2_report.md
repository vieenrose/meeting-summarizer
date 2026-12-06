# Radar 2 report (251 Gemini Web judging replies)

Judge: Gemini Web Task Hydrogen (`reports/v5_contr_hydroW`). Inputs: `~/.cache/v6_radar_replies/replies_251/` (251 files).
**Parsed 251/251, unparsed replies 0, unparsed units 0** (12,220/12,220 reply units match cache.jsonl; per-run reports have 0 `unparsed` rows).
Replies per arm: e4b mobile ft v2 67, e4b mobile 78, Prime6-3.5GB 61, Bolt 4GB 45.

## 4-arm (+Prime6-2GB) comparison (3-set mean over msdev, q12, ali20)

| arm | units | contr % | chars/contr (3-set) | contr/1000ch | unsupported % | d3 | unparsed |
|---|---|---|---|---|---|---|---|
| e4b mobile ft v2 | 3572 | 9.04 | 345 | 2.90 | 0.12 | 0.6940 | 0 |
| e4b mobile | 4246 | 9.17 | 358 | 2.79 | 0.29 | 0.6197 | 0 |
| Prime6-3.5GB | 3016 | 7.64 | 449 | 2.23 | 0.14 | 0.6980 | 0 |
| Bolt 4GB | 1409 | 14.49 | 310 | 3.22 | 1.21 | 0.5930 | 0 |
| Prime6-2GB | 3268 | 14.37 | 225 | 4.44 | 0.56 | 0.6145 | 0 |

Definitions: contr % = contradicted units / judged units; chars/contr = 1000 / (contradictions per 1000 chars of judged sentences); d3 = 3-set mean from the d3 logs (ft v2 .692/.744/.646, mobile .602/.653/.604, Prime6-3.5GB .677/.682/.735, Bolt .526/.619/.634).
Prime6-2GB (LiteRT): d3 0.6145 (msdev 0.5990, q12 0.5417, ali20 0.7027), crit2 53/54, crit7 54/54 (`/media/big-disk-2/bolt/tmp/p62gb_lt/lt_s12.log`, `runs/student/ltP62GBML07Gm6NL-n32k-*`). Hydrogen verdicts: 67 lots (`reports/v5_contr_hydroW/p62gb_verdicts.json`, 3,268 units, 0 problems; `minor` counted as supported): contr/1000ch 5.38 / 4.26 / 3.67 (msdev / q12 / ali20), unsupported 0.78 / 0.61 / 0.31 %. Crit 3/6 measured on the Galaxy Note 10+ (RAM 1.96 GB at 4k, prefill 36.5 tok/s).

Caveat: chars/contr uses this script's definition (judged sentence chars incl. citations); it is lower than the constants in `scripts/readme_radar.py` (C1K, older judge runs), so compare within this table.

## Files
- Per-run verdicts: `reports/v5_contr_hydroW/*.json` (+ `cache.jsonl`), metrics `reports/v5_contr_hydroW/radar2_metrics.json`
- Scripts: `scripts/radar2_metrics.py`, `scripts/radar2.py` (plus tooling copied untracked from master: `eval/judge_hydrogen.py`, `eval/gw_tool.py`, `scripts/readme_radar.py`)
- Chart (Prime6-3.5GB, Prime6-2GB, e4b mobile ft v2; zh-TW): `docs/img/radar2.svg`, `docs/img/radar2.png`. Prime6-2GB is drawn as points on measured axes only (crit 2, crit 5).
