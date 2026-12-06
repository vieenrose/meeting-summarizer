# Prime8 Day 4 official harness (day4e freeze)

Backed up from scratch (`~/.cache/v8_exp1a/harness`, `v8_exp3/harness`, `v8_day4g`). Not a CI suite; paths inside scripts point at AIW (`/media/big-disk-2`, `~/.cache/v8_*`).

- `eval_askengine_tflite.py`, `askengine_reward.py`, `build_askengine_rl_data.py`: RAG QA eval / reward / data build.
- `dev_rag_20.json`: **official dev20 gold (corrected, adopted by owner 2026-12-06)**. Only value change vs the original: `dev20_zh_s_02` gold `6310` → `6301` (and the alternate spelling `約6310億元` → `約6301億元`), because cited chunk `[[5]]` says 「六千三百一」 = 6301. Added annotations: `note` on `dev20_zh_s_02` and `dev20_zh_2h_01`, `exclude_from_rank: true` on `dev20_en_ans_01` (answer outside retrieval window, all candidates fail) and on `dev20_zh_2h_01` (cited chunk `[5]` does not support part 2 of the expected answer; kept as diagnostic, its final status stays an owner decision). `dev_rag_20.original.json`: the previous gold, kept for provenance; scores quoted before 2026-12-06 used it.
- `merge_day4e.py`, `merge_and_quantize_v8.py`: merge LoRA + quantize to split tflite.
- `bf16_server.py`, `run_bf16_check.py`, `false_abs.py`: bf16 reference check and false-abstention audit.
- `proxy/`: repaired `ans_fact_ok` proxy (24 unit tests). The proxy is **not** a release gate (kappa 0.649 < 0.85).

## Added with the day4e freeze
- `genealogy/`: scripts that produced the frozen candidate (`build_pairs.py` → `stage4e_dpo.py` DPO LoRA, `run_check_4e.py`, `title_spot*.py`).
- `labels/`: the 105 human-labelled RAG cases (Exp-2b) and Exp-3 recomputation; the only human ground truth available to calibrate a gate.
- `notes/`: day4e report, freeze handoff, Exp-1/2/3 reports. `numguard.py` is deliberately **not** in the repo (guard killed by its own criteria: 0 corrections, p95 4.82 s → 9.82 s, 9.7 % false re-queries); only its reports are kept.

## Official factuality rule: Mixed (owner decision, 2026-12-06)
**Strict on numbers and units, tolerant on wording and synonyms** (titles, paraphrases, near-synonyms such as 完工設節點查核 / 完工階段查核 are accepted). This is the rule of the validated Hydrogen judge rubric. The automatic proxy (`proxy/`) still agrees with human labels only at 86.8 % / κ 0.649 and **remains not a gate**; only the semantic judge applies the Mixed rule.
