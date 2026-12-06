# Prime8 Day 4 official harness (day4e freeze)

Backed up from scratch (`~/.cache/v8_exp1a/harness`, `v8_exp3/harness`, `v8_day4g`). Not a CI suite; paths inside scripts point at AIW (`/media/big-disk-2`, `~/.cache/v8_*`).

- `eval_askengine_tflite.py`, `askengine_reward.py`, `build_askengine_rl_data.py`: RAG QA eval / reward / data build.
- `dev_rag_20.json`: official dev20 gold, **unchanged**. `dev_rag_20.corrected.json`: Exp-3 copy (fixes `dev20_zh_s_02` 6301 vs 6310, `dev20_zh_s_06` gold_facts). Reinstating it as official is an open owner decision.
- `merge_day4e.py`, `merge_and_quantize_v8.py`: merge LoRA + quantize to split tflite.
- `bf16_server.py`, `run_bf16_check.py`, `false_abs.py`: bf16 reference check and false-abstention audit.
- `proxy/`: repaired `ans_fact_ok` proxy (24 unit tests). The proxy is **not** a release gate (kappa 0.649 < 0.85).

## Added with the day4e freeze
- `genealogy/`: scripts that produced the frozen candidate (`build_pairs.py` → `stage4e_dpo.py` DPO LoRA, `run_check_4e.py`, `title_spot*.py`).
- `labels/`: the 105 human-labelled RAG cases (Exp-2b) and Exp-3 recomputation; the only human ground truth available to calibrate a gate.
- `notes/`: day4e report, freeze handoff, Exp-1/2/3 reports. `numguard.py` is deliberately **not** in the repo (guard killed by its own criteria: 0 corrections, p95 4.82 s → 9.82 s, 9.7 % false re-queries); only its reports are kept.
