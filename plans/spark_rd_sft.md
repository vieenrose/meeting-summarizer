# Spark RD SFT (2026-11-09, draft for independent review)
Goal: Spark-X2.6 1.7B one-pass summariser (zh-TW + English, 2-3 h) with readable output (issue #1): topic sections + 決定/待辦, length 400 + 600 chars/h cap 2200. User: readability wins over length when they conflict. Must not raise contradiction, on MS-dev/q12/ali20.
Base: merged-dpo2 (last model that stops; dpo3 hits the 3000-token cap in 36/42 dev sessions).
Targets (scripts/spark_rd_targets.sh, distill/rd_regroup.py, distill/rd_filter.py): union of the q38-supported sentences of 8 dpo2 samples per training session, regrouped by local Qwen3.8-27B into sections, code gates (no new anchor/number, 3-6 topics, length), then sentences flagged by q38 or by Haiku deleted without rewriting.
Pilot (19/24 sessions kept): Haiku after q38 filter contradicted 6/8/16 %, unsupported 13/6/11 %; final Haiku readability ~3.0/5 (dpo3 1.0-1.6); length 0.50-0.66x target; IVOD 5-min window coverage 0.23.
Train: SFT LoRA on PROMPT_PROSE_RD -> target, ~180 sessions, EOS in the loss, lr 5e-5, 2 epochs, 2 GPUs if free. Then a second session runs on-policy DPO with spark_dpo_pairs2.py and --eos-w (plans/spark_dpo5.md).
Eval: 3 dev sets: capped share, q38 + Haiku contradiction, coverage, readability, chars/target. Bar E4B OPD 11/12/12 %, coverage .83/.98/.98.
Known risk: prior SFT on teacher outputs degraded (imitated numbers/attributions); targets here use only the student's own confirmed sentences.
Open: prompt asks L+-100 chars but targets are ~0.6 L.
