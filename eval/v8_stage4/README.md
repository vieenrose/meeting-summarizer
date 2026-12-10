# Prime8 `g2_stage4` — steps 4.4–4.5 (Span-LN-DPO + 7-gate suite)

Not a CI suite: paths point at the AIW training host (`/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4/`). Runtime copies live in `step44_45/`.

| Script | Role | Hardware |
|---|---|---|
| `mine_stage4_pairs.py` | rollouts (greedy + T0.55×4), Spark audit, Carbon repair prompts (≤160 KB batches + manifest), 12 anti-bare-cite pairs, assembly of `g2_span_lndpo_288_v4.jsonl` (120 repair + 96 Spark-gated + 32 RAG_ABS + 24 RAG_ANS_CITE + 16 TITLE, zero-overlap asserted) | `rollout` GPU, rest CPU |
| `precompute_stage4_logprobs.py` | per-token `ref_logprobs.pt` (r5_sft) and `g1_v4_logprobs.pt` | 1 GPU |
| `train_span_lndpo_v4.py` | Span-LN-DPO + quadratic g1_v4 KL barrier, 36 steps, ckpts 18/24/30/36, PLE frozen (516 LoRA tensors) | 1 GPU (`--dry-run`: CPU) |
| `eval_stage4_7gates.py` | 7 gates under `dry_mfa_v3` + `BriefStructGuardV3`; Hydrogen prompts packed for the winner only, 0 Bridge dispatches | 1 GPU (`--dry-run`: CPU) |
| `test_stage4_pipeline.py` | CPU unit tests | CPU |
| `overlap_scrubber.py` | vendored zero-overlap scrubber (`load_all_exclusions`/`assert_strict_zero_overlap`, non-empty exclusions required; from AIW `stage4b_sft.py`) | CPU |

```
CUDA_VISIBLE_DEVICES="" python3 -m unittest -v eval/v8_stage4/test_stage4_pipeline.py
```

Loss: `-logσ(β[Σw_w·Δ_w/Σw_w − Σw_l·Δ_l/Σw_l]) + λ·NLL_u + 25·max(0, KL̂(θ‖g1_v4) − 0.075)²`, with difflib span weights 5.0 (repaired/erroneous tokens) vs 1.0, RAG_ABS prefix weights 3.0 (t<10) / 0.5, β=0.25, LR 1.2e-6, stratified batches of 16 (12 BRIEF + 2 RAG_ABS + 1 RAG_ANS_CITE + 1 TITLE). The batch-level barrier is non-linear, so the trainer uses a two-pass exact gradient (no-grad pass → per-token coefficients → backward of Σcoeff·logp).

## Gate notes (review P1-2/P1-3)

- **G6 `ans_fact_ok` is advisory, not hard-gated.** `ans_exact_cite_ok` and `abs_ok` remain hard
  gates; the repaired `ans_fact_ok` proxy (kappa 0.649 < 0.85, per `eval/v8_day4/README.md`) is
  reported as `g6_fact_advisory` (`pass`/`below-min`/`missing`) in the report line. A missing fact
  score is reported `missing`, never counted as a pass.
- **G5 KL direction:** forward KL `KL(g1_v4 || student)` on greedy `g1_v4` continuations
  (`F.kl_div(log q_student, p_g1)`), threshold `KL_MAX = 0.0790` nats/token applies to that direction.
  The training barrier is a different quantity: reverse-KL k3 proxy `KL(student || g1_v4)` on pair
  tokens (`train_span_lndpo_v4.kl_k3`), kept as a cheap proxy — the barrier staying off does not
  guarantee G5 passes.
- **Overlap check is mandatory:** `assemble_pairs(..., overlap_check=None)` runs the vendored
  `strict_overlap_check` by default; only tests pass an explicit mock. `--clean-weight-repair` default `0.15`, `--clean-weight-spark` default `0.20`
  (Carbon binding W_CLEAN arbitration; `U_OTHER=0.50`, lam repair `0.35` / spark `0.25`).
  Legacy `--clean-weight`, when passed explicitly, overrides the repair weight only.
