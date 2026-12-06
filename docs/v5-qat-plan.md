# v5 QAT round: g0m on Google's mobile grid (GPTQ int4 + QAT) for LiteRT-LM + ML Drift

2026-11-16. User directive: target engine = LiteRT-LM + ML Drift (GPU); deliver the final candidate g0m (Bolt 4GB + psent3n)
as GPTQ int4 **with QAT**. Reviewed 2026-11-16 (verdict: no-go as drafted); §5 holds the revision, which overrides §2–3 where they differ.

## 1. Facts measured so far

- Graph `g0m4.dir/Section10…prefill_decode.tflite` (Google E4B mobile graph, weights injected): 258 INT4 + 85 INT8 per-row
  weight tensors, **783 scalar INT8 activation tensors**, 253 QUANTIZE / 343 DEQUANTIZE ops around 344 FULLY_CONNECTED.
  The activations are static int8 in the graph itself. Assumption A1: ML Drift, like the TFLite GPU delegate, runs floats
  but **emulates** each QUANTIZE/DEQUANTIZE (clamp + round), so the int8 activation grid applies on GPU too. Not verified on device.
- Val loss, agent rows (35 segments ≤ 4k tokens): float g0m 1.124; int8 activations + float weights 1.761;
  GPTQ int4 `mobile4` 2.019 (int8 act) / 1.637 (float act); `mobile4r` (MLP row scales recomputed) 1.903 / 1.457.
- dev+ contradicted (q38, 2 seeds), all through llama.cpp GGUF = **float activations**: Q4_K_M 23–25 / 9–10 / 6–7 %
  (dpivod / dpali / dpa4); mobile-grid PTQ variants 15–43 %. So the dev+ gap measured so far is a weight-grid gap
  (and the GPTQ was calibrated with int8 activations in the loop, then run without them).
- SFT on gold targets degrades Bolt (closed rounds); DPO rounds were null. The only thing to learn here is "be g0m again".

## 2. Method

Self-distillation QAT, LoRA on the integer grid (existing `distill/sft_mobile_qat.py` machinery, long-context recipe of
`distill/dpo_long.py`).

- **Student**: `/dev/shm/g0m_mobile4r` (GPTQ init, same tensors/bit widths as Google's graph; MLP row scales recomputed).
  Trainable: LoRA r=16 on the 7 linears × 42 layers; forward weight = clamp(round_STE(int + BA/s)) · s (weight fake-quant on),
  `srq_ste` int8 on input and output activations of every wrapped linear (as the graph does).
  Plus **learned activation scales** (LSQ): one log-multiplier per input/output activation scale of the wrapped linears
  (588 scalars), lr 10× lower; they are graph constants the injector already rewrites.
- **Teacher**: float g0m HF weights (`/home/luigi/models/v5g0m/hf`), top-32 log-probs at every answer position, stored once.
- **Rows**: training pool parts (296 parts of `data/v5/n32k/{moneyshow,aishell4,alimeeting,ivod,ivodL60k}`, 12–32k-token
  prompts), exact deployment prompt (compact format, no lists handled downstream), answer = g0m Q4_K_M's own output
  (plan line + summary + `<turn|>`), T 0.2, seeds 1–2 → ~590 rows. Held out by meeting: 24 meetings for val.
  No dev / dev+ / test meeting is used.
- **Loss**: 0.7 · CE(teacher top-32 renormalised, student) + 0.3 · CE(teacher's sampled token). Answer positions only.
- **Memory / gradient**: prompt prefix run without gradient in 2k chunks into the KV cache (fake-quant active), answer with
  gradient in 500-token chunks. Known limit: gradient flows through answer positions only (cosine 0.67–0.80 vs exact at
  8–16k in the DPO work). Optional arm B if arm A leaves a gap: add KD on one random 512-token window of the prompt with
  exact backprop through a 2k chunk (teaches the prompt-encoding path under quantisation).
- **Schedule**: lr 1e-4 (LoRA) cosine, accum 8, 2 epochs (~150 steps), checkpoints every half epoch. ~2–3 h/epoch on one GPU.

## 3. Gates (in order, stop at the first failure)

- G1 (PyTorch, held-out val rows, minutes): KD loss and CE with int8 activations ON and OFF, for the float teacher,
  `mobile4r` (start) and each QAT checkpoint. Pass: gap to the float teacher closed by ≥ 60 % in the ON mode and no worse
  than the start in the OFF mode.
- G2 (dev+, llama.cpp GGUF with the same integers = float activations, 2 seeds, dpivod / dpali / dpa4, same q38 judge,
  `--strip-titles`, no lists): contradicted within +2 pts of g0mc Q4_K_M per set and format compliance (rd_shape) equal.
  This is the number comparable with everything measured so far; it does not test int8 activations.
- G3 (int8 activations for real): inject into the `.litertlm`, host LiteRT-LM (XNNPACK, the int8 path) on a dev+ subset
  (12 parts) with the same judge; then A53 / Note10+ with ML Drift: output sanity vs host on 2 prompts, speed, memory
  (memory guard on; known risks: Note10+ GPU init OOM for E4B fp32, A53 5.5 GB + swap at 22k for E2B fp32).
- Selection on val loss + dev+ only. The frozen test is not touched; its verdict concerns the Q4_K_M build.

## 4. Open questions for the reviewer

1. Is A1 right (ML Drift emulates the int8 activation quantisation), or does it strip QUANTIZE/DEQUANTIZE?
   If stripped, train with activation fake-quant OFF?
2. Answer-only gradient: enough for QAT, or is arm B (prompt-window KD) needed from the start?
3. LSQ on activation scales: worth it, or keep the calibrated scales?
4. Better published recipe for LoRA-on-grid QAT of a 4B model with ~600 long rows (EfficientQAT block-AP, BitDistiller
   CAKLD, LLM-QAT data-free)? Anything cheap that should replace the loss above?
5. Leakage or protocol errors in §2–3.

## 5. Revision after the independent review (2026-11-16)

**Engine (read from github.com/vieenrose/PrimeMinutes, branches `android` / `ios`).** The app runs `mfa::Engine` on libLiteRt 2.1.6.
Backend 0 = CPU, XNNPACK + the fused int8 attention graph (the only one offered: `Backend.offered = listOf(CPU)`, app decision
2026-10-13); backend 1 = GPU, ML Drift, fp32, the non-fused graph. Both read the same integers and the same static int8
activation scales.

**A1 is settled (host).** `/dev/shm/a1/{base,mod}.litertlm`: activation scales ×64 on the FULLY_CONNECTED inputs of layers 16–24
wreck the output on `--backend gpu` exactly as on `--backend cpu`; the reference stays correct on both. The GPU backend emulates
the int8 activation grid, so one checkpoint trained with activation fake-quant ON serves both backends, and the old G2
(GGUF = float activations) tested a model that is not shipped.

**Method changes (`distill/qat_long.py`, class `QL`).**
- Latent weight in float32, rounded integers cached once per optimizer step (bf16 lost the 0.5 step for |int| ≥ 64).
- What can actually move: one learned gain per weight row scale (integers untouched, exact at export) and one learned gain per
  int8 activation tensor of the graph (q/k/v input tied, gate/up input tied), lr 2e-3; LoRA r=16 on the grid at lr 1e-3 with
  the fraction of flipped integers logged (a round whose flips stay < 0.1 % learns through the scales only).
- Prompt path supervised from the start: KD on a 384-token window of the prompt (128 lead-in tokens, gradient through the
  block, deterministic window per row), weight 0.5, besides the answer positions.
- KD = CE to the teacher's top-32 + a "rest" bucket; hard-label weight 0.1. accum 2, 2 epochs (≈ 500 steps).
- Export: `export_mobile.py --lora … --scales qat_scales.safetensors` (LoRA merged on the original grid, then the scales).

**Gates (replace §3).**
- G0 parity: PyTorch simulator (activations ON) vs host LiteRT-LM CPU on 5 prompts, greedy, same integers. The simulator models
  588 of the graph's 783 int8 tensors; if the outputs diverge early, selection on PyTorch val is not trusted and G1/G3 move to the engine.
- G1 (val rows, held-out meetings): KD in the shipped mode (activations ON) only; pass = gap to the float teacher closed by ≥ 60 %.
  Checkpoint selection on val KD alone.
- G3: dev+ once for the selected checkpoint, through the int8 path (simulator if G0 holds, else host engine), 2 seeds,
  `eval/dp_boot.py` paired criterion vs g0mc Q4_K_M; then the phone: fused CPU engine (speed/memory already measured for the
  graph: A53 32k 12.4 / 1.33 tok/s, 2.83 GB), GPU backend only as a sanity check with the memory guard.
- The frozen test stays out of this round.

## 6. G0 findings and round 1 (2026-11-17)

- G0 parity (teacher-forced top-1 agreement with the host engine, 5 prompts): Google's own checkpoint 90–91 %, Bolt `mobile4` 56–62 %.
- The graph stores K (after RoPE) and V in **int8 KV caches** with static scales carried by the checkpoint (`k_cache_scale` /
  `v_cache_scale`); HF ignores them. Emulated, layer 0 of Bolt matches the graph op by op (cos 1.000, was 0.975). Its error is
  about the same for Google and Bolt (V: 2.6 % vs 5.7 % relative, K ≈ 1.4 %; the three 0.0011 K scales clip ~3 % of values in both),
  so it is modelled (`KV_FQ=1`, default, in `distill/qat_long.py`) but does not explain the gap: val KD 1.804 → 1.826.
- `per_layer_model_projection` is int8 in the graph (scales calibrated by the injector) and float in HF: emulated in the parity harness only.
- Remaining Bolt divergence grows along the stack (hidden-state cos 0.998 at layer 4, 0.95 at 16, 0.92 at 18; Google 0.98 at 20)
  with no single faulty op. Working hypothesis: a non-QAT model amplifies rounding differences; to be checked on the QAT checkpoint
  (parity must rise towards Google's 90 %, otherwise selection moves to the engine).
- Smoke test (6 steps): val KD int8 1.80 → 1.63. Round 1 started 01:52: `--epochs 2`, 522 steps, GPU0, out `/dev/shm/qat/r1`.

### Round 1 result (2026-11-17)

- G1 passes: step 522 selected on val KD (activations ON) 0.8821; start 1.83, float teacher floor 0.3178 → 62.6 % of the gap closed.
  Export `/dev/shm/qat/r1/m_step522` (+ `.litertlm`), PLMP scales `0.042579,0.29126` (same as step 392).
- G0 parity rises with QAT, as the hypothesis said: step 130 85.0 %, step 392 88.9 %, **step 522 90.5 %** (721/797) = Google's own level.
  Selection on the PyTorch simulator is therefore trusted.
- The int8 path is chaotic: a 1e-7 perturbation of one hidden state moves the final logits by up to 7.6. Simulator and engine cannot agree
  token by token over a long generation; they are equivalent in distribution. G3 is run through the simulator at T 0.2, 2 seeds, like the reference.
- G3 harness: `eval/sim_int8_server.py` (OpenAI-compatible, llama.cpp sampler chain, GBNF through xgrammar; pitfall: xgrammar 0.2.6 mis-handles
  negated character classes → `neg_class` / `to_xg`) driven by `scripts/v5_dp_sim.sh`. GPU cost at 32.7k prompt tokens (RTX 5090):
  no weight cache 21.8 GB peak, prefill 14 s, decode 5.4 tok/s; `--cache-w` (all dequantized weights) OOM; `--cache-w-gb 8` 29.1 GB, decode 6.3 tok/s,
  identical output; on OOM the server drops the cache and retries once. One request at a time → one seed per GPU, ~2–3 h for the 128 dev+ parts.
- Arm B (run on GPU1 in parallel) was lost: stopped at step 130 for the q38 judge before its first checkpoint. Not rerun unless G3 fails.
- Deployment gap to report with G3: the phone engine has no grammar; the simulator runs the GBNF grammar like the Q4_K_M reference.
- Bar for G3 (`eval/dp_boot.py`, paired vs g0mc Q4_K_M, `reports/v5_contr_lu/g0mcNL-n32k-dp{a4,ali,ivod}-s1..4.json`); then A53 / Note10+ (fused CPU engine).

### G3 reading, fixed 2026-11-17 04:41 (generation running, nothing judged yet)

- Judge: `scripts/v5_dp_contr.sh qat522` (q38, line-bounded units, titles not judged), then
  `python3 eval/strip_lists.py qat522-n32k qat522NL-n32k dpivod dpali dpa4 --seeds 1 2` (same cut as the reference).
- Read: `CONTR=reports/v5_contr_lu SETS=dpivod,dpali,dpa4 REF=g0mcNL-n32k python3 eval/dp_boot.py qat522NL-n32k`
  (seeds 1–2 of both arms), and once more with `ALLREF=1` (4 seeds of the reference) as a sensitivity reading.
- Pass (non-inferiority of the mobile-grid build to g0mc Q4_K_M): Δ contradiction rate ≤ +2 pts (point estimate, the threshold of the
  former G2) **and** per domain the +3 pt flag of `dp_boot.py` (upper CI bound for ivod and ali, point estimate for a4) **and**
  unsupported ≤ +1 pt **and** length within ±10 %. Contradicted / 1000 chars and the shape lines of `reports/v5_dp.txt` are reported.
- Δ between +2 and +3 pts with the per-domain flags passing: reported to the user as "close", no automatic decision.
- Fail: arm B (`qat_armB.sh`) is rerun; no other reading, threshold or filter is tried on these outputs.
- Meetings with an empty or failed part are counted and reported, not replaced.

### Deployment reading on the real engine, fixed 2026-11-17 04:44 (before any output)

- `scripts/v5_dp_engine.sh qat522eng …`: step 522 through the phone's engine on the host CPU (fused graph `m522_fused_m65537.tflite`,
  `mfa_engine`, int8 kernels), **no grammar**, engine sampler (T 0.2, top-k 64, top-p 0.95, no DRY / repeat penalty), same prompts as G3,
  dev+ seed 1 (128 parts), judged and read with the same commands as G3 (`qat522engNL-n32k`).
- Secondary: it does not decide G3. It measures the deployment gap (grammar + sampler + real kernels) against the simulator run:
  format validity (`rd_shape.py`), length, contradiction, unsupported. A gap above +2 pts or invalid outputs above 5 % ⇒ the phone app
  needs a format guard (grammar or post-filter) before release; reported to the user either way.

## 7. Results of round 1 and the mixed-precision round 2 (2026-11-17)

- **G3 round 1 fails** (simulator, dev+, 105 meetings): step 522 contradiction 35.5 % vs g0mc 13.4 % (+22 pts [+19, +25]), unsupported +6.6,
  length −21 %. Engine reading (phone engine on the host CPU, no grammar): 39.5 % vs 12.5 % (+27 pts), unsupported +11.6, length +42 %,
  repetition loops. Cause kept: int8 activations on a non-QAT-friendly grid; the int2 embedding tables of `mobile4` made it worse.
- **Precision rule (user 2026-11-17)**: tensors offloadable to storage (embed_tokens, embed_tokens_per_layer) follow Bolt's Q4_K_M GGUF
  (int8, one scale per row); everything resident in RAM (all linears, untied lm_head, per_layer_model_projection) goes through GSQ + RCO,
  budget ≈ 2.5 GB = 4.31 bits average. Grid `/dev/shm/g0m_rco` (`distill/rco_grid.py`): 251 int4 modules, 93 int8.
- **Control C** (val KD, same rows as QAT): RCO grid 1.29 with int8 activations, 0.50 with float activations → the activations, not the
  weights, carry most of the loss.
- **Control B / injector**: `distill/inject_mixed.py` rebuilds the flatbuffers (sections > 2 GB, int8 per-row tables); round trip on
  `g0m_mobile4r` bit-exact. RCO on Note10+ (fused CPU engine, 4 threads): 4k prefill 55.9 / decode 5.0 tok/s, peak 3.18 GB;
  32k 20.3 / 2.04 tok/s, peak 3.19 GB (Bolt reference 18 / 2.1 tok/s, 2.90 GB) → real time holds, +0.3 GB.
- **Control D** (RCO grid, dynamic per-token int8 activations, no QAT; simulator): contradiction 17.3 % vs 12.5 % (+4.8 pts [+2.8, +6.8]),
  unsupported +3.8, length −1.4 %; per domain a4 +7.3, ali +4.9, ivod +3.8 → fails, but 4–5× closer than round 1.
- **QAT round 2** on the RCO grid: val KD int8 1.29 → 0.95 (step 130) → 0.91 (261) → **0.761 (522)** (r1 ended at 0.88).
  Merged `/media/big-disk-2/qat_r2/m_step522` (21.5 % integers changed, 774 scales). G3 r2 running (`qatr2`, GPU0).

### Mixed activations (arm FA1), reading fixed 2026-11-17 14:20 before any output

- Arm `rcofa1`: RCO grid without QAT, dynamic int8 activations everywhere except `mlp.down_proj` (inputs and outputs float;
  `eval/sim_int8_server.py --act dyn --float-act 'mlp\.down_proj$'`). Rationale: LiteRT's XNNPACK has f32 × int4/int8-weight kernels
  (`f32-qc4w`, `f32-qc8w`); weights stay compressed, only the down_proj activation buffers grow (tens of MB, chunk-sized).
- Same judge, cut and read as G3 (§6), seed 1, bar g0mcNL-n32k. Pass = same rule as G3.
- Pass ⇒ check on the Note10+ that LiteRT keeps the weights compressed with float activations (RssAnon), then speed at 32k;
  too slow ⇒ fewer float modules, chosen by per-layer sensitivity in the simulator. Fail ⇒ wider float set (o_proj, then all attention),
  then the user's fallback: g0mc Q4_K_M through llama.cpp.

### 7.x Host test: float activations in stock LiteRT (2026-11-17)
FC 8192×8192, 4 threads: fp 50.9 ms / 549 MB; weight-only int4 + float act 156.5 ms / 352 MB (weights dequantised to float in RAM); dynamic int4 (int8 act) 2.1 ms / 102 MB.
⇒ FA1 as measured in the simulator is not deployable on stock LiteRT without a custom kernel (mfa::Engine). Weight-side alternative: SmoothQuant on down_proj inputs folded into up_proj (`distill/smooth_grid.py`, arms rcosq05 vs control rcortn, dynamic int8 everywhere).

### 7.y FA1 verdict (2026-11-17 19 h)
rcofa1 (RCO grid, dynamic int8, down_proj activations float): contradiction 18.62 % vs g0mc 12.50 %, +6.11 pts [+3.95, +8.24], unsupported +3.4, length +0.2 %; fails every domain (a4 +8.4, ali +6.0, ivod +5.5). Not better than control D (+4.79, all dynamic int8) → down_proj activations are not the residual loss under dynamic int8. Next diagnostic: same grid with all activations float (`--act off`) to split weight grid vs activations. G3 r2 (QAT r2) on ivod: +18.7 pts → fails; ali/a4 re-judge pending (first judge pass ran with q38 down, all verdicts unparsed).
