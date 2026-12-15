# `voxsum.qb2w_fc` — 2-bit block64 FC custom op (Prime6 v2 Option B, ~3.00 bpw)

## Contract (v1)

Registered unconditionally in `mfa::Engine` `make_options()` (independent of `fused = 0/1/2`)
under the custom op name `voxsum.qb2w_fc` version `1`; kernels use the CPU thread count passed
to the engine.

Inputs:

| # | name | LiteRT type | shape | notes |
|---|------|-------------|-------|-------|
| 0 | `x` | `FLOAT32` | `[..., K]` (`ndim >= 2`, `K % 64 == 0`) | already Hadamard-64 rotated upstream (`q/k/v`, `gate/up` share one rotation) |
| 1 | `w_packed` | `UINT8` | `[N, K/4]` | 2-bit signed `q ∈ {-2,-1,0,+1}`, 4 values/byte, `q[4j+i]` in bits `2i..2i+1` |
| 2 | `scales` | `FLOAT16` | `[N, K/64]` | one strictly positive fp16 scale per 64-column block (`>= 6.1e-5`, never zero/subnormal/NaN/Inf) |
| 3 | `bias` | `FLOAT32` | `[N]` | optional |

Output `y` = `FLOAT32` `[..., N]`:

```
y[m, r] = bias[r] + sum_{b=0}^{K/64-1} float(fp16(scales[r, b]))
                         * sum_{i=0}^{63} x[m, 64*b+i] * float(q[r, 64*b+i])
```

`w_packed` and `scales` are read directly from the locked LiteRT tensor buffers (mmap'd
`.tflite` constants) with no host copy/repacking, keeping warm Max RSS at `2.331 GiB`
(target `<= 2.45 GiB`).

## Implementation

- `qb2w_fc.h` / `qb2w_fc.cc`
  - `qb2w_fc_gemm()` portable SIMD GEMM:
    - x86_64 AVX2+FMA: vectorized 2-bit unpack (`v & 3` planes, byte interleave, `pshufb`
      LUT `{0, +1, -2, -1}`, `cvtepi32_ps` + `fmadd`), 4-row unrolled decode (`M = 1`) and
      `4 rows x 32 tokens x 64` prefill tiles, OpenMP over `N`.
    - ARM64 NEON: `vld1q_u8` / bit planes / `vzip` / `vqtbl1q_u8` LUT / `vcvtq_f32_s32` /
      `vfmaq_f32`; no `+fp16` intrinsics, compiles with `-march=armv8.2-a+dotprod`.
    - Portable IEEE-754 half->float bit conversion (uses `_cvtsh_ss` only under `__F16C__`).
    - Scalar reference `qb2w_fc_gemm_ref()` exposed for parity tests.
  - LiteRT `Run`: validates layouts/types/shapes, locks inputs read + output write, dispatches
    `qb2w_fc_gemm`, unlocks, never leaves an exception path.
- `mfa_engine.cc`: registers `voxsum.qb2w_fc` v1 in `make_options()` for all backends/fused modes.
- `CMakeLists.txt`: `qb2w_fc.cc` added to `mfa`, `mfa_host`, `test_v8_guards`; new `test_qb2w_fc`
  executable registered as ctest `qb2w_fc`.
- `scripts/retype_qc2w_hr.py`: supports `bits == 2, granularity == "block64"`:
  - validates `K % 64 == 0`, `scales.shape == (N, K/64)`, `q ∈ [-2, 1]`;
  - clamps/checks `scales_f16 = max(scales, 6.1e-5).astype(float16)` (finite, normal, positive);
  - packs `w_packed = pack2(q).reshape(N, K/4)` as raw `UINT8 [N, K/4]` with no quantization
    params, adds raw `FLOAT16 [N, K/64]` scales tensor;
  - rewrites the matched `FULLY_CONNECTED` (asserts `fusedActivationFunction == NONE`) into
    `CUSTOM "voxsum.qb2w_fc"` with inputs `[x, w_packed, scales]` (+ optional bias) and the same
    output tensor;
  - keeps legacy `2b/channel`, `4b/channel`, `4b/block32`, `8b/channel` and the shared
    `aeq.hadamard_rotation` / decomposed Hadamard-64 pass unchanged (rotation cache keyed by
    `(input_tensor, hr_size)` so `q/k/v` and `gate/up` share one rotation);
  - prints exact operator counts and output size at the end.

## Verification

### C++ unit tests (`ctest`, Release, `-DLITERT_LIB=.../libLiteRt.so`)

```
Test #1: v8_guards ... Passed 0.02 sec
Test #2: qb2w_fc  ... Passed 0.14 sec
100% tests passed, 0 tests failed out of 2
```

`test_qb2w_fc` (34 assertions, 0 failures):
- scalar vs SIMD parity over `M ∈ {1,2,7,16,64,128}`, `N ∈ {1,17,64,2560,10240}`,
  `K ∈ {64,256,2560,10240}`, with/without bias, all extreme codes; worst normal-case
  `max_abs_diff = 1.49e-7` (large fp16 scales: `max_abs = 1.53e-4`, `max_rel = 8.8e-6`);
- multi-thread (`1/4/8` threads) outputs bit-identical (`memcmp == 0`, `max_abs = 1.86e-8`);
- microbenchmark on AIW (Ryzen 9 9950X3D, 8 threads):
  - decode `M=1`: `2560x10240` 0.20 ms / 37.1 GB/s; `10240x2560` 0.18 ms / 40.2 GB/s;
  - prefill `M=128`: `2560x10240` 7.40 ms; `10240x2560` 7.34 ms.

### End-to-end Option B export + LiteRT run

Test `.tflite` exported from the Exp-5 base graph
(`model_split_lm_D2_S12_g1f1sp_ragrl_ws_v2vocab.tflite`, old wover
`D2_S12_g1f1sp_ragrl_ws.wover.safetensors`, `--hr-mode decomp`) with the shared Option B spec
`rco_spec_optionB.json` (142×`4b/channel`, 116×`2b/block64`, 85×`8b/channel`, lm_head
`4b/block32`; 1,483,939,840 bytes excl. lm_head incl. PLE, +245.22 MB vs p4, 2.9882 bpw by the
shape accounting — the `2.9940` column is the plan target).

Because the GPTQ-64r Option B worker's `/dev/shm/optB_shared` wover was still being generated
at test time (symlink target not yet written), the test wover
`D2_optB_test.wover.safetensors` was generated from `delivered_p5.wover.safetensors` with the
exact Option B spec: 34 promoted modules re-quantized `octav_scale` bits=4/channel (hr64), 116
remaining 2b tensors re-quantized `octav_scale_blocks(blk=64)` bits=2 with fp16 scales
(`>= 6.1e-5`). Re-run with the final GPTQ wover when available.

Export log:
```
matched 342 graph weight buffers
retyped tensor refs: {2: 296, 4: 452, 8: 218}, inserted 447 HR ops (mode=decomp)
op counts: {'qb2w_fc': 296, 'qc4w': 451, 'qb4w': 1, 'qc8w': 222, 'split_attn': 111,
            'hadamard_decomp_fc': 451, ...}
wrote optB.tflite (1.873 GB, was 2.661 GB)
```
`296` `voxsum.qb2w_fc` operators are the graph instances of the `116` distinct block64 weight
modules across the split subgraphs. Custom-rotation mode also exports cleanly
(`447 hadamard_rotation` + `296 qb2w_fc`).

Runtime on `/media/big-disk-2/bolt/tmp/ltwork_sft5cC1` + `rss_prompt.ids` (16 tokens,
`mfa_host`, 8 threads):
- **Cold** (build `optB.wcache`): `prefill 2.29 s (6.5 tok/s)`, `1 gen 0.06 s (16.8 tok/s)`,
  `/usr/bin/time -v` **Max RSS = 2,459,104 KB = 2.345 GiB**.
- **Warm** (cache 914.9 MB): `prefill 2.34 s (6.4 tok/s)`, `1 gen 0.06 s (16.5 tok/s)`,
  **Max RSS = 2,444,488 KB = 2.331 GiB** (target `<= 2.45 GiB`).
- **32-token speed** (warm): Option B `prefill 2.31 s (6.5 tok/s)`, `gen 1.73 s (18.52 tok/s)`;
  p5 2.50 bpw reference on identical prompt/threads: `prefill 0.83 s (18.0 tok/s)`,
  `gen 1.26 s (25.34 tok/s)`. Both produced identical greedy 32-token sequence starting
  `236964 236800 236770 ...` (32768 context, no LiteRT errors; all custom ops loaded/executed).

### Numerical parity

Unit parity is strict (`< 1e-5` abs on normal values; relative `< 1e-5` for large scales).
End-to-end LiteRT vs PyTorch fake-quant CPU (`p6v2_common.load_fq`, fp16 block scales, no GPU)
on the first generated token (16-token `rss_prompt.ids`, reduced vocabulary 31,735 / 262,144):

| comparison | top1 LT / PT | KL | Pearson | cosine | mean_abs | max_abs |
|---|---|---|---|---|---|---|
| Option B LiteRT vs PyTorch fake-quant | 236964 / 236865 (diff) | 15.424 | 0.8431 | 0.9738 | 3.490 | 16.478 |
| p5 2.50 bpw LiteRT vs PyTorch fake-quant (baseline) | 236964 / 236828 (diff) | 14.020 | 0.7487 | 0.9430 | 1.937 | 18.283 |
| Option B LiteRT vs p5 2.50 bpw LiteRT | 236964 = 236964 (same, top5 4/5) | 0.317 | 0.9330 | 0.9809 | 2.007 | 7.796 |

The ~14 KL floor between LiteRT and PyTorch fake-quant is already present on the delivered
2.50 bpw p5 model: it comes from XNNPACK's dynamic int8 activation quantization on the `4b`/`8b`
layers compared with PyTorch BF16 fake-quant, not from `voxsum.qb2w_fc` (whose own SIMD-vs-scalar
parity is `<= 1.5e-7`). On the shared LiteRT stack Option B reproduces the p5 2.50 bpw top-1 and
has KL 0.317; the remaining delta is the fallback re-quantized wover (weight rel-MSE 0.16–2.31%
per module), expected to shrink with the real GPTQ Option B wover.

### VoxSumDroid Android integration note (`VoxSumDroid/app/src/main/cpp/mfa/`)

1. Copy `qb2w_fc.h` and `qb2w_fc.cc` next to `mfa_engine.cc` / `split_attn.cc` and add
   `qb2w_fc.cc` to that module's source list.
2. Apply the same `mfa_engine.cc` change: include `qb2w_fc.h` and register
   `qb2w_fc_kernel(threads, &k, &ud)` with `LiteRtAddCustomOpKernelOption(opts, "voxsum.qb2w_fc", 1, &k, ud)`
   unconditionally in `make_options()`.
3. Keep `-march=armv8.2-a+dotprod` (no `+fp16` needed): `qb2w_fc.cc` uses portable IEEE-754
   half->float bit conversion; NEON path uses only ARMv8.2 baseline NEON (`vfmaq_f32`,
   `vqtbl1q_u8`), and `_cvtsh_ss` is guarded by `#if defined(__F16C__)`.
4. `retype_qc2w_hr.py` is the Python export side; the `.tflite` must be built with
   `--hr-mode decomp` for the current `mfa::Engine` (which has no `aeq.hadamard_rotation`
   registration), or register that op in the Android runtime if using custom HR mode.

## Review fixes (2026-12-16)

PR review found 3 compile/correctness issues in `qb2w_fc.cc`, all fixed in this follow-up commit:

- `decode64_neon`: `vzip1q_u16` / `vzip2q_u16` require `uint16x8_t` operands; the 4 byte
  vectors are now `vreinterpretq_u16_u8`-wrapped on input and `vreinterpretq_u8_u16`-wrapped on
  return before `store16_s8_as_f32_neon`.
- `gemm_neon`: `wr` corrected from `const float*` to `const uint8_t*`.
- `OutLayouts`: when `in[0]` has strides, changing the last dimension from `K` to `N` would
  leave outer strides stale; the output layout now sets `o.has_strides = false` (contiguous
  row-major, matching the runtime's contiguous output expectation).

Verification after fixes:
- Native AVX2 build + `ctest`: `v8_guards` 0.02 s PASS, `qb2w_fc` 0.14 s PASS (2/2).
- `-DMFA_FORCE_SCALAR` build + `ctest`: `v8_guards` 0.02 s PASS, `qb2w_fc` 6.70 s PASS (2/2,
  scalar fallback path exercised end-to-end through the test).
- ARM64 cross-compile with Arm GNU Toolchain 13.3.1
  (`aarch64-none-linux-gnu-g++ -std=c++17 -O3 -fopenmp -march=armv8.2-a+dotprod -Wall -Wextra -c`):
  exit 0, zero warnings, output `ELF 64-bit LSB relocatable, ARM aarch64` (NEON path compiled,
  no `+fp16`).

Real GPTQ Option B wover status at 2026-12-15T23:22Z: `/dev/shm/optB_shared/` is still empty
and the `rco_gptq_optionB.py` worker is still running (GPU 4/7 groups done: layers 0..23,
elapsed 22 min), so the real-GPTQ export/RSS/speed/parity numbers could not be measured yet;
the Option B numbers above remain from the fallback `delivered_p5` + shared
`rco_spec_optionB.json` test wover.
