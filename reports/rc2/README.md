# Prime6 v2 RC2 — release evidence

Prime6 v2 (published as RC2 on 20 December 2026, same files). The reports below keep the name they were written with.

Current Prime Minutes summarizer from 0.59.0 (replaces Prime6-3.5GB and Prime6-2GB).

- Hugging Face: [Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT `v2-rc2/` @ `69436ad`](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT/tree/69436ad573f2ac386afe648ab8ee1032c179c588/v2-rc2)
- `optC_phaseB_opd80.litertlm`: 3,675,331,796 B, SHA-256 `34f4607e85c5c5efbe3758ce9ab0c666bbb50857fc21559a57eba205c6ca2c10` (all hashes: [RC2_SHA256SUMS](RC2_SHA256SUMS))
- Sampler profile v2.1: [sampler_profile_v2_1.json](sampler_profile_v2_1.json)
- RAM requirement: iOS ≥ 6 GB, Android ≥ 7 GiB total memory; no fallback model below that (transcription only).

| Gate | Result | Source |
|---|---|---|
| d3 (43 meetings) | 0.6620 (msdev 0.632, q12 0.648, ali20 0.687) | [final_rc_rc2_d3_summary.json](final_rc_rc2_d3_summary.json) |
| Hydrogen | 8.12 % contradicted units, 2.05 / 1,000 chars, 0.32 % unsupported | [RC2_PACK_AND_GATE_REPORT.md](RC2_PACK_AND_GATE_REPORT.md) |
| Clean stops / rep4 | 42/43, 0.0659 | [final_rc_rc2_verify.json](final_rc_rc2_verify.json) |
| Note 10+ | VmHWM 2.11 GiB; prefill 56.6 / 26.9 tok/s, decode 7.35 / 3.13 tok/s at 4k / 32k | [note10p_verdict_rc2.json](note10p_verdict_rc2.json), [note10p_results_rc2.jsonl](note10p_results_rc2.jsonl) |
| C++ / phone parity | strict parity, phone quality report | [RC2_CPP_PARITY_REPORT.md](RC2_CPP_PARITY_REPORT.md), [RC2_PHONE_QUALITY_REPORT.md](RC2_PHONE_QUALITY_REPORT.md) |

**Limit.** The msdev part of d3 is 0.632, below the 0.645 set by the automatic release rule, so that check did not pass. The overall d3 of 0.662 (minimum 0.66) comes from one run. The same model with a prefill block of 128 gave 0.607. The overall figure therefore depends on the run settings and should not be read as a pass with margin.
