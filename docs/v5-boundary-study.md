# Window boundaries in multi-pass (32k) summaries — study (2026-11-18)

Script: `eval/boundary_study.py SET RUN...` (CPU; parts from `data/v5/n32k/<set>/parts.json`, sentence verdicts from
`reports/v5_contr_lu/<run>.json`, first timestamp of each sentence = its position).

## 1. What the boundary does (measured, existing runs, 4 seeds)

Citations per transcript minute and contradiction rate, by relative position inside the part:

| set (run) | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1.0 |
|---|---|---|---|---|---|
| dpivod multi-part, 22 mtg (g0mcNL) | 0.33 / 16 % | 0.12 / 19 % | 0.07 / 35 % | 0.03 / 25 % | 0.07 / 30 % |
| ivlong, 6 × 3 parts (ps3ncL) | 0.27 / 14 % | 0.08 / 13 % | 0.06 / 23 % | 0.03 / 16 % | 0.08 / 21 % |
| mslong, 4 × 3 parts | 0.38 / 12 % | 0.06 / 24 % | 0.03 / 10 % | 0.01 / 33 % | 0.01 / 44 % |
| alilong, 5 × 3 parts | 0.59 / 10 % | 0.25 / 20 % | 0.21 / 13 % | 0.24 / 22 % | 0.18 / 9 % |
| control: dpivod single-part, 23 mtg | 0.44 / 16 % | 0.23 / 21 % | 0.15 / 20 % | 0.08 / 28 % | 0.11 / 31 % |
| control: dpali single-part, 45 mtg | 1.23 / 6 % | 0.44 / 9 % | 0.29 / 8 % | 0.20 / 10 % | 0.31 / 16 % |

Salient content (questionnaire answers, teacher-built) is spread evenly: share of questions per fifth of the part
ivlong .25/.16/.15/.22/.22, mslong .24/.17/.21/.21/.18, alilong .19/.20/.25/.21/.16.

Findings
1. **The loss is not at the cut, it is the tail of every part.** Bolt front-loads each pass (same profile in single-pass
   meetings): the first fifth gets 3–30× the citation density of the last three fifths, while the salient facts are uniform.
   Each boundary restarts the profile, so near a boundary density is high on the *after* side (0–2 min: 0.5–0.6 cit/min)
   and low on the *before* side (the 0.8–1.0 bin).
2. **Late sentences are less faithful**: contradiction rises from 10–16 % (first fifth) to 21–44 % (last two fifths) on
   IVOD/MoneyShow; AliMeeting is flatter.
3. Not yet measured: topics split across the cut (same subject in two parts) and per-question coverage by position
   (the pooled d3 lines of `reports/p0_compact.txt` for ps3ncL are unusable: q=710 for every set, chars 0).

## 2. Time budget (processing ≤ meeting duration; prefill is incremental during the meeting)

Speech rate (tokens/min of meeting, median / p90): IVOD 270/320, MoneyShow 380/410, AISHELL-4 360/430,
AliMeeting 630/790. A53 engine at 32k: prefill 12.4 tok/s (≈ 740 tok/min), decode 1.33 tok/s.
⇒ prefill headroom ≈ 2.7× (IVOD), 2× (MoneyShow, AISHELL-4), 1.0–1.2× (AliMeeting). Decode: ~400 tokens/part ≈ 5 min.
Any extra re-reading must fit in that headroom; extra decoding costs ~45 s per 60 tokens.

## 3. Remedies (no training), cheapest first — to test

| # | remedy | extra cost (A53) | target |
|---|---|---|---|
| R1 | Cut at a topic shift: place the boundary in the last 20 % of the window at the largest pause / lowest lexical continuity (TextTiling) | 0 | split topics |
| R2 | Rule-based merge of same-title topics across parts (string match on titles + time adjacency) | 0 | duplicates |
| R3 | Staggered windows: part i+1 starts 25 % before the end of part i, so every tail is re-read as a head; drop part-i sentences citing the overlap | +33 % prefill; only where headroom ≥ 1.5× (IVOD, MS, A4); AliMeeting falls back to R1 | tail coverage + tail contradiction |
| R4 | Tail pass: a short (≤ 8k) pass over the last 25 % of each part asking for 1–2 sentences | 8k prefill at ~30 tok/s ≈ 4–5 min + ~2 min decode per part | tail coverage |
| R5 | Per-part budget weighted by salience proxy (e.g. question-like turns, numbers) instead of tokens | 0 | budget allocation |

Past attempts already closed (do not repeat): forced anchors per slice (42 % unsupported), 16k parts, range in titles,
carried titles (P0e, 2026-11-16).

## 4. Evaluation plan

Sets: ivlong/mslong/alilong (15 meetings × 3 parts, questions with timestamps) + dpivod multi-part (22).
Metrics, per arm vs g0mc baseline, 4 seeds: contradiction (q38, line-bounded, no lists) overall and in the last 40 % of
each part; per-question coverage (d3) by position in part (needs a per-question dump; fix the pooled long-set scoring
first); duplicate-topic count; total length; A53 time model from §2. Gate: tail coverage up, overall contradiction not
worse (bootstrap CI), time model within budget for the set's speech rate.
