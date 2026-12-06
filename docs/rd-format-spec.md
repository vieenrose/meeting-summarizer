# RD summary format: rules to respect and parameters to tune

2026-11-13. User direction: tune the format for the best questionnaire (MCQ) score first, without training; then use RL only
to make the summariser respect the chosen format reliably (no grammar on the phone).

## A. Fixed rules (a valid summary respects all of them)

| # | Rule | Check |
|---|------|-------|
| F1 | Topic sections `## <title>`, then exactly one `## 決定` and one `## 待辦`, in this order | `eval/rd_shape.py` `valid` |
| F2 | Topic title 2–30 chars, no anchor, not 決定/待辦 | grammar `topic` |
| F3 | Every sentence ends with one time anchor `[m:ss]` / `[h:mm:ss]` then `。` | grammar `sent` |
| F4 | Anchors exist in the transcript and are not `[0:00]` repeated | defect rule of `distill/bolt_pairs.py` |
| F5 | 決定 / 待辦: `- item [anchor]` lines, or `- 無` when there is none | grammar `items` |
| F6 | Ends by itself (EOS) before the token cap | `capped` |
| F7 | No junk tokens (`<|`, `tool_call`), no repeated sentence (duplicate share ≤ 10 %) | `dup`, defect rule |
| F8 | Language: zh-TW, English terms kept as spoken; ASR text never corrected | — |
| F9 | Topics in time order, covering the whole meeting (no third left empty) | MCQ `thirds` |

## B. Flexible parameters (tuned for the MCQ score)

| Parameter | Meaning | Now | Range to try |
|-----------|---------|-----|--------------|
| `RD_LEN_A` | base length, chars | 800 | 600 – 1200 |
| `RD_LEN_B` | extra chars per hour | 500 | 350 – 800 |
| length cap | hard cap, chars | 2200 | 2200 – 3000 |
| length tolerance | accepted band around the target | ±100 chars | ±10 % – ±30 % |
| `RD_TOPICS` | number of topic sections | 3–6 | 3–6, 4–8, by duration |
| `RD_TOPIC_DIV`, `RD_LO_MAX`, `RD_HI_EXTRA` | sentences per topic (from length) | L/36/5, max 8, +2 | 2–10 |
| `RD_SENT_CHARS` | chars per sentence assumed | 36 | 28 – 50 |
| `RD_SENT_MINLEN` | minimum chars per sentence | 8 | 8 – 20 |
| items | max 決定 / 待辦 lines | 8 each | 4 – 10 |
| `--rd-spread` | one topic per time slice, anchors restricted to the slice | off | on / off |
| `--rd-plan` | plan line before the summary | on | on / off |
| temperature | sampling | 0.2 | 0 – 0.5 |

## C. Tuning protocol

1. Selection on the pool (disjoint from dev), fast judge d3-turbo, 4 seeds; one parameter at a time around the current point.
2. Objective: MCQ correct rate; ties broken by correct per 1000 chars (readability over length) and by-third balance.
3. Confirmation of the chosen setting on msdev / q12 / ali20 with 4 seeds, then q38 thinking.
4. The chosen values become the format contract for stage 2 (RL for format reliability without grammar): reward = rules F1–F7
   + length inside the band, all programmatic; MCQ only as a non-regression gate.
