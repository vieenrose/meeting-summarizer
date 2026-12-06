# Review of v5 round 4 proposal (2026-11-14)

**Verdict.** The ordering is sound: ship base, run one bounded candidate-1 attempt, run candidate 2's AUC gate on spare time. Candidate 1's diagnosis is wrong, though, so its main fixes (length-matched pairs, R-DPO term) target a cause the data rules out. Gate 1(a) has already been answered, and the answer is negative: chosen is shorter than rejected (38 vs 41 chars in r2, 40 vs 43 in r3), and only 25 % of pairs have chosen > 1.05x rejected. The per-pair length shortcut does not explain the drift. Make the 1.05 filter optional, and drop the R-DPO term as the main fix.

**A more likely mechanism (from the code).** `v5_sent_g0.py` builds every pair as *prefix (own summary up to the sentence) -> one sentence*. `dpo_long.py` notes that the prefix has "no end token". So no pair ever contains the stop decision (the section end or EOS), and nothing in the loss anchors it. Three effects then push toward "continue":
1. **NLL on chosen and the DPO chosen-up term run at every prefix position, including the last ones.** Most of the training signal says "after this prefix, emit one more sentence". At late prefixes, where the base would have closed the section, that directly raises P(sentence) relative to P(stop). Coverage of late positions grows with data size, which fits psent3 (3x data, 1.5x length) being worse than psent2 (1.1x).
2. **Rejected pushdown is not mass-conserving towards stop.** DPO lowers logp(rejected) and often lowers logp(chosen) too. The freed mass goes to other continuations, not to the untrained stop token.
3. **Truncated chosen.** Alternatives are cut at n_predict 160, and "。" is appended only if it was the stopping word. Some chosen sentences therefore end without terminal punctuation, which trains run-on continuation. Count these.

Summed (not length-normalised) log-probs also make the margin depend on the shared tail tokens. This is a minor effect.

**What this implies for candidate 1.**
- (i) Add **stop pairs**: at real section ends of base outputs, chosen = the stop or section token, rejected = the sampled extra sentence, especially when q38 flags that sentence. Also add the reverse case, where an early stop is rejected against a supported next sentence. Without this, every on-policy refresh repeats the drift.
- (ii) Turn the NLL off, or apply it only at mid-section positions.
- (iii) Add a sequence-level guard: early stopping on *generated* length relative to the reference on 10 val prompts, not only on pref acc.
- (iv) Optionally add a small KL on the stop-token distribution at end positions.

**Single cheapest decisive gate (teacher-forced, minutes, no generation).** On about 50 base outputs, compute P(stop token) at the true section and EOS positions under base, psent2, psent3 and psent3n.
- If psent2 and psent3 lower P(stop) relative to base, ordered psent3 < psent2 and roughly in line with the 1.1x and 1.5x lengths, the stop-decision mechanism is confirmed and fix (i) is mandatory.
- If P(stop) is unchanged, the drift comes from elsewhere, for example more sentences per section planned in the title or plan step. Check that next.

**On the running 0.8x-budget decode gate (psent2, RD_LEN_A 640).** This is a good proxy for proposal gate (b). Read it per set against eval noise. From earlier work: Ali-20 is about ±8 points and IVOD about ±2 points on contradiction, and judge noise on d3 is about 0.03. psent2's d3 deficit of −0.035 is therefore barely above noise. With 4 seeds, report mean ± SD, not a single delta. If d3 recovers to within 0.02 and the contradiction gain survives, an inference-only "psent2 + budget" arm is a cheaper candidate than any retraining. Evaluate it before training psent2-L.

**Val pref acc is not a selection signal.** Pref acc fell from 0.752 to 0.727 to 0.684, but downstream contradiction was best for psent2. psent3n's lower acc at mid-run says nothing about whether the length drift is fixed. Select on generated length and q38 contradiction only.

**What is missing.**
- No CIs: the −2 to −3 point claim is within Ali-20 noise on one set.
- No check of whether contradiction gains are simply a dilution effect, because more, safer sentences lower the rate. Report counts per session as well as rates.
- No reference-length constraint at decode.
- Candidate 3's length gate inherits the same missing stop-decision credit unless whole-response EOS is rewarded.

**Recommended next step.** Wait for the 0.8x gate and run the P(stop) probe in parallel. If the budget gate passes, ship base or psent2+budget. Otherwise run psent2-L with stop pairs and NLL off, as one run, with the length guard.
