# H2: A fusion rule stays calibrated as the number of views grows

- **Status:** done (2026-12-03)
- **Verdict:** **promising, narrower than first reported** (revised 2026-12-03 after `docs/reviews/Phase0_1_critique.md`). The product rule collapses (robust). Sublinear pooling with β ≈ 0.75 passes on every seed with CIs. No α/t^β rule fit by NLL is calibrated at *both* t = 1 and t = 8.
- **Milestone:** M1
- **Compute:** laptop GPU

## Hypothesis
Some log-pooling rule `log P_t ∝ (α / t^β) Σ_i log p(g | v_i)` stays calibrated as views accumulate, including correlated views from the same road (PLAN.md §3, §4).

## Kill criterion (written before running)
Evaluated on **same-sequence** episodes (correlated views, up to 8 per location), OSV-5M test set.
"Stays calibrated" for a rule means, averaged over 3 head seeds:

1. top-1 ECE at t = 8 is at most 0.03 above its ECE at t = 1, **and**
2. true-cell NLL at t = 8 is no worse than at t = 1.

- **Promising:** at least one rule with α (and β) fit on validation passes both.
- **Kill / pivot (feed per-view top-K to the policy instead of a fused belief):** every rule fails.

Thresholds are placeholders until baseline variance is known (PLAN.md §3).

## Setup
- **Episodes:** an anchor image plus 7 other views within 2 km. Truth = the anchor's location and cell.
  - `same_sequence`: views from the anchor's own sequence (the "same road" case).
  - `cross_sequence`: one view from each of 7 *other* sequences (less correlated contrast).
  - Validation episodes come from the sequence-held-out validation split of train; test episodes from the OSV-5M test set.
- **Rules compared:**
  - `product`: β = 0, α = the single-view temperature scale (independent-views rule).
  - `tempered`: β = 0, α fit on validation episodes.
  - `sublinear β`: β ∈ {0.25, 0.5, 0.75}, α fit.
  - `average`: β = 1, α fit.
  - `best`: (α, β) fit jointly on validation (β grid 0–1, step 0.05).
- **Metrics per t = 1..8:** true-cell NLL, top-1 ECE (15 bins), top-1 cell accuracy, mean GeoGuessr score with the expected-score decoder.
- **Seeds:** 3 head seeds.
- **Script:** `scripts/phase1/eval_fusion.py`.


## Results
See `results.md` (with per-seed 95% CIs) and `calibration_vs_views.png`, both written by the script.

## Deviations from the pre-registered setup
1. **Where α and β are fit.** The plan was to fit on validation episodes from the train-side sequence-held-out split. H1 showed that split is much easier than OSV-5M test: the fitted single-view scale there is 1.99 vs ~0.58 on test episodes, and only 77 validation episodes exist. Parameters are instead fit on a calibration half of each test episode set, and every number is reported on the other half. The validation-fit parameters remain in `runs/phase1/fusion_results.json`.
2. **How the halves are split (fixed after review).** The first run split by anchor sequence. For `cross_sequence` that leaked: views come from *other* nearby sequences, so 672 images appeared in both halves (`same_sequence` had 0). Episodes are now linked into **spatial components** when any of their views share a 0.1° grid cell (`georl.perception.multiview.spatial_components`), and components are split 50/50. The script asserts that no image is shared. The same components are the bootstrap clusters.
3. **Uncertainty and sign of miscalibration (added after review).** Per-seed 95% cluster-bootstrap CIs on ΔECE, ΔNLL and the decoder gap, plus signed calibration gap = mean confidence − accuracy.

## Selection bias in the episodes
Requiring ≥ 8 test images within 2 km picks unusual dense clusters, and the head is much weaker there:

| | Single-view argmax score | Cell top-1, t = 1 | Single-view α | Top anchor countries |
|---|---|---|---|---|
| Full OSV-5M test (210k) | 3596 | 29.8% | (1.75, fit on val) | US 11.4%, RU 7.1%, AU 5.3%, BR 5.0%, CA 4.6% |
| `same_sequence` eval half (643) | 2795 | 19.8% | 0.58 | RU 11.0%, KZ 5.5%, CN 5.1%, BR 4.6%, CA 4.1%, US 3.6% |
| `cross_sequence` eval half (293) | 2412 | 17.3% | 0.47 | RU 10.6%, CN 9.8%, BR 7.4%, AR 7.0%, GL 6.8%, NE 5.1%, BS 4.7% |

(Country shares are for all episodes, both halves.) `cross_sequence` has only **92 spatial components**, so it has few independent locations and its CIs are wide.

## Summary (3 seeds, evaluation halves, leak-free split)

| Rule (`same_sequence`) | NLL t=1 → t=8 | ECE t=1 → t=8 | Signed gap t=1 → t=8 | ΔECE per seed [95% CI] | Pass (seed mean) |
|---|---|---|---|---|---|
| product (β = 0, single-view temperature) | 4.69 → **13.97** | 0.094 → **0.453** | −0.085 → **+0.453** | +0.35 to +0.39, all CIs > 0 | ❌ collapses |
| tempered (β = 0, α fit) | 6.71 → 4.76 | 0.196 → 0.077 | −0.196 → +0.053 | −0.11 to −0.13 | ✅ only because t=1 is badly underconfident |
| sublinear β = 0.5 | 5.39 → 4.47 | 0.179 → 0.065 | −0.179 → −0.008 | −0.09 to −0.13 | ✅ same caveat at t=1 |
| **sublinear β = 0.75** | **4.85 → 4.36** | **0.138 → 0.087** | **−0.137 → −0.054** | **−0.03 to −0.07; CI upper ≤ +0.003** | ✅ **robust on every seed** |
| average (β = 1) | 4.69 → 4.36 | 0.079 → 0.124 | −0.061 → −0.104 | +0.03 to +0.06, all CIs > 0 | ❌ drifts underconfident |
| best (NLL-fit, β = 0.95) | 4.68 → 4.35 | 0.094 → 0.115 | −0.078 → −0.094 | +0.033 / −0.001 / +0.031 | ✅ on the mean (+0.021), but 2 of 3 seeds exceed +0.03 |

`cross_sequence` passes for every rule except `product`, but with only 92 components the CIs on ΔECE and ΔNLL straddle 0 for most rules.

## Findings
- **The product rule collapses, robustly.** NLL triples and ECE reaches 0.45–0.50 by 8 views, with all CIs well above 0, for same-road *and* cross-sequence views. "Independent views" is wrong for nearby street-level imagery in general.
- **Near-averaging drifts *underconfident*, not overconfident.** Its confidence stays flat while top-1 accuracy rises (19.8% → 23.2%), so the gap widens from −0.08 to −0.09 (best) or −0.06 to −0.10 (average). That is why `average` fails, and why the NLL-optimal `best` (β = 0.95) is only a borderline pass: on the mean ΔECE = +0.021, but seeds 0 and 2 sit at +0.033 and +0.031. The first write-up called β ≈ 0.9–0.95 "calibrated everywhere"; with the leak-free split and the sign of the gap shown, that overstated it.
- **No single (α, β) in this family is calibrated at both ends.** NLL-fit rules with small β are badly underconfident at t = 1 (gap ≈ −0.18) and well calibrated by t = 8. Near-averaging is the reverse. **β = 0.75 is the best compromise:** ΔECE ≤ 0 on every seed with tight CIs, mean NLL within 0.04 of `best`. Its t = 1 underconfidence (−0.14) is the remaining cost. Fitting α and β for calibration across t, rather than NLL pooled over t, or a richer weight schedule, is the obvious fix.
- **More nearby views still improve the location, but by less than first reported.** Argmax score gain t = 1 → 8 on `same_sequence`: +283 [+190, +393], +279 [+176, +375], +214 [+126, +311] (seeds 0–2), vs the +359 reported before the split fix. On `cross_sequence`: +197 to +321, with CIs from ≈ +6 up to +530. **Caveat for H0a:** these are random static views within 2 km in an unusually hard geographic slice (above), not an agent choosing where to go. Treat this as weak evidence that nearby views carry *some* extra signal, not as an estimate of navigation headroom.
- **Expected-score decoding is worse than argmax at every t, even with in-distribution α** (see H1). On `same_sequence` with the `best` rule, expected-score − argmax at t = 8 is −347, −404 and −365, all CIs below 0. The `product` rule appears to score best in the expected-score panel only because overconfidence turns D into argmax; the dashed argmax line in the plot sits above every curve.

## Decision
Belief B in Phase 2–3: log-pooling with **β ≈ 0.75** (not 0.9) and argmax commit, with α and β re-fit on Mapillary graph episodes, whose correlation structure will differ. When re-fitting, check calibration *per t* (signed gap), not just pooled NLL. Novelty weighting and a calibration-targeted fit of (α, β) are follow-ups. Because B's calibration is imperfect at small t, prefer a Φ_true form that does not depend on it (see PLAN.md §2 note).
