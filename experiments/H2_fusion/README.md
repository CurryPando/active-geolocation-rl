# H2: A fusion rule stays calibrated as the number of views grows

- **Status:** done (2026-12-03)
- **Verdict:** **promising**: sublinear pooling with β ≈ 0.9–0.95 (fit) stays calibrated over 8 correlated views; the product rule collapses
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
See `results.md` and `calibration_vs_views.png` (written by the script).

## Deviation from the pre-registered setup
α and β were to be fit on validation episodes from the train-side sequence-held-out split. H1 showed that split is much easier than OSV-5M test, and the fitted single-view scale there is 1.99 vs 0.60 on test episodes. So each test episode set is split in half by anchor sequence: parameters are fit on one half and every number is reported on the other. The validation-fit parameters are kept in `runs/phase1/fusion_results.json` for reference. Only 77 validation episodes existed anyway.

## Summary (3 seeds, evaluation halves: 625 same-sequence, 273 cross-sequence episodes)

| Rule (same-sequence) | NLL t=1 → t=8 | ECE t=1 → t=8 | Pass |
|---|---|---|---|
| product (β = 0, single-view temperature) | 4.91 → **15.78** | 0.076 → **0.470** | ❌ collapses |
| tempered (β = 0, α fit) | 6.69 → 5.14 | 0.182 → 0.091 | ✅ (only because t=1 is badly underconfident) |
| sublinear β = 0.5 | 5.43 → 4.75 | 0.162 → 0.061 | ✅ |
| average (β = 1) | 4.94 → 4.52 | 0.061 → 0.103 | ❌ (ECE +0.042) |
| **best (β = 0.95, α fit)** | **4.92 → 4.52** | **0.071 → 0.094** | ✅ |

Cross-sequence episodes give the same picture; the best β is 0.90.

## Findings
- **The product rule collapses exactly as predicted.** NLL triples and ECE reaches 0.47 by 8 views. It happens even for views from *different* sequences within 2 km, so "independent views" is wrong for nearby street-level imagery in general, not just for the same road.
- **The rule that stays calibrated everywhere is near-averaging (β ≈ 0.9–0.95).** The pre-registered pass test is weak: rules with small β pass only because they are badly miscalibrated at t = 1. The `best` rule is the only one with low ECE at *every* t (max 0.094) and the lowest mean NLL.
- **Implication: views within 2 km carry little independent CLIP evidence.** Calibrated confidence barely grows with t, so the belief should not sharpen much from extra nearby views. The *location* estimate still improves: argmax score 2675 → 3034 (+359) and cell top-1 18.4% → 22.0% over 8 same-sequence views. Argmax ranking does not depend on α or β, so this gain is the same for every rule. That is an early, favourable signal for H0a, but on static OSV-5M views, not a navigation graph.
- **Expected-score decoding is worse than argmax at every t** (see H1). The overconfident product rule looks best in the score panel only because overconfidence turns D into argmax.

## Decision
Belief B in Phase 2–3: log-pooling with **β ≈ 0.9**, α fit on in-distribution data, plus argmax commit. Re-fit α and β on Mapillary graph episodes once they exist, since the correlation structure there will differ. Novelty weighting stays optional; the near-averaging result suggests it is worth trying.
