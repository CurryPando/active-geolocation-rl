# H1: Expected-score decoding beats argmax

- **Status:** done (2026-12-03)
- **Verdict:** **dead** (single view, OSV-5M test): expected-score decoding loses to argmax in every seed and subset
- **Milestone:** M1
- **Compute:** laptop GPU, minutes per seed

## Hypothesis
Expected-score decoding beats argmax when the belief is multimodal (PLAN.md §3).

## Kill criterion (written before running)
Primary metric: mean GeoGuessr score, expected-score decoder minus argmax decoder, paired on the same images.
The 95% CI is a **cluster bootstrap over Mapillary sequences** (images from one sequence are correlated).

- **Gain:** the CI excludes 0 (positive) on the full OSV-5M test set for at least 2 of 3 head seeds.
- **Kill (drop D, use argmax):** the CI includes 0 or is negative for at least 2 of 3 seeds, *and* the same holds on the multimodal subset.
- **Multimodal subset:** images whose calibrated top-1 cell probability is below 0.5. The hypothesis is about this subset, so a gain only here still counts as "promising, narrow".

## Setup
- **Data:** full OSV-5M test set (210,122 images), cached StreetCLIP embeddings.
- **Belief:** single view; the B1 cell head (`experiments/B1_cell_head/`) with temperature scaling fit on the sequence-held-out validation split.
- **Decoders:** argmax = centre of the most likely cell; expected score = `argmax_x E_{g~P}[S(x, g)]` with every cell centre as a candidate (`georl.decoders.batch_decode`).
- **Distances:** haversine (≤0.5% off WGS-84; bulk evaluation). Truth = the image's own lat/lon.
- **Seeds:** 3 head seeds (0, 1, 2).
- **Script:** `scripts/phase1/eval_static.py`.

## Results
See `results.md` (written by the script).

## Summary (3 seeds, full test set, 210,122 images)

| | Score, argmax | Score, expected-score | Diff [95% cluster CI] | Diff, multimodal (66% of images) |
|---|---|---|---|---|
| Seed 0 | 3596 | 3557 | −38.9 [−41.5, −36.1] | −58.4 [−62.5, −54.2] |
| Seed 1 | 3594 | 3555 | −39.3 [−42.1, −36.7] | −59.2 [−63.3, −55.1] |
| Seed 2 | 3598 | 3559 | −39.6 [−42.3, −37.0] | −59.5 [−63.4, −55.6] |

The kill criterion is met: the CI is negative for all 3 seeds, and the multimodal subset, where the hypothesis should hold, is worse still.

## Diagnosis (secondary, seed 0, 20k images per split; script output not committed)

D maximises expected score *if the belief is calibrated*, so the loss points at the belief, not the decoder. Sweeping the temperature scale w:

| Split | w | Mean top-1 conf | Top-1 cell acc | Argmax | Expected-score |
|---|---|---|---|---|---|
| train-side val (sequence-held-out) | 1.75 (fit) | 0.23 | 0.37 | 4426 | 4429 |
| train-side val | 3.5 | 0.38 | 0.37 | 4426 | 4433 |
| OSV-5M test | 1.0 | 0.26 | 0.30 | 3587 | 3474 |
| OSV-5M test | 1.75 (fit) | 0.42 | 0.30 | 3587 | 3547 |
| OSV-5M test | 5.0 | 0.68 | 0.30 | 3587 | 3580 |

- **The sequence-held-out validation split is far easier than OSV-5M test** (4426 vs 3587). Different sequences of the same places leak geography; the OSV-5M test set is geographically separated from train.

## Revised diagnosis (2026-12-03, after `docs/reviews/Phase0_1_critique.md`)
The first write-up blamed "belief miscalibration under geographic shift". That is incomplete: **expected-score decoding also loses when there is no shift and cell-level calibration is good.**

- **In distribution, D still loses.** In H2, α is fit on a calibration half of the same episode distribution and top-1 ECE is 0.09–0.12. Yet expected-score − argmax on `same_sequence` with the NLL-fit rule is −388 to −438 at t = 1 and −347 to −404 at t = 8, all 95% CIs below 0 (`../H2_fusion/results.md`). On train-side val (no shift) the gain is only +3. Low cell-level ECE does not make the belief good enough for D.
- **The belief is miscalibrated in *distance* space.** On the full test set (seed 0), the belief predicts its own expected score as 4294 for the argmax pick and 4353 for the expected-score pick. The realised scores are 3596 and 3557. Where the two decoders disagree (35.5% of images), the belief expects the expected-score pick to gain +166; it actually loses −109. D trusts the belief's spread over *which* nearby cells are plausible, and that spread is wrong. Top-1 calibration does not measure it.
- **Why confidence flips between val and test (0.23 vs 0.42 at w = 1.75):** the cells are equal-count, so cell density varies hugely. Confidence falls with local density (cell centres within 750 km of the true cell): on val it is 0.56 / 0.28 / 0.14 for sparse (< 20), medium and dense (≥ 100) areas. Val is 52% dense and 9% sparse; test is 18% dense and 41% sparse. Train/val is 24.9% US plus dense Europe and Japan; test is 11.4% US and much more area-balanced (RU 7.1%, AU 5.3%, BR 5.0%, CA 4.6%). The 75 km label smoothing caps target confidence where cells are close together, so w = 1.75, fit on dense-heavy val, oversharpens the sparse-heavy test set.
- **The density-pull mechanism is only partly supported.** The critique proposed that dense clusters of equal-count cells pull D's pick away from the mode. Where the decoders disagree, D's pick is in a denser area only 56.7% of the time (mean 105 vs 95 cells within 750 km). It moves the guess a median of 107 km, not "to the middle of a continent" as the first write-up guessed. And D's loss is **largest in sparse regions** (−56 points), not dense ones (−11; −33 for medium). Equal-count density does drive the confidence shift above, but the main problem for D is the distance-space miscalibration of the belief's tails. That is worst in sparse regions, where neighbouring cells are far apart and a hedge costs more.

Reproduce with `scripts/phase1/diag_critique.py`.

## Decision
Unchanged: use **argmax** for the commit decoder in Phase 2–3. The verdict stays **dead**, now on firmer ground (it fails both under shift and in distribution). Revisit D only with a belief calibrated *in distance space*, checked by predicted vs realised score rather than by top-1 ECE: a score-aware temperature, area-normalised cells, or PIGEON-style retrieval refinement inside the top cell, which also attacks B1's weak acc@25 km. The same issue affects the smooth form of `Φ_true` (PLAN.md §2).
