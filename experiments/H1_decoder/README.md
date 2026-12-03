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

- **The sequence-held-out validation split is far easier than OSV-5M test** (4426 vs 3587). Different sequences of the same places leak geography; the OSV-5M test set is geographically separated from train. Any parameter fit on that validation split is miscalibrated on test. H2 therefore fits on a held-out half of the test episodes.
- **Under that shift, expected-score decoding never beats argmax at any temperature.** It approaches argmax from below as the belief sharpens, which is just the decoder turning into argmax. In distribution (val) the gain is +3 to +7 points: real but negligible.
- **The H2 multi-view runs show the same pattern** at every number of views: argmax ≥ expected-score for every fusion rule (`../H2_fusion/results.md`).
- **Likely mechanism:** an NLL-optimal belief has heavy tails over far-away cells. The score decays over ~1,500 km, so those tails pull the expected-score point toward the middle of a continent.

## Decision
Use **argmax** for the commit decoder in Phase 2–3. Revisit D only with a belief calibrated *in distance space*: a score-aware temperature, or PIGEON-style retrieval refinement inside the top cell, which also attacks B1's weak acc@25 km.
