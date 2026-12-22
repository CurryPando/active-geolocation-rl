# H7: Belief memory vs stacked history

- **Status:** done 2026-12-21
- **Verdict:** **dead** by the criterion below: the gap grows by +69 [−4, +144] from budget 8 to 40, and the CI includes 0. This is a weak test of long horizons (see notes).
- **Milestone:** M1 (mechanism)
- **Compute:** laptop (2 memories × 4 budgets × 3 seeds, about 70 s per run)

## Hypothesis
Belief memory degrades less with horizon than raw image history. In Tier-S: belief features vs a stack of view embeddings.

## Kill criterion (written before running; confirmed 2026-12-21, before the first run)
Gap(B) = score(belief) − score(stack), policies trained and tested at budget B, paired, evaluation half.

- **Promising** if Gap(40) − Gap(8) has a 95% CI above 0.
- **Dead** if the CI includes or is below 0 → memory isn't shown to be the bottleneck.

## Setup
- `stack`: the last 8 distinct views' StreetCLIP embeddings (PCA to 128-d, fitted on train locations only) replace the six belief features. Map and pose features stay.
- **Both arms commit with the same belief decoder D.** So this tests memory for *control* (where to go, when to stop), not for the guess. It may therefore understate the value of a belief.
- Step cost 0, so long budgets are actually used. Budgets {8, 16, 24, 40}.
- With 108 training locations the stack can memorise places; the belief features cannot. A belief win may partly be better generalisation.
- `scripts/phase3/run_suite.py --stages h7`

## Results
`results.md`, written by `scripts/phase3/analyse.py --split eval`.

## Notes / surprises
- **The horizon was barely exercised.** Steps were free, yet at budget 40 the belief policy used 14 steps and the stack policy 21. Noted from the val results before the evaluation.
- At budget 40 alone the belief leads by +116 [+57, +181], with fewer steps. That is one of four budgets and not the registered contrast, so it is a lead, not a result. It does point the way H7 predicts.
- A proper test needs episodes that have to be long (e.g. a fixed number of steps) and more training locations.
