# H0a: Perceptual headroom from moving

- **Status:** done 2026-12-16
- **Verdict:** **promising** (pre-registered rule): movement headroom +436 [+339, +538], luck-only null +66; tuned frontier explorer +284 [+191, +380] over look-around
- **Milestone:** M1
- **Compute:** laptop (CPU; cached cell log-probs, no GPU at run time)

## Hypothesis
Views elsewhere in the graph carry visual evidence that A (StreetCLIP + Phase 1 cell head) can use: moving should raise the score beyond what looking around the start pano gives.

## Kill criterion (written before running)
Movement headroom = **oracle E2 − oracle E1**, both at budget 40, paired on the same starts, evaluation split, 95% CI by cluster bootstrap over locations, mean over 3 head seeds.

- **Dead** if the CI upper bound is < 100 points (movement can't buy even 100 points with perfect knowledge of where the evidence is).
- **Promising** if the CI lower bound is > 200 points *and* a non-privileged explorer at its tuned budget beats look-around (paired CI excludes 0).
- **Inconclusive** otherwise.

Reported separately for junction (≥ 1) and single-road graphs; the verdict uses all locations.

## Setup
- Env / data: E1 / E2 over 296 Mapillary locations (`georl.envs.mapillary_env`), 8 headings, zoom 1 only, budget 40.
- Locations split 50/50 into calibration (tune budgets / thresholds) and evaluation halves by a fixed permutation. Locations are ≥ 1 km apart, so the split is spatially disjoint.
- 5 starts per location (random node + heading), identical across policies.
- Belief: log-pooling, argmax decoder (H1). Confidence stopping uses α = 0.45, β = 0.75 (H2 sublinear 0.75, same-sequence calibration fit; re-fit on Mapillary is a later step).
- Policies (all forced-commit wrapped):
  - Never move; look-around (8 headings, E1).
  - Random walk at k steps; frontier explorer at k steps (scan `s` headings per node, then go to the nearest unvisited known node); k and s tuned on calibration.
  - Frontier + confidence stop: commit once the belief's self-assessed expected score ≥ τ (τ tuned on calibration).
  - **Oracle (privileged, uses g\*)**: plans to the reachable unseen view with the best true-score gain per step, replanning on arrival. Run in E1 and E2. It is greedy, so it is a lower bound on the true ceiling.
- Ceilings (privileged, no budget): all 8 start views; best single view in the graph; all views in the graph pooled.
- Head seeds: 0, 1, 2.
- Script: `scripts/phase2/baseline_study.py`; outputs in `runs/phase2/baselines/`.

## Results
See `results.md`.

## Notes / surprises
- **Walking beats turning.** Frontier with 1 heading per node (camera faces the road ahead) beats scanning all 8 headings at every step budget: 3018 vs 2896 at 8 steps, 3153 vs 2953 at 39. Views from different nodes are less redundant than headings at one node.
- **Pooling every view in the graph (3053) scores below the frontier explorer (3153)**, which sees ~39 mostly forward-facing views. Not every view helps: side views may be weaker or misleading. Worth checking per heading relative to the road (untested).
- **Stopping early is nearly free.** Confidence stop at τ = 4500 matches frontier-39 (3147 vs 3153) with 25 steps instead of 39. That is a non-learned "when to stop" baseline that H5 must beat.
- **Learnable gap:** oracle E2 (3669) − best explorer (3153) ≈ 500 points, of which ~66 is luck by the null control.
- The oracle E1 − look-around gap (+364) is a third luck (null +126): picking which of the 8 start views to pool is partly cherry-picking.
- The 1-seed / 1-start smoke run had tuned frontier −90 vs look-around; with 5 starts and 3 seeds it is +284. Single-start tuning was too noisy.
- Junction graphs gain more from movement than single roads (oracle +554 vs +344; frontier +326 vs +251), but single roads still gain.

**Post-hoc addition (2026-12-16, after a 1-seed / 1-start smoke run, before the full run):** a null control. The oracle picks views using the truth, so with more views to choose from it can gain just by picking lucky ones. `DonorPanoGraphEnv` keeps each location's graph and truth but serves another location's views; oracle E2 − oracle E1 there measures that luck-only gain. It is reported next to the real headroom and does **not** change the pre-registered verdict rule above.
- **Re-run with Mapillary-fitted α/β (0.36, 0.90)** (`results_refit.md`, 2026-12-16): verdict unchanged (headroom +403 [+304, +505], null +55, frontier +284). Only the confidence stop and the oracle's tie-break change. The calibrated belief makes a *worse* stopping signal (needs 22 steps where the Phase 1 belief needed 12.7 for 3106 points); see `../H2_fusion/results_mapillary.md`.
