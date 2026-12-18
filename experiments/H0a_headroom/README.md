# H0a: Perceptual headroom from moving

- **Status:** done 2026-12-16
- **Verdict:** **promising** (pre-registered rule): movement headroom +436 [+339, +538]; tuned frontier explorer +284 [+191, +380] over look-around. The verdict rests on the frontier explorer, which uses no truth.
- **Post-hoc revision (2026-12-17, after the external review):** the oracle's luck is far larger than the original null's +66. In the real score regime it is +288 [+222, +354]. The luck-corrected movement headroom is +149 [+96, +205]. With luck subtracted, oracle E2 does **not** beat the frontier explorer (−48 [−146, +52]). See "Post-hoc: oracle luck" below.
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
- Env / data: E1 / E2 over 296 Mapillary locations in 94 countries (`georl.envs.mapillary_env`), 8 headings, zoom 1 only, budget 40.
  - E1 here is **rotate-only**: no zoom crops are rendered, because A ignores them (full-FOV gating). It is narrower than GeoGuesser Bench's look-and-zoom "No Movement" setting; do not compare the two directly.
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
- Post hoc (after the review, not part of the verdict): the surrogate-truth and band-donor nulls, the heading ablations, and τ ∈ {3250, 3750, 4250}. They were run with `--policies … --merge` into the same CSV (`runs/phase2/baselines_review_rerun.log`). The re-run of `frontier_s1_k39` and all earlier ceilings reproduced exactly (Δ = 0). The pre-review CSVs are kept as `*_pre_review.csv`. Per-view heading diagnostic: `scripts/phase2/heading_diag.py` → `results_heading.md`.

## Results
See `results.md`.

## Notes / surprises
- **Walking beats turning.** Frontier with 1 heading per node (camera faces the road ahead) beats scanning all 8 headings at every step budget: 3018 vs 2896 at 8 steps, 3153 vs 2953 at 39. Views from different nodes are less redundant than headings at one node.
- **Pooling every view in the graph (3053) scores below the frontier explorer (3153) because of heading** (checked post hoc, see below). Views along the road beat roadside views. Pooling only road-axis views gives 3157, the same as the frontier explorer.
- **Stopping early is nearly free, but it buys steps, not score.** Confidence stop at τ = 4500 matches frontier-39 (3147 vs 3153, paired −5 [−26, +17]) with 25 steps instead of 39. Against the next fixed budget up, the paired score difference is within noise at every τ ≥ 3500 (e.g. τ = 4000, 12.7 steps vs k = 16: +7 [−43, +61]; τ = 4500 vs k = 32: −15 [−42, +11]; `results.md`, "Confidence stop vs a matched fixed budget"). So the stop saves steps at equal score and never beats a fixed budget on score. That is the non-learned "when to stop" baseline H5 must beat.
- ~~**Learnable gap:** oracle E2 (3669) − best explorer (3153) ≈ 500 points, of which ~66 is luck by the null control.~~ **Withdrawn (2026-12-17).** The +66 null sat in the flat part of the score curve. With luck measured in the real regime, the oracle does not beat the frontier explorer (below).
- The oracle E1 − look-around gap (+364) is mostly luck: +277 [+228, +330] under the surrogate-truth null (the original null said +126). Picking which of the 8 start views to pool is largely cherry-picking.
- The 1-seed / 1-start smoke run had tuned frontier −90 vs look-around; with 5 starts and 3 seeds it is +284. Single-start tuning was too noisy.
- Junction graphs gain more from movement than single roads (oracle +554 vs +344; frontier +326 vs +251), but single roads still gain.

**Post-hoc addition (2026-12-16, after a 1-seed / 1-start smoke run, before the full run):** a null control. The oracle picks views using the truth, so with more views to choose from it can gain just by picking lucky ones. `DonorPanoGraphEnv` keeps each location's graph and truth but serves another location's views; oracle E2 − oracle E1 there measures that luck-only gain. It is reported next to the real headroom and does **not** change the pre-registered verdict rule above.
- **Re-run with Mapillary-fitted α/β (0.36, 0.90)** (`results_refit.md`, 2026-12-16): verdict unchanged (headroom +403 [+304, +505], null +55, frontier +284). Only the confidence stop and the oracle's tie-break change. The calibrated belief makes a *worse* stopping signal (needs 22 steps where the Phase 1 belief needed 12.7 for 3106 points); see `../H2_fusion/results_mapillary.md`.

## Post-hoc: oracle luck in the real score regime (2026-12-17, after the external review)
The review (`docs/Phase2_critique.md`, point 1) showed that the donor null pairs most locations with a donor ~8,600 km away. There the score curve is flat (look-around on donor views: 442 vs 2869 real), so the null can barely measure luck. Two nulls in a steeper regime were added. Their reading rule was fixed before running (`docs/Phase2_critique_response_plan.md`, WP1):
- **Surrogate truth (primary):** real views and graph, with the target moved to a random direction at a distance drawn from real look-around errors (calibration half). Look-around score 1983: much closer to the real 2869 than the donor null's 442, though still flatter.
- **Band donor (cross-check):** donor views from another country 300–1,500 km away; 128 of 148 locations have one.

| | Luck: oracle E2 − E1 | Luck-corrected movement headroom | Luck-corrected oracle E2 − frontier |
|---|---|---|---|
| Original donor null | +66 [+17, +119] | +371 [+263, +484] | +324 [+207, +443] |
| Surrogate truth | +288 [+222, +354] | **+149 [+96, +205]** | **−48 [−146, +52]** |
| Band donor (128 locations) | +244 [+172, +327] | +177 [+47, +307] | +17 [−121, +161] |

**Reading** (the rule fixed in advance): the surrogate null's lower bound (+222) is ≥ +200, so the oracle headroom adds nothing beyond the frontier result. The luck-corrected headroom stays positive (+149, CI excludes 0), so moving does carry information. But a greedy oracle stripped of its luck does no better than the non-privileged frontier explorer. Both nulls are still in a flatter regime than the real episodes, so they if anything *understate* luck.
- **The pre-registered verdict is unchanged** (promising), because its second clause (frontier beats look-around, no truth used) carries it.
- **Oracle E2 (3669) is not a learnable target.** Phase 3 must beat the non-privileged score-vs-steps frontier (frontier explorer and confidence stop); it cannot borrow headroom from the oracle.
- Caveat: subtracting luck assumes it adds to real information. The oracle is greedy, so the true ceiling could be higher than oracle E2.

## Post-hoc: heading relative to the road (2026-12-17, after the external review)
Road axis = the graph's edge bearings at a node. Per view (`results_heading.md`, 3 seeds): views along a road score 2636, roadside views (90° to every road) 2268, a difference of **+361 [+288, +440]**, the same for single roads and junctions. Relative to the pano's capture compass the effect almost vanishes (+56 [−37, +143]). The compass is often not the travel direction, so the road axis must come from the graph.

Ablations (`results.md`), the same frontier explorer with the camera turned after each move (same nodes, same step cost):

| Contrast | All |
|---|---|
| Facing +90° after each move − frontier (k 39) | −224 [−364, −99] |
| Facing 180° (looking back along the road) − frontier | +23 [−38, +87] |
| Facing +90° − look around | +60 [−56, +172] |
| Road-axis views pooled (3157) − all views pooled (3053) | +104 [+23, +183] |
| Side views pooled (2916) − all views pooled | −136 [−243, −45] |

- **The review's explanation holds.** The frontier explorer beats pooling every view because it sees road-axis views; side views dilute the pool. Looking back along the road is as good as looking ahead.
- **Most of the frontier explorer's gain over look-around comes with road-axis headings.** On the same nodes with side views, its gain over look-around is not significant (+60 [−56, +172]). New nodes help when the camera looks along the road.
- **For Phase 3:** a policy can gain simply by preferring road-axis headings. Log the heading relative to the edge bearing for every view the policy takes. Compare against `frontier_s1` (which already looks along the road) and the road-axis ceiling.

