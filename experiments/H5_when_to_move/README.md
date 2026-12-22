# H5: RL with action costs learns when to move

- **Status:** done 2026-12-21
- **Superseded:** the follow-up on 459 new locations is **negative**: the policy ties a confidence stop with a minimum number of steps (`../H5_followup/`).
- **Verdict of this first test:** **promising, fragile.** The primary policy passes the pre-registered test: +100 [+23, +180] at 4.4 steps. A post-hoc fixed budget of 4–5 steps removes the significance (+55 [−11, +121]). No PPO policy beats the 39-step frontier explorer.
- **Milestone:** M1 (mechanism)
- **Compute:** laptop (5 costs × 3 seeds, about 70 s per run)

## Hypothesis
RL with action costs learns *when* to move. It beats forced-commit never-move, always-explore and a tuned fixed budget, with a better score-vs-steps Pareto frontier.

## Kill criterion (fixed 2026-12-17 in PLAN.md §8, before any PPO run)
Baselines: scan-1 frontier explorer at k ∈ {8, 16, 24, 32, 39} ∪ scan-1 confidence stop with the Phase 1 (α, β) at every τ. The reference is the best-scoring baseline using ≤ the policy's mean steps.

- **Pass:** paired score difference CI lower bound > 0.
- **Steps-only win:** the CI includes 0 and the policy uses fewer steps than the cheapest baseline it matches. Reported as such; not a pass.
- Otherwise a negative result.

**Added before running (2026-12-21), does not replace the rule above:**
- **Matched mixture.** The baseline grid is coarse, so the reference can use several fewer steps than the policy. We also compare with the best randomised mix of two baselines at the policy's *own* mean steps.
- **The steps-only rule is weak.** Read literally, it fires whenever the policy's point estimate is above the reference, which happens about half the time under no effect. Believe a steps-only win only if the matched-mixture CI is also above 0.
- **One primary cost**, picked on val. The other costs are secondary.

## Setup
- Costs {0, 2, 5, 10, 20} points per step, same for looks and moves (both use one budget step). `train.py --look-ratio` makes looks cheaper; it is not in the suite.
- Observation: the PLAN.md list (calibrated E[S], Phase 1 E[S], top-1, margin, entropy, views seen), plus pose and map features the frontier explorer also has (visited nodes, nearest unvisited node, road angle of the current and adjacent headings).
- Greedy evaluation from the baseline study's starts. The simulator reproduces the logged baselines exactly (`check_sim.py`).
- Headings relative to the road are reported for every policy.
- `scripts/phase3/run_suite.py --stages h5`

## Results
`results.md` and `pareto.png`, written by `scripts/phase3/analyse.py --split eval`.

## Notes / surprises
- **The pass** (cost 20): 2990 points in 4.4 steps, against 2890 in 3.8 for the reference `confstop_s1_t3000`. It also beats the matched mixture, +80 [+9, +155]. The only other cost to pass is 10 (+84 [+18, +151]; secondary, uncorrected).
- **Post hoc, the baseline set had a hole.** Fixed budgets start at k = 8, above the policy's steps. Walking a fixed 4 or 5 steps (mixed to 4.4) scores 2935, and PPO's lead over it is +55 [−11, +121] (`results_robustness.md`). The confidence stop is weak here because it commits at once in at least half the episodes (median 0 steps; PPO 3). So "take a few steps first" may explain much of the win, and learned *when to move* is not established.
- **Concentrated** (post hoc): positive on all 3 head seeds (CI excludes 0 on one). Junction graphs +186 [+98, +278], single roads +32 [−82, +153]. Without the 3 most favourable of 148 locations, +60 [−5, +123].
- **Only at low step counts.** From about 9 steps up, PPO is level with the baselines. Against frontier k = 39: cost 0 −50 [−98, +0], cost 20 −163 [−234, −94].
- **Free steps are not used:** at cost 0 the policy stops after 14 of 40 steps. On its training locations it matches k = 39, so with 108 locations there was little signal for walking further.
- Not a heading effect: PPO's road-axis share (79–90%) is below the frontier explorer's (97%).
- **Before claiming H5 in a paper:** put short budgets (k = 2–6) in the baseline set and test on new locations. This evaluation half is now used.
