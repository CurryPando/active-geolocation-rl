# H5 follow-up: is learned stopping better than a short fixed walk?

- **Status:** done 2026-12-21. The rule was written before any new location was scored; the test split was scored once.
- **Verdict:** **negative.** On 459 new locations the H5 policy ties the best simple stopping rule: +10 [−15, +34] against the best baseline using no more steps, +2 [−22, +24] against the best mix at its own 4.0 steps. It does beat short *fixed* walks (+91 [+55, +128], secondary); a confidence stop that first walks at least 2 steps does as well.
- **Milestone:** M1 (mechanism)
- **Compute:** laptop

## Hypothesis
The H5 policy beats the best simple stopping rule, short fixed walks included, at the same number of steps, on locations nobody has looked at.

Why it is needed: H5 passed its registered test, but its baseline set had no fixed budget below k = 8, a few locations carried the result, and that evaluation half is now used. See `docs/H5_followups.md`.

## Rule (fixed before scoring)
- **Test set:** the `test` split in `experiments/splits.json`: every location built for this follow-up (target 450), 5 starts each, 3 head seeds. Scored once by `h5_followup.py test`, which refuses a second run.
- **Primary policy:** `branch_c20_b40_belief`, the policy that passed H5, unchanged (weights in `runs/phase3/train/`).
- **Baselines:** never move; the scan-1 frontier explorer at k ∈ {2, 3, 4, 5, 6, 8, 16, 24, 32, 39}; the scan-1 confidence stop (Phase 1 α, β) at every τ with a minimum of 0, 2, 3 or 4 steps.
- **Pass:** both paired 95% CIs (cluster bootstrap over locations, scores averaged over head seeds) have a lower bound above 0:
  1. policy − best baseline using ≤ the policy's mean steps;
  2. policy − best mix of two baselines at the policy's own mean steps.
- **Otherwise H5 is negative:** a short fixed rule is not shown to be worse than learned stopping.
- The best baseline and mix are picked on the test locations themselves, as in H5. With 51 baselines this favours the baselines a little, so a pass is conservative.

**Secondary, reported either way:**
- Junction graphs against single roads. **Named hypothesis:** the lead is on junction graphs.
- The retrained policies (below), and the H5 policies at the other step costs.
- Results by head seed, without the 3, 5 and 10 most favourable locations, and against opponents picked on the old evaluation half.
- The share of views along the road axis.

## Choices left open in the plan

| Choice | Decision | Why |
|---|---|---|
| Confidence stop with minimum steps | Added, m ∈ {2, 3, 4} | It repairs the plain stop's weakness (committing at step 0). Larger m exceeds the policy's 4.4 steps. |
| Training signal for the retrained policies | `terminal` | H4 found nothing better, and `branch` came last on the evaluation half. |
| Primary policy | The existing one | A straight replication. The retrained one is secondary, in the same single evaluation. |
| Country cap | 16 in total, was 8 | At 8 the new seeds would yield only about 200 locations. The country mix is under Results. |

## Setup
- **Splits** are frozen in `experiments/splits.json`. New locations cannot reshuffle them.
- **New locations:** ids from 4000 (`sample_seeds.py --append --seed 1`), plus old seeds the country cap had skipped. Same build settings and leak checks as v2, and at least 1 km from every other location.
- **Retraining:** 256 locations (train + the used evaluation half), 5 costs × 3 seeds, cost picked on the 40 validation locations: 20 points per step, `results_retrain_val.md`. No retrained policy clearly beats the baselines there (best +8 [−53, +65]).
- **Degree feature:** policies see node degree divided by the training world's maximum (6). The simulator recomputed that maximum from whatever locations were loaded, so it is now fixed at 6.

```
uv run python scripts/phase2/baseline_study.py --short --fusion phase1   # short baselines, real environment
uv run python scripts/phase3/check_sim.py                                # simulator = real environment
uv run python scripts/phase3/h5_followup.py plan                         # old data only
uv run python scripts/phase3/h5_followup.py train
uv run python scripts/phase3/freeze_splits.py --add-test
uv run python scripts/phase3/h5_followup.py test                         # ONCE
```

## Early-exit check (old data, before the test)
`results_plan.md`. The primary policy keeps a small, uncertain lead over fixed walks (+21 [−49, +95] on validation, +44 [−15, +103] on the used evaluation half). It has **no lead over the confidence stop with minimum steps**: best mix −33 [−98, +23] and −7 [−51, +37].

The plan said to consider stopping here. We go on: the build costs only laptop time, validation has 40 locations, and new locations are the only way to settle it. The expected outcome is a negative H5. The rule above is unchanged.

## Results
`results.md`, written by `h5_followup.py test`. 459 locations × 5 starts, 3 head seeds. After scoring, only the wording of its verdict line was changed.

**The primary policy** scores 3029 points in 4.0 steps.

| Opponent | Policy − opponent | Kind |
|---|---|---|
| Best baseline using ≤ its steps (confidence stop, min 2 steps, τ = 2500) | +10 [−15, +34] | rule, test 1 |
| Best mix of two baselines at its steps | +2 [−22, +24] | rule, test 2 |
| Best mix of fixed walks at its steps | +91 [+55, +128] | secondary |
| Best baseline of the original H5 set (no short walks, no minimum steps) | +73 [+40, +106] | secondary |
| Frontier k = 39 | −69 [−116, −18] | secondary |

- **The H5 effect was real, but not specific to learning.** The win over the original baselines replicates, and stopping adaptively is worth about 90 points over a short fixed walk. The minimum-step confidence stop gets the same with two tuned numbers.
- **This is a tight null.** The CIs rule out a lead above about 25 points over the best mix. The per-location SD against the mix is 259, not the 414 planned for against fixed walks, so a true lead of about +34 would have had 80% power.
- **Not an artefact of picking opponents on the test set.** Against the mix picked on the old evaluation half: +9 [−15, +33]. Against the single baseline picked there: +27 [+1, +53], but with 0.3 more steps.
- **Junction graphs: not confirmed.** The policy is +40 [−1, +83] against the reference and +29 [−10, +70] against the mix on 195 junction graphs. The junction − single-road gap is +47 [+0, +96]: a hint at most.
- **More training data did not help.** The retrained policy (cost 20) scores 3017 in 3.5 steps, +3 [−23, +29] against its best mix. Its +37 [+8, +70] against the reference vanishes once steps are matched. No policy at any cost beats its best mix.
- **Steps:** 85% of the policy's views are along the road axis.

**Country mix.** The new set covers 100 countries (the original: 94), 18 of them not in the original set, at most 15 new locations from one country (LT). 195 of 459 are junction graphs (42%; original 44%). 33 locations come from old seeds the country cap had skipped.

**Checks**
- Cached cell scores of the original 296 locations are bit-identical after adding the new ones, and `check_sim.py` still passes.
- New locations are at least 1 km from every OSV-5M training image and 2.4 km (centroids) from every other location.
- The simulator matches the real environment on the new locations too: 4 baselines (including both opponents above), 3 head seeds, 3 of 27,540 episodes differ (mean score difference at most 0.2 points). One-off check after scoring, no script kept.

## What this means
- Do not claim that RL learns *when* to move better than a simple rule. The confidence stop with a minimum of 2–4 steps is the baseline to use from here on.
- The `test` split is now used. Another claim needs new locations again.
