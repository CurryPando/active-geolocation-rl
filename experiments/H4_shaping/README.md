# H4: Φ_true shaping with per-turn advantages

- **Status:** done 2026-12-21
- **Verdict:** **dead** by the criterion below: no arm's objective CI excludes 0, and none is reliably faster. Closest: `phi_expected`, +28 [−6, +61].
- **Milestone:** M1
- **Compute:** laptop (4 arms × 3 seeds, about 70 s per run)

## Hypothesis
`Φ_true` shaping with per-turn advantages beats terminal-only reward on sample efficiency or final score.

## Kill criterion (written before running; confirmed 2026-12-21, before the first run)
Objective = score − 5 × steps, the quantity every arm optimises. Contrasts are paired against `terminal` on the evaluation half.

- **Promising** if some arm's objective difference has a 95% CI above 0, *or* it reaches the terminal arm's final val objective in at most half the env steps on all 3 seeds.
- **Dead** if neither holds for any arm → terminal reward + critic only.
- Three arms are compared with one baseline, uncorrected. A lone CI that barely excludes 0 is weak evidence.

## Setup
- Arms (`georl.tier_s.ppo`): `terminal`; `phi_expected` (Φ = E_{g~P}[S(g, g\*)], calibrated belief α 0.36, β 0.90); `phi_argmax` (Φ = S(argmax P, g\*)); `branch` (fork a visited state into commit / look / move, play each out).
- Shaping is potential-based with Φ(terminal) = 0 and γ = 1, so all arms share one optimal policy. Only learning can differ.
- Env steps spent inside branches count towards that arm's total.
- Step cost 5 points, budget 40, belief memory, 3M env steps. Head seeds 0, 1, 2, one PPO run each (so seed-to-seed noise mixes head and PPO seeds).
- Train: 108 calibration locations. Val: the other 40 (curves, recipe choice). Eval: the 148 evaluation locations, once.
- `scripts/phase3/run_suite.py --stages h4`

## Results
`results.md`, written by `scripts/phase3/analyse.py --split eval`.

## Notes / surprises
- **The recipe picked on val did not hold up.** `branch` led on val (+51 [−2, +116]) and came last on eval (−27 [−63, +8]). With 40 val locations the choice was mostly noise. H5 and H7 use `branch` because it was fixed before the evaluation.
- `phi_expected` scores +40 [+7, +74] over terminal-only but uses 2.5 more steps, so its objective gain is not significant. Score alone was not the criterion; at most a lead for a follow-up.
- No arm reached the terminal arm's final val objective in half the steps on all seeds.
