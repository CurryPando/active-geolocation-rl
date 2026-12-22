# H5 results: learning when to move (written by `scripts/phase3/analyse.py`)

Split: **eval**, 148 locations, 740 starts, 3 head seed(s), one PPO run per head seed. Greedy policies, argmax decoder, forced commit. 95% cluster-bootstrap CIs over locations, scores averaged over seeds first.

Recipe (picked on val from H4): **branch**. Primary cost (picked on val): **20** points per step. The other costs are secondary: five looks at one test, uncorrected.

Reference = best baseline using ≤ the policy's mean steps (the PLAN.md §8 test). Matched mixture = best randomised mix of two baselines at the *same* mean steps. The baseline grid is coarse, so the reference may use several fewer steps than the policy, which flatters the policy; the mixture removes that.

| Cost | Score | Steps | Moves | Reference (steps) | Policy − reference | Policy − matched mixture | − frontier k = 39 | − look around |
|---|---|---|---|---|---|---|---|---|
| 0 | 3103 | 14.1 | 12.3 | confstop_s1_t4000 (12.7) | -3 [-36, +31] | -8 [-40, +27] | -50 [-98, +0] | +234 [+150, +326] |
| 2 | 3079 | 10.0 | 9.4 | confstop_s1_t3750 (9.8) | +21 [-28, +67] | +18 [-30, +64] | -73 [-135, -11] | +211 [+117, +314] |
| 5 | 3036 | 8.9 | 6.5 | frontier_s1_k8 (8.0) | +18 [-36, +72] | -4 [-41, +30] | -117 [-175, -59] | +167 [+85, +260] |
| 10 | 3030 | 6.3 | 6.0 | confstop_s1_t3250 (5.5) | +84 [+18, +151] | +61 [+10, +109] | -123 [-189, -56] | +161 [+73, +258] |
| **20** | 2990 | 4.4 | 4.3 | confstop_s1_t3000 (3.8) | +100 [+23, +180] | +80 [+9, +155] | -163 [-234, -94] | +121 [+33, +216] |

## Verdict (primary cost)

**Pass** on score: +100 [+23, +180] vs confstop_s1_t3000.

## Headings of the views taken

Share of distinct views along a road (0°) and facing the roadside (90°), from graph edge bearings. A gain that comes with a higher road-axis share than the frontier explorer's may only be the Phase 2 heading effect.

| Policy | Road axis | Roadside | Distinct views |
|---|---|---|---|
| Frontier, scan 1, k = 39 | 97% | 1% | 39.7 |
| Frontier, side-facing, k = 39 | 8% | 76% | 39.7 |
| PPO, cost 0 | 86% | 3% | 14.9 |
| PPO, cost 2 | 90% | 2% | 10.9 |
| PPO, cost 5 | 79% | 6% | 9.0 |
| PPO, cost 10 | 87% | 3% | 7.3 |
| PPO, cost 20 | 86% | 3% | 5.4 |

For scale only (Phase 2, same half): pooling every road-axis view scores 3157; oracle E2 scores 3669 and is a loose, mostly-luck ceiling, not a gap to close.

![Score against steps](pareto.png)
