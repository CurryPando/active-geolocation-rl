# H4 results: credit assignment (written by `scripts/phase3/analyse.py`)

Split: **eval**, 148 locations, 740 starts, 3 head seed(s), one PPO run per head seed. Greedy policies, argmax decoder, forced commit. 95% cluster-bootstrap CIs over locations, scores averaged over seeds first.

Objective = score − 5 × steps, which is what every arm optimises.

| Arm | Score | Steps | Objective | Objective − terminal | Score − terminal |
|---|---|---|---|---|---|
| terminal | 3052 | 6.8 | 3018 | — | — |
| phi_expected | 3092 | 9.3 | 3045 | +28 [-6, +61] | +40 [+7, +74] |
| phi_argmax | 3074 | 7.8 | 3035 | +17 [-21, +53] | +22 [-16, +58] |
| branch | 3036 | 8.9 | 2991 | -27 [-63, +8] | -16 [-51, +18] |

## Sample efficiency (val locations, 3-point moving average)

Env steps, including branch rollouts, until the arm first reaches the terminal arm's *final* val objective for the same head seed. The learning curves are noisy (40 locations), so read this with the table above.

| Arm | seed 0 | seed 1 | seed 2 | Mean objective over training |
|---|---|---|---|---|
| terminal | 0.49M | 3.01M | 0.66M | 2650 |
| phi_expected | 0.66M | 1.80M | 0.49M | 2652 |
| phi_argmax | 0.49M | never | 0.49M | 2663 |
| branch | 0.66M | 2.01M | 0.66M | 2670 |
