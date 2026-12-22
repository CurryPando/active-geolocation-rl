# H7 results: belief memory vs stacked views (written by `scripts/phase3/analyse.py`)

Split: **eval**, 148 locations, 740 starts, 3 head seed(s), one PPO run per head seed. Greedy policies, argmax decoder, forced commit. 95% cluster-bootstrap CIs over locations, scores averaged over seeds first.

Recipe branch, step cost 0, one policy trained per budget. Both arms commit with the same belief decoder D; only what the policy sees differs.

| Budget | Belief: score (steps) | Stack: score (steps) | Belief − stack |
|---|---|---|---|
| 8 | 3003 (7.9) | 2955 (7.7) | +48 [-9, +104] |
| 16 | 3046 (8.7) | 3021 (14.4) | +24 [-39, +88] |
| 24 | 3032 (11.0) | 3002 (19.2) | +30 [-28, +91] |
| 40 | 3103 (14.1) | 2986 (20.8) | +116 [+57, +181] |

Growth of the gap from budget 8 to 40: +69 [-4, +144]. **No detectable difference**: memory is not shown to be the bottleneck.
