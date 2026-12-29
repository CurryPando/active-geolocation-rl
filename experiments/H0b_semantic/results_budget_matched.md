# H0b: clue gain for the budget-40 frontier agent (eval split, exploratory)

Not part of the pre-registered test (added after the AI review, `docs/reviews/Phase2_critique.md` point 3). 100 evaluation locations × 5 starts × 3 head seeds; the agent is the H0a frontier explorer (`frontier_s1_k39`: one heading per node, 39 steps, ~38 nodes). Its belief is its own pooled views; clues use the frozen H0b parameters. The pre-registered G_sem(10) is the same quantity on top of the 10-hop reach-ball ceiling.

| Agent | Visual score | + clues | Clue gain | Any clue | Clue naming the true country | Misleading clue |
|---|---|---|---|---|---|---|
| Frontier agent, text inside the views it took | 3151 | 3170 | +19 [+2, +47] | 12.2% [6.6, 18.2] | 7.8% [3.6, 12.8] | 7.4% [3.4, 12.2] |
| Frontier agent, whole pano at every visited node (optimistic) | 3151 | 3195 | +44 [+11, +89] | 20.0% [12.6, 27.8] | 12.0% [6.0, 18.6] | 16.6% [10.0, 24.0] |
| Reach-ball ceiling, d = 10 (pre-registered G_sem) | 3010 | 3033 | +23 [+3, +51] | 16.2% [10.0, 23.2] | 8.8% [4.4, 14.0] | 12.6% [7.2, 18.8] |

Text inside the views taken: 8 of 100 locations have a non-zero gain (7 positive, 1 negative); largest: 2973 CN +1156, 0692 LB +283, 0509 LY +209.
Recomputed visual score matches the logged H0a episodes up to max |Δ| = 9.4 points: the env scores with WGS-84 geodesics, this script with haversine distances (< 0.5% apart).
