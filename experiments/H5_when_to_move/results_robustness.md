# H5 primary contrast: robustness (post hoc, written by `scripts/phase3/robustness.py`)

Policy `branch_c20_b40_belief`; reference `confstop_s1_t3000`; matched mixture = 0.65 × `confstop_s1_t3000` + 0.35 × `confstop_s1_t3250`. 95% cluster-bootstrap CIs over locations.

| Subset | Policy − reference | Policy − matched mixture |
|---|---|---|
| All | +100 [+23, +180] | +80 [+9, +155] |
| Head seed 0 | +86 [-6, +179] | +71 [-18, +162] |
| Head seed 1 | +140 [+41, +237] | +116 [+30, +205] |
| Head seed 2 | +73 [-24, +172] | +53 [-34, +142] |
| Single-road | +32 [-82, +153] | +26 [-80, +142] |
| Junction | +186 [+98, +278] | +149 [+70, +231] |
| Without the 3 locations that favour the policy most | +60 [-5, +123] | +43 [-16, +100] |
| Without the 5 locations that favour the policy most | +41 [-19, +95] | +27 [-29, +77] |
| Without the 10 locations that favour the policy most | +9 [-45, +61] | -4 [-52, +44] |

Locations where the policy is better / equal / worse than the reference: 82 / 19 / 47. Dropping only favourable locations is deliberately one-sided.

| | Mean steps | p10 / p50 / p90 steps |
|---|---|---|
| `branch_c20_b40_belief` | 4.4 | 0 / 3 / 11 |
| `confstop_s1_t3000` | 3.8 | 0 / 0 / 11 |

## Short fixed budgets (post hoc)

Scan-1 frontier explorer at budgets the pre-registered grid leaves out. The policy uses 4.4 mean steps.

| Fixed budget k | Score | Steps | Policy − fixed |
|---|---|---|---|
| 2 | 2851 | 2.0 | +139 [+62, +222] |
| 3 | 2895 | 3.0 | +94 [+27, +170] |
| 4 | 2923 | 4.0 | +66 [-3, +138] |
| 5 | 2954 | 5.0 | +36 [-29, +99] |
| 6 | 3005 | 6.0 | -15 [-72, +40] |
| mix of 4 and 5 at the policy's steps | 2935 | 4.4 | +55 [-11, +121] |
