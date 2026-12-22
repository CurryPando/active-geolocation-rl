# H5 follow-up: planning numbers (written by `scripts/phase3/h5_followup.py plan`)

Old locations only. The baselines are the extended set: scan-1 frontier k = 2-6, 8, 16, 24, 32, 39, and the confidence stop with 0, 2, 3 or 4 minimum steps at every τ. 95% cluster-bootstrap CIs over locations.

## Validation (40 locations; also used to pick the policy)

| H5 policy, cost | Score | Steps | Reference | Policy − reference | Policy − best mix | Policy − mix of fixed walks |
|---|---|---|---|---|---|---|
| 0 | 2699 | 13.7 | `confstop_s1_m2_t3000` | -27 [-135, +64] | -39 [-123, +35] | +16 [-49, +83] |
| 2 | 2714 | 9.7 | `confstop_s1_m2_t3000` | -12 [-77, +49] | -18 [-74, +33] | +45 [-13, +115] |
| 5 | 2752 | 8.3 | `confstop_s1_m2_t3000` | +26 [-26, +77] | +22 [-29, +67] | +89 [+6, +185] |
| 10 | 2704 | 6.0 | `confstop_s1_m2_t3000` | -22 [-78, +34] | -23 [-77, +31] | +48 [-19, +125] |
| 20 | 2670 | 4.0 | `confstop_s1_m2_t1500` | -5 [-95, +77] | -33 [-98, +23] | +21 [-49, +95] |

## Used evaluation half (148 locations; post hoc)

| H5 policy, cost | Score | Steps | Reference | Policy − reference | Policy − best mix | Policy − mix of fixed walks |
|---|---|---|---|---|---|---|
| 0 | 3103 | 14.1 | `confstop_s1_m2_t4000` | -23 [-57, +13] | -24 [-58, +12] | +22 [-22, +68] |
| 2 | 3079 | 10.0 | `confstop_s1_m3_t3500` | -4 [-49, +40] | -15 [-54, +25] | +38 [-19, +99] |
| 5 | 3036 | 8.9 | `confstop_s1_m2_t3500` | -29 [-83, +21] | -42 [-82, -5] | +4 [-46, +53] |
| 10 | 3030 | 6.3 | `confstop_s1_m4_t2500` | +18 [-28, +63] | -4 [-46, +37] | +23 [-37, +82] |
| 20 | 2990 | 4.4 | `confstop_s1_m3_t2000` | +6 [-44, +57] | -7 [-51, +37] | +44 [-15, +103] |

## Spread and sample size (used evaluation half)

Primary policy − mix of fixed k = 4 and 5 at its own 4.4 steps: +55 [-11, +121]. Per-location SD 414. Locations needed = (2.8 × SD / lead)².

| True lead | Locations |
|---|---|
| +80 | 211 |
| +55 | 445 |
| +40 | 842 |
| +30 | 1496 |

On the 65 junction graphs: +120 [+19, +235], SD 451, 111 locations to detect +120.

On the 83 single-road graphs: +4 [-77, +85], SD 378, 78 locations to detect +120.
