# H5 follow-up: test result (written by `scripts/phase3/h5_followup.py report`)

459 new locations × 5 starts, 3 head seeds, scored once. 95% cluster-bootstrap CIs over locations, scores averaged over head seeds first. Rule: `README.md`, written before scoring.

## Primary: the H5 policy, unchanged

`branch_c20_b40_belief`: 3029 points in 4.0 steps.

| Test | Opponent | Opponent score (steps) | Policy − opponent |
|---|---|---|---|
| 1. Best baseline using ≤ its steps | `confstop_s1_m2_t2500` | 3020 (3.6) | +10 [-15, +34] |
| 2. Best mix at its steps | 0.74 × `confstop_s1_m2_t2500` + 0.26 × `confstop_s1_m2_t3000` | 3028 (4.0) | +2 [-22, +24] |

**H5 is negative**: at least one lower bound is not above 0, so learned stopping is not shown to beat the best simple stopping rule.

## Secondary: every policy

`branch` = the H5 policies, unchanged. `re_terminal` = retrained on 256 locations with terminal-only reward. The retrained policy's cost was picked on validation: **20**. Uncorrected for multiple looks.

| Policy | Score | Steps | − reference | − best mix | − mix of fixed walks | − original (k ≥ 8) reference | − frontier k = 39 | Road-axis views |
|---|---|---|---|---|---|---|---|---|
| `branch_c0_b40_belief` | 3113 | 13.6 | +9 [-15, +33] | +4 [-17, +26] | +77 [+49, +110] | +32 [+7, +58] | +16 [-13, +46] | 86% |
| `branch_c2_b40_belief` | 3115 | 9.4 | +12 [-12, +37] | +12 [-12, +36] | +116 [+85, +151] | +51 [+23, +80] | +18 [-16, +54] | 90% |
| `branch_c5_b40_belief` | 3079 | 8.1 | -17 [-38, +6] | -19 [-40, +4] | +91 [+58, +126] | +43 [+15, +70] | -19 [-58, +23] | 79% |
| `branch_c10_b40_belief` | 3075 | 5.8 | +24 [+2, +49] | +7 [-14, +31] | +114 [+82, +149] | +77 [+47, +109] | -23 [-61, +20] | 87% |
| **`branch_c20_b40_belief`** | 3029 | 4.0 | +10 [-15, +34] | +2 [-22, +24] | +91 [+55, +128] | +73 [+40, +106] | -69 [-116, -18] | 85% |
| `re_terminal_c0_b40_belief` | 3112 | 14.6 | +2 [-20, +25] | +2 [-20, +25] | +67 [+39, +100] | +31 [+7, +55] | +14 [-18, +48] | 84% |
| `re_terminal_c2_b40_belief` | 3075 | 8.0 | -21 [-46, +5] | -22 [-48, +3] | +88 [+54, +125] | +40 [+5, +72] | -23 [-59, +16] | 84% |
| `re_terminal_c5_b40_belief` | 3093 | 8.0 | -2 [-26, +20] | -4 [-27, +20] | +106 [+72, +142] | +58 [+26, +91] | -5 [-42, +36] | 91% |
| `re_terminal_c10_b40_belief` | 3073 | 6.7 | -2 [-32, +26] | -12 [-41, +16] | +101 [+66, +138] | +37 [+2, +71] | -25 [-65, +16] | 91% |
| **`re_terminal_c20_b40_belief`** | 3017 | 3.5 | +37 [+8, +70] | +3 [-23, +29] | +93 [+59, +127] | +61 [+26, +93] | -81 [-130, -32] | 85% |

## Secondary: primary policy, robustness

The rule picks the opponent on the test locations themselves, which favours the baselines a little. Opponents picked on the used evaluation half instead:

- best baseline `confstop_s1_m3_t2000`: +27 [+1, +53], policy uses +0.3 steps
- best mix 0.50 × `confstop_s1_m3_t2000` + 0.50 × `confstop_s1_m3_t2500`: +9 [-15, +33], policy uses -0.2 steps

| Subset | Locations | Primary − reference | Primary − best mix | Retrained − its best mix |
|---|---|---|---|---|
| All | 459 | +10 [-15, +34] | +2 [-22, +24] | +3 [-23, +29] |
| Junction (named secondary hypothesis) | 195 | +40 [-1, +83] | +29 [-10, +70] | +4 [-39, +48] |
| Single road | 264 | -12 [-43, +18] | -19 [-48, +10] | +3 [-27, +36] |
| Head seed 0 | 459 | -5 [-42, +32] | -11 [-45, +23] | -9 [-53, +34] |
| Head seed 1 | 459 | +21 [-20, +61] | +14 [-23, +50] | +30 [-12, +72] |
| Head seed 2 | 459 | +13 [-22, +46] | +1 [-32, +32] | -11 [-45, +21] |
| Without the 3 most favourable (per column) | 456 | +3 [-22, +27] | -5 [-28, +18] | -4 [-29, +20] |
| Without the 5 most favourable (per column) | 454 | -1 [-25, +23] | -8 [-31, +14] | -8 [-33, +16] |
| Without the 10 most favourable (per column) | 449 | -9 [-32, +13] | -15 [-37, +6] | -17 [-42, +7] |

Junction minus single road (primary − best mix): +47 [+0, +96]. Per-location SD of (primary − best mix): 259.

## Baselines on the test locations

| Baseline | Score | Steps |
|---|---|---|
| `never_move` | 2516 | 0.0 |
| `confstop_s1_t1500` | 2713 | 0.3 |
| `confstop_s1_t2000` | 2793 | 0.8 |
| `confstop_s1_t2500` | 2873 | 1.7 |
| `frontier_s1_k2` | 2878 | 2.0 |
| `confstop_s1_m2_t1500` | 2944 | 2.3 |
| `confstop_s1_m2_t2000` | 2979 | 2.8 |
| `frontier_s1_k3` | 2909 | 3.0 |
| `confstop_s1_t3000` | 2956 | 3.2 |
| `confstop_s1_m3_t1500` | 2966 | 3.3 |
| `confstop_s1_m2_t2500` | 3020 | 3.6 |
| `confstop_s1_m3_t2000` | 3002 | 3.8 |
| `frontier_s1_k4` | 2938 | 4.0 |
| `confstop_s1_m4_t1500` | 2989 | 4.4 |
| `confstop_s1_t3250` | 2998 | 4.4 |
| `confstop_s1_m3_t2500` | 3038 | 4.6 |
| `confstop_s1_m4_t2000` | 3017 | 4.7 |
| `frontier_s1_k5` | 2951 | 5.0 |
| `confstop_s1_m2_t3000` | 3051 | 5.0 |
| `confstop_s1_m4_t2500` | 3048 | 5.6 |
| `confstop_s1_m3_t3000` | 3067 | 6.0 |
| `frontier_s1_k6` | 2956 | 6.0 |
| `confstop_s1_t3500` | 3035 | 6.1 |
| `confstop_s1_m2_t3250` | 3075 | 6.2 |
| `confstop_s1_m4_t3000` | 3078 | 7.0 |
| `confstop_s1_m3_t3250` | 3091 | 7.0 |
| `confstop_s1_m2_t3500` | 3084 | 7.6 |
| `confstop_s1_m4_t3250` | 3096 | 7.9 |
| `frontier_s1_k8` | 2987 | 8.0 |
| `confstop_s1_t3750` | 3064 | 8.5 |
| `confstop_s1_m3_t3500` | 3100 | 8.5 |
| `confstop_s1_m4_t3500` | 3103 | 9.3 |
| `confstop_s1_m2_t3750` | 3098 | 9.8 |
| `confstop_s1_m3_t3750` | 3101 | 10.6 |
| `confstop_s1_m4_t3750` | 3105 | 11.3 |
| `confstop_s1_t4000` | 3081 | 12.0 |
| `confstop_s1_m2_t4000` | 3103 | 13.1 |
| `confstop_s1_m3_t4000` | 3105 | 13.7 |
| `confstop_s1_m4_t4000` | 3110 | 14.3 |
| `frontier_s1_k16` | 3058 | 16.0 |
| `confstop_s1_t4250` | 3083 | 17.6 |
| `confstop_s1_m2_t4250` | 3094 | 18.2 |
| `confstop_s1_m3_t4250` | 3095 | 18.6 |
| `confstop_s1_m4_t4250` | 3095 | 19.1 |
| `frontier_s1_k24` | 3085 | 24.0 |
| `confstop_s1_t4500` | 3090 | 26.4 |
| `confstop_s1_m2_t4500` | 3091 | 26.6 |
| `confstop_s1_m3_t4500` | 3093 | 26.8 |
| `confstop_s1_m4_t4500` | 3092 | 27.0 |
| `frontier_s1_k32` | 3088 | 32.0 |
| `frontier_s1_k39` | 3098 | 38.8 |
