# H0a results (written by `scripts/phase2/baseline_study.py`)

Evaluation half: 148 locations × 5 starts = 740 episodes; budget 40; head seeds [0, 1, 2]. Calibration half (148 locations) tunes k / scan / τ.
Scores are per-episode means over head seeds; CIs are 95% cluster bootstraps over locations (2000 resamples). Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out.
Confidence stop and oracle tie-break use α = 0.360, β = 0.90 (`--fusion mapillary`).

## Policies (evaluation half)

| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |
|---|---|---|---|---|---|---|---|---|
| Never move (E2) | 2436 [2220, 2661] | 2408 [2114, 2716] | 2470 [2153, 2797] | 2436 | 773 | 0.0 | 0.0 | 2407–2457 |
| Look around 8 (E1) | 2869 [2613, 3114] | 2801 [2443, 3162] | 2956 [2613, 3293] | 2869 | 492 | 7.0 | 0.0 | 2803–2934 |
| Random walk, tuned (random_k39) | 2957 [2696, 3209] | 2883 [2528, 3237] | 3050 [2667, 3405] | 2957 | 505 | 39.0 | 17.8 | 2871–3046 |
| Frontier, tuned (frontier_s1_k39) | 3153 [2891, 3408] | 3051 [2701, 3396] | 3282 [2931, 3613] | 3153 | 359 | 38.8 | 38.0 | 3040–3209 |
| Confidence stop, tuned (confstop_s1_t4500) | 3152 [2891, 3407] | 3050 [2699, 3395] | 3282 [2931, 3614] | 3152 | 360 | 37.1 | 36.4 | 3039–3210 |
| Oracle E1 (privileged) | 3200 [2961, 3426] | 3158 [2843, 3483] | 3252 [2933, 3561] | 3200 | 363 | 5.3 | 0.0 | 3110–3251 |
| Oracle E2 (privileged) | 3603 [3360, 3824] | 3504 [3175, 3823] | 3728 [3410, 4026] | 3603 | 216 | 39.4 | 22.4 | 3495–3713 |

## Headroom ceilings (privileged, no step budget, evaluation half)

| Ceiling | Score | Single-road | Junction |
|---|---|---|---|
| All 8 views at the start node | 2869 [2613, 3113] | 2801 [2443, 3162] | 2956 [2613, 3293] |
| Best single view anywhere in the graph | 4460 [4313, 4587] | 4479 [4294, 4641] | 4436 [4205, 4629] |
| All views in the graph pooled | 3053 [2771, 3321] | 2972 [2590, 3359] | 3156 [2783, 3507] |

## Paired differences (evaluation half)

| Contrast | All | Single-road | Junction |
|---|---|---|---|
| **Movement headroom: oracle E2 − oracle E1** | +403 [+304, +505] | +346 [+213, +476] | +476 [+345, +634] |
| Null control (post hoc): oracle E2 − oracle E1 on donor views | +55 [+9, +105] | +37 [-11, +96] | +77 [-2, +170] |
| Look-around headroom: oracle E1 − look around | +331 [+265, +403] | +358 [+268, +463] | +297 [+220, +384] |
| Null control (post hoc): oracle E1 − look around on donor views | +122 [+84, +168] | +108 [+58, +164] | +141 [+81, +214] |
| Look around − never move | +433 [+314, +552] | +392 [+213, +565] | +485 [+333, +642] |
| Tuned frontier − look around | +284 [+191, +380] | +251 [+128, +373] | +326 [+188, +488] |
| Tuned confidence stop − look around | +283 [+190, +380] | +249 [+126, +370] | +326 [+189, +489] |
| Tuned random walk − look around | +88 [+30, +150] | +82 [+6, +158] | +95 [-1, +193] |

## Score vs. steps, frontier explorer (evaluation half)

| k | scan 1 | scan 3 | scan 8 |
|---|---|---|---|
| 8 | 3018 (8 st) | 2844 (8 st) | 2896 (8 st) |
| 16 | 3098 (16 st) | 2926 (16 st) | 2922 (16 st) |
| 24 | 3117 (24 st) | 2964 (24 st) | 2935 (24 st) |
| 32 | 3163 (32 st) | 2981 (32 st) | 2944 (32 st) |
| 39 | 3153 (39 st) | 3004 (39 st) | 2953 (39 st) |

| τ | conf. stop scan 1 | conf. stop scan 8 |
|---|---|---|
| 1500 | 2698 (2.2 st) | 2615 (2.2 st) |
| 2000 | 2818 (4.6 st) | 2713 (5.3 st) |
| 2500 | 2945 (8.7 st) | 2792 (9.8 st) |
| 3000 | 3031 (13.5 st) | 2885 (14.8 st) |
| 3250 | 3059 (15.8 st) | 2898 (17.4 st) |
| 3500 | 3089 (18.6 st) | 2935 (21.0 st) |
| 3750 | 3106 (22.1 st) | 2938 (24.8 st) |
| 4000 | 3131 (27.3 st) | 2949 (29.3 st) |
| 4250 | 3136 (32.3 st) | 2949 (33.6 st) |
| 4500 | 3152 (37.1 st) | 2953 (37.5 st) |

## Verdict (pre-registered criterion)

Movement headroom +403 [+304, +505]; non-privileged explorer beats look-around: yes (frontier +284 [+191, +380], confidence stop +283 [+190, +380]).
**Verdict: promising.**
