# H0a results (written by `scripts/phase2/baseline_study.py`)

Evaluation half: 148 locations × 5 starts = 740 episodes; budget 40; head seeds [0, 1, 2]. Calibration half (148 locations) tunes k / scan / τ.
Scores are per-episode means over head seeds; CIs are 95% cluster bootstraps over locations (2000 resamples). Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out.
Confidence stop and oracle tie-break use α = 0.450, β = 0.75 (`--fusion phase1`).

## Policies (evaluation half)

| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |
|---|---|---|---|---|---|---|---|---|
| Never move (E2) | 2436 [2220, 2661] | 2408 [2114, 2716] | 2470 [2153, 2797] | 2436 | 773 | 0.0 | 0.0 | 2407–2457 |
| Look around 8 (E1) | 2869 [2613, 3114] | 2801 [2443, 3162] | 2956 [2613, 3293] | 2869 | 492 | 7.0 | 0.0 | 2803–2934 |
| Random walk, tuned (random_k39) | 2957 [2696, 3209] | 2883 [2528, 3237] | 3050 [2667, 3405] | 2957 | 505 | 39.0 | 17.8 | 2871–3046 |
| Frontier, tuned (frontier_s1_k39) | 3153 [2891, 3408] | 3051 [2701, 3396] | 3282 [2931, 3613] | 3153 | 359 | 38.8 | 38.0 | 3040–3209 |
| Confidence stop, tuned (confstop_s1_t4500) | 3147 [2890, 3404] | 3031 [2672, 3376] | 3296 [2949, 3629] | 3147 | 363 | 25.3 | 24.8 | 3040–3212 |
| Oracle E1 (privileged) | 3232 [2996, 3457] | 3214 [2906, 3526] | 3256 [2934, 3564] | 3232 | 342 | 5.4 | 0.0 | 3144–3292 |
| Oracle E2 (privileged) | 3669 [3432, 3886] | 3558 [3219, 3869] | 3810 [3503, 4098] | 3669 | 187 | 39.0 | 22.0 | 3591–3759 |

## Headroom ceilings (privileged, no step budget, evaluation half)

| Ceiling | Score | Single-road | Junction |
|---|---|---|---|
| All 8 views at the start node | 2869 [2613, 3113] | 2801 [2443, 3162] | 2956 [2613, 3293] |
| Best single view anywhere in the graph | 4460 [4313, 4587] | 4479 [4294, 4641] | 4436 [4205, 4629] |
| All views in the graph pooled | 3053 [2771, 3321] | 2972 [2590, 3359] | 3156 [2783, 3507] |

## Paired differences (evaluation half)

| Contrast | All | Single-road | Junction |
|---|---|---|---|
| **Movement headroom: oracle E2 − oracle E1** | +436 [+339, +538] | +344 [+219, +469] | +554 [+419, +710] |
| Null control (post hoc): oracle E2 − oracle E1 on donor views | +66 [+17, +119] | +50 [-4, +116] | +85 [+5, +184] |
| Look-around headroom: oracle E1 − look around | +364 [+299, +436] | +413 [+318, +516] | +300 [+222, +389] |
| Null control (post hoc): oracle E1 − look around on donor views | +126 [+87, +170] | +111 [+63, +165] | +146 [+85, +221] |
| Look around − never move | +433 [+314, +552] | +392 [+213, +565] | +485 [+333, +642] |
| Tuned frontier − look around | +284 [+191, +380] | +251 [+128, +373] | +326 [+188, +488] |
| Tuned confidence stop − look around | +279 [+183, +375] | +230 [+109, +348] | +340 [+200, +506] |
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
| 1500 | 2588 (0.4 st) | 2532 (0.3 st) |
| 2000 | 2670 (0.9 st) | 2607 (0.9 st) |
| 2500 | 2782 (1.9 st) | 2675 (1.9 st) |
| 3000 | 2890 (3.8 st) | 2757 (4.1 st) |
| 3250 | nan (nan st) | nan (nan st) |
| 3500 | 2996 (7.5 st) | 2847 (7.9 st) |
| 3750 | nan (nan st) | nan (nan st) |
| 4000 | 3106 (12.7 st) | 2936 (14.5 st) |
| 4250 | nan (nan st) | nan (nan st) |
| 4500 | 3147 (25.3 st) | 2955 (28.0 st) |

## Verdict (pre-registered criterion)

Movement headroom +436 [+339, +538]; non-privileged explorer beats look-around: yes (frontier +284 [+191, +380], confidence stop +279 [+183, +375]).
**Verdict: promising.**
