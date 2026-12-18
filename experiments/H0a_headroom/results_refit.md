# H0a results (written by `scripts/phase2/baseline_study.py`)

Evaluation half: 148 locations × 5 starts = 740 episodes; budget 40; head seeds [0, 1, 2]. Calibration half (148 locations) tunes k / scan / τ.
Scores are per-episode means over head seeds; CIs are 95% cluster bootstraps over locations (2000 resamples). Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out. Median km is pooled over every (head seed, location, start) run.
Confidence stop and oracle tie-break use α = 0.360, β = 0.90 (`--fusion mapillary`).

## Policies (evaluation half)

| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |
|---|---|---|---|---|---|---|---|---|
| Never move (E2) | 2436 [2220, 2661] | 2408 [2114, 2716] | 2470 [2153, 2797] | 2436 | 849 | 0.0 | 0.0 | 2407–2457 |
| Look around 8 (E1) | 2869 [2613, 3114] | 2801 [2443, 3162] | 2956 [2613, 3293] | 2869 | 495 | 7.0 | 0.0 | 2803–2934 |
| Random walk, tuned (random_k39) | 2957 [2696, 3209] | 2883 [2528, 3237] | 3050 [2667, 3405] | 2957 | 455 | 39.0 | 17.8 | 2871–3046 |
| Frontier, tuned (frontier_s1_k39) | 3153 [2891, 3408] | 3051 [2701, 3396] | 3282 [2931, 3613] | 3153 | 363 | 38.8 | 38.0 | 3040–3209 |
| Confidence stop, tuned (confstop_s1_t4500) | 3152 [2891, 3407] | 3050 [2699, 3395] | 3282 [2931, 3614] | 3152 | 363 | 37.1 | 36.4 | 3039–3210 |
| Oracle E1 (privileged) | 3200 [2961, 3426] | 3158 [2843, 3483] | 3252 [2933, 3561] | 3200 | 356 | 5.3 | 0.0 | 3110–3251 |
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

## Null controls for oracle luck (post hoc, evaluation half)

The oracle picks views using the truth, so part of its gain is picking lucky views. Each null keeps the oracle but breaks the link between evidence and truth. A null measures luck only in its own score regime: the original donor null sits where the score curve is flat (donors a median ~8,600 km away), so it understates luck. The surrogate-truth null keeps the real views and moves the target to a random point at a real look-around error distance (drawn from the calibration half), so its look-around score should sit near the real one. The band-donor null covers only locations with a donor in the band.

| Null | Locations | Look around | Oracle E1 | Oracle E2 | Luck: E2 − E1 | Real E2 − E1, same episodes | Luck: E1 − look around |
|---|---|---|---|---|---|---|---|
| None (real truth, real views) | 148 | 2869 | 3200 | 3603 | — | +403 [+304, +505] | — |
| Donor views, any distance (original) | 148 | 442 | 564 | 619 | +55 [+9, +105] | +403 [+304, +505] | +122 [+84, +168] |

Luck-corrected movement headroom = (oracle E2 − oracle E1) − (null E2 − null E1), paired per episode:

| Null | All | Single-road | Junction |
|---|---|---|---|
| Donor views, any distance (original) | +348 [+239, +457] | +309 [+169, +450] | +399 [+227, +570] |

Luck-corrected oracle E2 − tuned frontier (frontier_s1_k39) = (oracle E2 − frontier) − (null oracle E2 − null look around): does the oracle, minus its luck over look-around, still beat the non-privileged explorer?

| Null | All | Single-road | Junction |
|---|---|---|---|
| Donor views, any distance (original) | +273 [+160, +387] | +308 [+162, +470] | +229 [+62, +394] |

Original donor null by donor-to-truth distance (diagnostic; the bands are small):

| Donor distance | Episodes (locations) | Look around, null | Luck: E2 − E1 | Real E2 − E1, same episodes |
|---|---|---|---|---|
| 0–1500 km | 60 (12) | 2210 | +479 [+168, +844] | +451 [+108, +798] |
| 1500–3000 km | 120 (24) | 1120 | +16 [-50, +89] | +534 [+271, +840] |
| 3000–6000 km | 55 (11) | 311 | +47 [+3, +122] | +421 [+108, +808] |
| 6000–25000 km | 505 (101) | 84 | +14 [-28, +61] | +364 [+253, +479] |

## Confidence stop vs a matched fixed budget (post hoc, evaluation half)

Scan-1 confidence stop at each τ against the scan-1 frontier explorer with the smallest fixed budget k that takes at least as many steps, and against k = 39. Paired per episode; a positive score difference with fewer steps means the stop dominates.

| τ | Stop steps | vs k | k steps | Score: stop − fixed, all | Single-road | Junction |
|---|---|---|---|---|---|---|
| 2500 | 8.7 | 16 | 16.0 | -153 [-244, -60] | -114 [-261, +29] | -202 [-308, -103] |
| 2500 | 8.7 | 39 | 38.8 | -207 [-306, -111] | -178 [-322, -34] | -245 [-370, -126] |
| 3000 | 13.5 | 16 | 16.0 | -67 [-142, +7] | -60 [-185, +64] | -76 [-143, -4] |
| 3000 | 13.5 | 39 | 38.8 | -121 [-190, -59] | -123 [-232, -25] | -119 [-189, -52] |
| 3250 | 15.8 | 16 | 16.0 | -39 [-103, +27] | -31 [-129, +74] | -51 [-123, +26] |
| 3250 | 15.8 | 39 | 38.8 | -94 [-143, -47] | -94 [-164, -24] | -93 [-159, -29] |
| 3500 | 18.6 | 24 | 24.0 | -29 [-80, +24] | -59 [-131, +18] | +10 [-54, +81] |
| 3500 | 18.6 | 39 | 38.8 | -64 [-104, -25] | -88 [-145, -36] | -33 [-85, +24] |
| 3750 | 22.1 | 24 | 24.0 | -12 [-58, +34] | -34 [-104, +37] | +18 [-42, +77] |
| 3750 | 22.1 | 39 | 38.8 | -47 [-80, -15] | -64 [-119, -14] | -26 [-61, +8] |
| 4000 | 27.3 | 32 | 32.0 | -32 [-62, -3] | -41 [-89, -2] | -20 [-62, +19] |
| 4000 | 27.3 | 39 | 38.8 | -22 [-47, +0] | -30 [-76, +3] | -11 [-35, +14] |
| 4250 | 32.3 | 39 | 38.8 | -17 [-34, -2] | -25 [-60, -1] | -6 [-14, +2] |
| 4500 | 37.1 | 39 | 38.8 | -1 [-3, +1] | -1 [-5, +1] | -0 [-2, +2] |

## Heading relative to the road (post hoc ablation, evaluation half)

Road axis = the graph's edge bearings at a node. The ablation explorers are the scan-1 frontier explorer with the camera turned after every move, so they visit the same nodes at the same step cost and see different headings. Ceilings pool every node's views at that angle (no budget).

| Contrast | All | Single-road | Junction |
|---|---|---|---|
| Frontier (k 39) − all views pooled | +100 [+6, +195] | +80 [-30, +186] | +126 [-25, +314] |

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
