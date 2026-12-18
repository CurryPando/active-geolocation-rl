# H0a results (written by `scripts/phase2/baseline_study.py`)

Evaluation half: 148 locations × 5 starts = 740 episodes; budget 40; head seeds [0, 1, 2]. Calibration half (148 locations) tunes k / scan / τ.
Scores are per-episode means over head seeds; CIs are 95% cluster bootstraps over locations (2000 resamples). Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out. Median km is pooled over every (head seed, location, start) run.
Confidence stop and oracle tie-break use α = 0.450, β = 0.75 (`--fusion phase1`).

## Policies (evaluation half)

| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |
|---|---|---|---|---|---|---|---|---|
| Never move (E2) | 2436 [2220, 2661] | 2408 [2114, 2716] | 2470 [2153, 2797] | 2436 | 849 | 0.0 | 0.0 | 2407–2457 |
| Look around 8 (E1) | 2869 [2613, 3114] | 2801 [2443, 3162] | 2956 [2613, 3293] | 2869 | 495 | 7.0 | 0.0 | 2803–2934 |
| Random walk, tuned (random_k39) | 2957 [2696, 3209] | 2883 [2528, 3237] | 3050 [2667, 3405] | 2957 | 455 | 39.0 | 17.8 | 2871–3046 |
| Frontier, tuned (frontier_s1_k39) | 3153 [2891, 3408] | 3051 [2701, 3396] | 3282 [2931, 3613] | 3153 | 363 | 38.8 | 38.0 | 3040–3209 |
| Confidence stop, tuned (confstop_s1_t4500) | 3147 [2890, 3404] | 3031 [2672, 3376] | 3296 [2949, 3629] | 3147 | 366 | 25.3 | 24.8 | 3040–3212 |
| Oracle E1 (privileged) | 3232 [2996, 3457] | 3214 [2906, 3526] | 3256 [2934, 3564] | 3232 | 323 | 5.4 | 0.0 | 3144–3292 |
| Oracle E2 (privileged) | 3669 [3432, 3886] | 3558 [3219, 3869] | 3810 [3503, 4098] | 3669 | 190 | 39.0 | 22.0 | 3591–3759 |

## Headroom ceilings (privileged, no step budget, evaluation half)

| Ceiling | Score | Single-road | Junction |
|---|---|---|---|
| All 8 views at the start node | 2869 [2613, 3113] | 2801 [2443, 3162] | 2956 [2613, 3293] |
| Best single view anywhere in the graph | 4460 [4313, 4587] | 4479 [4294, 4641] | 4436 [4205, 4629] |
| All views in the graph pooled | 3053 [2771, 3321] | 2972 [2590, 3359] | 3156 [2783, 3507] |
| Road-axis views pooled (0° to an edge; post hoc) | 3157 [2895, 3410] | 3051 [2682, 3404] | 3292 [2934, 3633] |
| Side views pooled (90° to every edge; post hoc) | 2916 [2633, 3202] | 2855 [2484, 3253] | 2995 [2599, 3372] |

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

## Null controls for oracle luck (post hoc, evaluation half)

The oracle picks views using the truth, so part of its gain is picking lucky views. Each null keeps the oracle but breaks the link between evidence and truth. A null measures luck only in its own score regime: the original donor null sits where the score curve is flat (donors a median ~8,600 km away), so it understates luck. The surrogate-truth null keeps the real views and moves the target to a random point at a real look-around error distance (drawn from the calibration half), so its look-around score should sit near the real one. The band-donor null covers only locations with a donor in the band.

| Null | Locations | Look around | Oracle E1 | Oracle E2 | Luck: E2 − E1 | Real E2 − E1, same episodes | Luck: E1 − look around |
|---|---|---|---|---|---|---|---|
| None (real truth, real views) | 148 | 2869 | 3232 | 3669 | — | +436 [+339, +538] | — |
| Donor views, any distance (original) | 148 | 442 | 568 | 633 | +66 [+17, +119] | +436 [+339, +538] | +126 [+87, +170] |
| Surrogate truth at a real look-around distance (primary) | 148 | 1983 | 2260 | 2548 | +288 [+222, +354] | +436 [+339, +538] | +277 [+228, +330] |
| Donor views 300–1500 km away, other country (cross-check) | 128 | 2107 | 2336 | 2580 | +244 [+172, +327] | +421 [+323, +530] | +229 [+178, +285] |

Luck-corrected movement headroom = (oracle E2 − oracle E1) − (null E2 − null E1), paired per episode:

| Null | All | Single-road | Junction |
|---|---|---|---|
| Donor views, any distance (original) | +371 [+263, +484] | +294 [+158, +433] | +469 [+302, +644] |
| Surrogate truth at a real look-around distance (primary) | +149 [+96, +205] | +116 [+46, +182] | +191 [+122, +269] |
| Donor views 300–1500 km away, other country (cross-check) | +177 [+47, +307] | +42 [-134, +216] | +357 [+181, +536] |

Luck-corrected oracle E2 − tuned frontier (frontier_s1_k39) = (oracle E2 − frontier) − (null oracle E2 − null look around): does the oracle, minus its luck over look-around, still beat the non-privileged explorer?

| Null | All | Single-road | Junction |
|---|---|---|---|
| Donor views, any distance (original) | +324 [+207, +443] | +346 [+195, +514] | +297 [+120, +474] |
| Surrogate truth at a real look-around distance (primary) | -48 [-146, +52] | -27 [-157, +105] | -76 [-250, +59] |
| Donor views 300–1500 km away, other country (cross-check) | +17 [-121, +161] | -7 [-192, +186] | +49 [-158, +247] |

Original donor null by donor-to-truth distance (diagnostic; the bands are small):

| Donor distance | Episodes (locations) | Look around, null | Luck: E2 − E1 | Real E2 − E1, same episodes |
|---|---|---|---|---|
| 0–1500 km | 60 (12) | 2210 | +482 [+169, +852] | +320 [-78, +723] |
| 1500–3000 km | 120 (24) | 1120 | +24 [-41, +91] | +551 [+275, +865] |
| 3000–6000 km | 55 (11) | 311 | +37 [-6, +102] | +424 [+135, +746] |
| 6000–25000 km | 505 (101) | 84 | +29 [-18, +83] | +424 [+318, +535] |

## Confidence stop vs a matched fixed budget (post hoc, evaluation half)

Scan-1 confidence stop at each τ against the scan-1 frontier explorer with the smallest fixed budget k that takes at least as many steps, and against k = 39. Paired per episode; a positive score difference with fewer steps means the stop dominates.

| τ | Stop steps | vs k | k steps | Score: stop − fixed, all | Single-road | Junction |
|---|---|---|---|---|---|---|
| 3250 | 5.5 | 8 | 8.0 | -72 [-158, +11] | -49 [-181, +77] | -100 [-197, -7] |
| 3250 | 5.5 | 39 | 38.8 | -206 [-291, -122] | -199 [-330, -76] | -215 [-324, -107] |
| 3500 | 7.5 | 8 | 8.0 | -22 [-98, +52] | -10 [-122, +105] | -38 [-127, +50] |
| 3500 | 7.5 | 39 | 38.8 | -157 [-226, -89] | -160 [-253, -72] | -153 [-250, -53] |
| 3750 | 9.8 | 16 | 16.0 | -40 [-92, +14] | -43 [-127, +42] | -35 [-96, +26] |
| 3750 | 9.8 | 39 | 38.8 | -94 [-145, -41] | -106 [-174, -41] | -78 [-157, +5] |
| 4000 | 12.7 | 16 | 16.0 | +7 [-43, +61] | +3 [-72, +89] | +13 [-53, +77] |
| 4000 | 12.7 | 39 | 38.8 | -47 [-86, -5] | -60 [-117, -7] | -30 [-86, +32] |
| 4250 | 17.2 | 24 | 24.0 | +2 [-44, +48] | -8 [-77, +55] | +15 [-52, +88] |
| 4250 | 17.2 | 39 | 38.8 | -34 [-65, +0] | -38 [-86, +2] | -28 [-76, +28] |
| 4500 | 25.3 | 32 | 32.0 | -15 [-42, +11] | -31 [-68, +1] | +5 [-39, +49] |
| 4500 | 25.3 | 39 | 38.8 | -5 [-26, +17] | -20 [-53, +4] | +14 [-16, +56] |

## Heading relative to the road (post hoc ablation, evaluation half)

Road axis = the graph's edge bearings at a node. The ablation explorers are the scan-1 frontier explorer with the camera turned after every move, so they visit the same nodes at the same step cost and see different headings. Ceilings pool every node's views at that angle (no budget).

| Contrast | All | Single-road | Junction |
|---|---|---|---|
| Frontier facing +90° after each move − frontier (k 39) | -224 [-364, -99] | -221 [-397, -51] | -227 [-463, -31] |
| Frontier facing 180° after each move − frontier (k 39) | +23 [-38, +87] | -4 [-92, +88] | +56 [-14, +147] |
| Frontier facing +90° − look around | +60 [-56, +172] | +29 [-126, +185] | +99 [-58, +260] |
| Frontier (k 39) − all views pooled | +100 [+6, +195] | +80 [-30, +186] | +126 [-25, +314] |
| Frontier facing +90° − all views pooled | -124 [-219, -38] | -142 [-274, -8] | -101 [-219, +5] |
| Road-axis views pooled − all views pooled | +104 [+23, +183] | +80 [-21, +174] | +136 [+6, +281] |
| Side views pooled − all views pooled | -136 [-243, -45] | -117 [-234, -1] | -161 [-362, -15] |
| Road-axis views pooled − side views pooled | +241 [+105, +382] | +196 [+24, +374] | +297 [+80, +541] |

## Score vs. steps, frontier explorer (evaluation half)

| k | scan 1 | scan 3 | scan 8 | scan 1, side-facing (ablation) |
|---|---|---|---|---|
| 8 | 3018 (8 st) | 2844 (8 st) | 2896 (8 st) | 2797 (8 st) |
| 16 | 3098 (16 st) | 2926 (16 st) | 2922 (16 st) | 2795 (16 st) |
| 24 | 3117 (24 st) | 2964 (24 st) | 2935 (24 st) | 2855 (24 st) |
| 32 | 3163 (32 st) | 2981 (32 st) | 2944 (32 st) | 2908 (32 st) |
| 39 | 3153 (39 st) | 3004 (39 st) | 2953 (39 st) | 2929 (39 st) |

| τ | conf. stop scan 1 | conf. stop scan 8 |
|---|---|---|
| 1500 | 2588 (0.4 st) | 2532 (0.3 st) |
| 2000 | 2670 (0.9 st) | 2607 (0.9 st) |
| 2500 | 2782 (1.9 st) | 2675 (1.9 st) |
| 3000 | 2890 (3.8 st) | 2757 (4.1 st) |
| 3250 | 2946 (5.5 st) | 2814 (5.8 st) |
| 3500 | 2996 (7.5 st) | 2847 (7.9 st) |
| 3750 | 3059 (9.8 st) | 2895 (10.7 st) |
| 4000 | 3106 (12.7 st) | 2936 (14.5 st) |
| 4250 | 3119 (17.2 st) | 2945 (20.3 st) |
| 4500 | 3147 (25.3 st) | 2955 (28.0 st) |

## Verdict (pre-registered criterion)

Movement headroom +436 [+339, +538]; non-privileged explorer beats look-around: yes (frontier +284 [+191, +380], confidence stop +279 [+183, +375]).
**Verdict: promising.**
