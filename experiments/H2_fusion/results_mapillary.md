# H2 follow-up: (α, β) re-fit on Mapillary view sequences (written by `scripts/phase2/fit_fusion.py`)

Head seeds [0, 1, 2]; calibration / evaluation halves of the 296 locations as in H0a; 5 starts each. `look` = the 8 start headings (E1); `walk` = the first 24 views of the 1-heading frontier explorer (E2). Metrics on the evaluation half, mean over seeds. True cell = nearest cell centre.

Score calibration: `pred` is the belief's self-assessed E[S] of its argmax guess, `real` the realised score; score-ECE is the mean |pred − real| over 10 equal-count bins.

## look

| Rule | α | β | NLL t=1 | NLL t=4 | NLL t=8 | gap t=1 | gap t=4 | gap t=8 | pred/real t=1 | pred/real t=4 | pred/real t=8 | score-ECE t=1 | score-ECE t=4 | score-ECE t=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look best β | 0.367 | 0.90 | 5.33 | 4.91 | 4.76 | -0.006 | -0.023 | -0.020 | 2466/2436 | 2646/2753 | 2779/2869 | 200 | 231 | 276 |
| look β=0.7 | 0.281 | 0.70 | 5.42 | 4.91 | 4.79 | -0.035 | -0.021 | +0.003 | 1985/2436 | 2664/2753 | 3017/2869 | 458 | 217 | 251 |
| walk best β | 0.358 | 0.90 | 5.33 | 4.92 | 4.77 | -0.009 | -0.026 | -0.024 | 2420/2436 | 2602/2753 | 2737/2869 | 198 | 246 | 286 |
| walk β=0.7 | 0.225 | 0.70 | 5.62 | 5.00 | 4.78 | -0.051 | -0.048 | -0.030 | 1601/2436 | 2270/2753 | 2652/2869 | 835 | 509 | 320 |
| joint best β | 0.360 | 0.90 | 5.33 | 4.91 | 4.77 | -0.008 | -0.025 | -0.023 | 2432/2436 | 2613/2753 | 2748/2869 | 195 | 241 | 282 |
| joint β=0.7 | 0.237 | 0.70 | 5.56 | 4.97 | 4.77 | -0.048 | -0.042 | -0.023 | 1688/2436 | 2365/2753 | 2742/2869 | 748 | 416 | 282 |
| H2 sublinear 0.75 (same-seq calib) | 0.450 | 0.75 | 5.43 | 5.14 | 5.15 | +0.026 | +0.048 | +0.075 | 2820/2436 | 3283/2753 | 3529/2869 | 400 | 530 | 660 |
| H2 best (same-seq calib) | 0.591 | 0.95 | 5.80 | 5.14 | 4.95 | +0.081 | +0.047 | +0.045 | 3251/2436 | 3277/2753 | 3340/2869 | 816 | 524 | 472 |

## walk

| Rule | α | β | NLL t=1 | NLL t=8 | NLL t=16 | NLL t=24 | gap t=1 | gap t=8 | gap t=16 | gap t=24 | pred/real t=1 | pred/real t=8 | pred/real t=16 | pred/real t=24 | score-ECE t=1 | score-ECE t=8 | score-ECE t=16 | score-ECE t=24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look best β | 0.367 | 0.90 | 5.33 | 4.65 | 4.55 | 4.49 | -0.006 | -0.028 | -0.032 | -0.031 | 2466/2436 | 2889/3007 | 3029/3095 | 3112/3120 | 200 | 225 | 184 | 226 |
| look β=0.7 | 0.281 | 0.70 | 5.42 | 4.68 | 4.70 | 4.74 | -0.035 | -0.003 | +0.024 | +0.044 | 1985/2436 | 3125/3007 | 3447/3095 | 3620/3120 | 458 | 146 | 354 | 501 |
| walk best β | 0.358 | 0.90 | 5.33 | 4.65 | 4.55 | 4.49 | -0.009 | -0.032 | -0.036 | -0.036 | 2420/2436 | 2846/3007 | 2987/3095 | 3072/3120 | 198 | 251 | 212 | 208 |
| walk β=0.7 | 0.225 | 0.70 | 5.62 | 4.66 | 4.56 | 4.54 | -0.051 | -0.039 | -0.021 | -0.004 | 1601/2436 | 2761/3007 | 3127/3095 | 3326/3120 | 835 | 321 | 164 | 250 |
| joint best β | 0.360 | 0.90 | 5.33 | 4.65 | 4.55 | 4.49 | -0.008 | -0.031 | -0.035 | -0.035 | 2432/2436 | 2857/3007 | 2998/3095 | 3083/3120 | 195 | 244 | 207 | 212 |
| joint β=0.7 | 0.237 | 0.70 | 5.56 | 4.65 | 4.58 | 4.57 | -0.048 | -0.031 | -0.011 | +0.007 | 1688/2436 | 2852/3007 | 3207/3095 | 3401/3120 | 748 | 245 | 168 | 305 |
| H2 sublinear 0.75 (same-seq calib) | 0.450 | 0.75 | 5.43 | 5.05 | 5.21 | 5.32 | +0.026 | +0.074 | +0.099 | +0.117 | 2820/2436 | 3619/3007 | 3832/3095 | 3951/3120 | 400 | 611 | 737 | 831 |
| H2 best (same-seq calib) | 0.591 | 0.95 | 5.80 | 4.85 | 4.75 | 4.68 | +0.081 | +0.042 | +0.034 | +0.032 | 3251/2436 | 3440/3007 | 3511/3095 | 3557/3120 | 816 | 432 | 416 | 438 |

## 95% CIs for the adopted fit and the Phase 1 values (post hoc)

Cluster bootstrap over evaluation locations (2000 resamples). NLL, signed top-1 gap and pred − real are per-episode values averaged over head seeds. score-ECE pools every seed's episodes and is recomputed on each location resample, so its point value differs slightly from the seed-mean tables above.

**look, joint best β** (148 locations, 740 episodes)

| Metric | t=1 | t=4 | t=8 |
|---|---|---|---|
| NLL | 5.33 [5.05, 5.61] | 4.91 [4.61, 5.22] | 4.77 [4.46, 5.08] |
| Signed top-1 gap | -0.008 [-0.031, +0.012] | -0.025 [-0.054, +0.001] | -0.023 [-0.054, +0.006] |
| Self-assessed − realised score | -4 [-137, +133] | -140 [-278, -2] | -121 [-269, +28] |
| score-ECE | 184 [122, 298] | 204 [158, 341] | 270 [195, 388] |

**look, H2 sublinear 0.75 (same-seq calib)** (148 locations, 740 episodes)

| Metric | t=1 | t=4 | t=8 |
|---|---|---|---|
| NLL | 5.43 [5.09, 5.77] | 5.14 [4.72, 5.58] | 5.15 [4.65, 5.65] |
| Signed top-1 gap | +0.026 [+0.003, +0.047] | +0.048 [+0.018, +0.075] | +0.075 [+0.043, +0.106] |
| Self-assessed − realised score | +385 [+252, +528] | +530 [+381, +684] | +660 [+491, +828] |
| score-ECE | 385 [266, 529] | 530 [381, 684] | 660 [491, 828] |

**walk, joint best β** (148 locations, 740 episodes)

| Metric | t=1 | t=8 | t=16 | t=24 |
|---|---|---|---|---|
| NLL | 5.33 [5.05, 5.61] | 4.65 [4.33, 4.97] | 4.55 [4.22, 4.89] | 4.49 [4.15, 4.84] |
| Signed top-1 gap | -0.008 [-0.031, +0.012] | -0.031 [-0.065, +0.001] | -0.035 [-0.073, +0.001] | -0.035 [-0.074, +0.003] |
| Self-assessed − realised score | -4 [-137, +133] | -150 [-296, +6] | -97 [-245, +63] | -37 [-191, +127] |
| score-ECE | 184 [122, 298] | 201 [134, 343] | 179 [129, 314] | 200 [143, 333] |

**walk, H2 sublinear 0.75 (same-seq calib)** (148 locations, 740 episodes)

| Metric | t=1 | t=8 | t=16 | t=24 |
|---|---|---|---|---|
| NLL | 5.43 [5.09, 5.77] | 5.05 [4.54, 5.58] | 5.21 [4.63, 5.82] | 5.32 [4.69, 5.99] |
| Signed top-1 gap | +0.026 [+0.003, +0.047] | +0.074 [+0.039, +0.108] | +0.099 [+0.059, +0.137] | +0.117 [+0.073, +0.158] |
| Self-assessed − realised score | +385 [+252, +528] | +611 [+442, +784] | +737 [+552, +921] | +831 [+636, +1030] |
| score-ECE | 385 [266, 529] | 611 [442, 784] | 737 [552, 921] | 831 [636, 1030] |

## Caveat: the true cell is a proxy (post hoc)

The true cell is the cell centre nearest the start node. From a location's centroid, the nearest centre is a median 37.0 km away (p90 271 km, max 2381 km), and for 38 of 296 locations it lies in another country (small countries, borders, and the 4 countries with no cell). Sensitivity re-fit (joint, calibration half) without the episodes whose nearest cell is in another country:

| Head seed | α | β | Calibration episodes dropped (look / walk) |
|---|---|---|---|
| 0 | 0.364 | 0.90 | 120/740 / 120/740 |
| 1 | 0.390 | 0.90 | 120/740 / 120/740 |
| 2 | 0.382 | 0.90 | 120/740 / 120/740 |

Full joint fit, same seeds: α 0.352–0.366, β 0.90.

<!-- hand-written below: kept by fit_fusion.py across re-runs -->

## Summary (2026-12-16)

- **Fit:** β = 0.9, α = 0.36 on every head seed (α 0.352–0.366 joint) and on both sequence types (look 0.367, walk 0.358). Phase 1's OSV-5M fits do not transfer.
  - *Proxy-truth sensitivity (after review):* the true cell is the nearest cell centre, which is in another country for 38 of 296 locations. Re-fitting without the episodes whose nearest cell is in another country keeps β = 0.9 but raises α to 0.364–0.390, a shift of 0.012–0.024. That is larger than the seed spread (0.014). The proxy makes the fitted belief slightly less sharp; the conclusions below do not depend on it.
- **Calibrated in score space, slightly underconfident:** self-assessed minus realised score is −4 [−137, +133] at t = 1 and −37 [−191, +127] at t = 24 (walk). In between it dips to about −150, and the CI excludes 0 only once (look t = 4: −140 [−278, −2]). Top-1 gap −0.01 to −0.04; every CI includes 0. CIs: "95% CIs" section above (added after the review).
- **Phase 1 values (α 0.45, β 0.75) are overconfident on Mapillary:** at t = 24 the belief over-predicts by +831 [+636, +1030]; top-1 gap +0.117 [+0.073, +0.158]; and NLL *rises* after t = 8. Every overconfidence CI excludes 0 from t = 1 on.
- Argmax decoding does not depend on (α, β) without a prior, so scores of non-stopping policies are unchanged.

## Consequence for the confidence stop (baseline study re-run, `experiments/H0a_headroom/results_refit.md`)

Calibration made the stopping rule *worse*. Score vs mean steps, scan-1 confidence stop, evaluation half:

| Belief for the stop | ~2 steps | ~8 steps | ~13 steps | ~25 steps | best |
|---|---|---|---|---|---|
| Phase 1 (0.45, 0.75), overconfident | 2782 (1.9) | 2996 (7.5) | 3106 (12.7) | 3147 (25.3) | 3147 (25.3) |
| Mapillary fit (0.36, 0.90), calibrated | 2698 (2.2) | 2945 (8.7) | 3031 (13.5) | 3131 (27.3) | 3152 (37.1) |
| Fixed budget, frontier scan 1 (no stopping) | — | 3018 (8) | 3098 (16) | 3117 (24) | 3163 (32) |

The calibrated stop is dominated by a fixed budget: at several τ it scores significantly below the next fixed budget up (8.7 steps vs k = 16: −153 [−244, −60]). The Phase 1 stop *matches* a fixed budget with fewer steps but has no score advantage (12.7 steps vs k = 16: +7 [−43, +61]; paired cluster-bootstrap CIs in `../H0a_headroom/results.md` and `results_refit.md`, added after the review). A good stopping signal needs to *rank* episodes by how much more evidence would help; with β = 0.9 the self-assessed score saturates as views accumulate (α/t^β shrinks the pooled evidence almost as fast as it grows), so it separates "settled" from "still ambiguous" episodes less well than β = 0.75. Calibration and stopping value are different properties.

**Decision:** use (0.36, 0.90) wherever probabilities are read as probabilities (smooth Φ_true, belief summaries, expected-score decoding). For the stopping *baseline* that H5 must beat, keep the stronger Phase 1-parameter stop (3106 at 12.7 steps), and report both.
