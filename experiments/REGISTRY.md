# Experiment registry

| ID | Hypothesis (short) | Milestone | Phase | Status | Verdict | Dir |
|---|---|---|---|---|---|---|
| H0a | Perceptual headroom from moving | M1 | 2 | done 2026-12-16 | **promising**: oracle E2 − E1 +436 [+339, +538] (luck-only null +66); non-privileged frontier explorer +284 [+191, +380] over look-around; walking ahead beats turning around | `H0a_headroom/` |
| H0b | Semantic (text/symbol) headroom from moving | M1 | 2 | done | inconclusive (edge of small) | G_sem(10) +23 [+3, +51], R 6.2% [2.4, 11.0]; limited by recall (text rare within reach), not precision. A2 stays optional |
| H1 | Expected-score decoding beats argmax | M1 | 1 | done 2026-12-03 | **dead**: −39 pts vs argmax (−59 on multimodal), all 3 seeds; also loses in distribution (distance-space miscalibration) | `H1_decoder/` |
| H2 | A fusion rule stays calibrated as views grow | M1 | 1 | done 2026-12-03, revised after review | **promising (narrow)**: product rule collapses; β≈0.75 passes on every seed with CIs; no NLL-fit α/t^β rule is calibrated at both t=1 and t=8 | `H2_fusion/` (+ `results_mapillary.md`: Mapillary re-fit β = 0.9, α = 0.36, calibrated in score space; Phase 1 values overconfident there; calibrated belief is a worse stopping signal) |
| H3 | A VLM uses the belief summary | M1 probe | 3b | not started | — | |
| H4 | Φ_true shaping + per-turn advantages helps | M1 | 3 | not started | — | |
| H5 | RL with action costs learns *when* to move | M1 / M2 | 3 | not started | — | |
| H6 | Hypothesis conditioning improves recovery | M1 probe / M2 | 3b | not started | — | |
| H7 | Belief memory degrades less with horizon | M1 / M2 | 3 | not started | — | |
| H8 | OSM last-mile tool | later | — | not started | — | |

## Baselines

| ID | Baseline | Phase | Status | Headline | Dir |
|---|---|---|---|---|---|
| B0 | StreetCLIP 1-NN retrieval, OSV-5M test (20k queries) vs 1M train | 1 | done 2026-12-03 | 282 km median, 69.1% country, 19.8% @25 km | `B0_knn_streetclip/` |
| B1 | StreetCLIP geocell head (3,201 semantic cells), argmax, OSV-5M test | 1 | done 2026-12-03 | score 3606 vs B0 3395; 237 km median, 73.0% country, 7.6% @25 km | `B1_cell_head/` |
| B2 | Mapillary E1/E2 baselines, budget 40, 148 eval locations × 5 starts, 3 head seeds | 2 | done 2026-12-16 | never-move 2436, look-around 2869, frontier 3153, confidence stop 3147 (25 steps), oracle E2 3669 | `H0a_headroom/` |
