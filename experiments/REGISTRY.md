# Experiment registry

| ID | Hypothesis (short) | Milestone | Phase | Status | Verdict | Dir |
|---|---|---|---|---|---|---|
| H0a | Perceptual headroom from moving | M1 | 2 | done 2026-12-16, revised 2026-12-17 after review | **promising**: non-privileged frontier explorer +284 [+191, +380] over look-around; oracle E2 − E1 +436 [+339, +538], but its luck in the real score regime is +288 (not +66): luck-corrected +149 [+96, +205], and the luck-corrected oracle does not beat the frontier explorer. Road-axis headings carry the gain (+361 per view vs roadside) | `H0a_headroom/` |
| H0b | Semantic (text/symbol) headroom from moving | M1 | 2 | done 2026-12-17 | inconclusive (edge of small): G_sem(10) +23 [+3, +51] over the 10-hop reach-ball ceiling, R 6.2% [2.4, 11.0]; 3 of 100 locations give 87% of the gain; limited by recall (text rare within reach), not precision. A2 stays optional | `H0b_semantic/` |
| H1 | Expected-score decoding beats argmax | M1 | 1 | done 2026-12-03 | **dead**: −39 pts vs argmax (−59 on multimodal), all 3 seeds; also loses in distribution (distance-space miscalibration) | `H1_decoder/` |
| H2 | A fusion rule stays calibrated as views grow | M1 | 1 | done 2026-12-03, revised after review | **promising (narrow)**: product rule collapses; β≈0.75 passes on every seed with CIs; no NLL-fit α/t^β rule is calibrated at both t=1 and t=8 | `H2_fusion/` (+ `results_mapillary.md`: Mapillary re-fit β = 0.9, α = 0.36, calibrated in score space; Phase 1 values overconfident there; calibrated belief is a worse stopping signal) |
| H3 | A VLM uses the belief summary | M1 probe | 3b | done 2026-12-26 | **promising (narrow)**: Qwen3.5-4B reads the belief (+572 [+492, +652] over the photo alone, +1215 over a swapped belief) but does not beat the no-VLM decoder (+35 [−23, +94]); same for the 9B. M2 keeps `commit(D)` | `H3_belief_text/` |
| H4 | Φ_true shaping + per-turn advantages helps | M1 | 3 | done 2026-12-21 | **dead**: no arm beats terminal-only on score − cost (best: Φ expected +28 [−6, +61]); branch-compare led on val but not on eval (−27 [−63, +8]) | `H4_shaping/` |
| H5 | RL with action costs learns *when* to move | M1 / M2 | 3 | done 2026-12-21, follow-up on new locations done 2026-12-21 | **negative (M1)**: on 459 new locations the policy ties a confidence stop with a minimum number of steps (+2 [−22, +24] at equal steps). It beats short fixed walks (+91 [+55, +128]) and the original baseline set (+73 [+40, +106]), so the first test (+100 [+23, +180]) replicates but is not specific to learning; no gain over frontier k = 39 | `H5_when_to_move/`, `H5_followup/` |
| H6 | Hypothesis conditioning improves recovery | M1 probe / M2 | 3b | done 2026-12-26 | **inconclusive**: recovery +4.6 pp [+2.2, +7.0] on deceptive starts, but −198 points [−263, −138] on confident-right ones; the 9B fails the recovery test (+3.0 pp [−0.7, +7.0]). The no-VLM 4-view decoder recovers more (31.1% against 21.5%) | `H6_hypotheses/` |
| H7 | Belief memory degrades less with horizon | M1 / M2 | 3 | done 2026-12-21 | **dead** by criterion, weak test: gap growth +69 [−4, +144]; policies rarely used long budgets | `H7_memory/` |
| H8 | OSM last-mile tool | later | — | not started | — | |

## Baselines

| ID | Baseline | Phase | Status | Headline | Dir |
|---|---|---|---|---|---|
| B0 | StreetCLIP 1-NN retrieval, OSV-5M test (20k queries) vs 1M train | 1 | done 2026-12-03 | 282 km median, 69.1% country, 19.8% @25 km | `B0_knn_streetclip/` |
| B1 | StreetCLIP geocell head (3,201 semantic cells), argmax, OSV-5M test | 1 | done 2026-12-03 | score 3606 vs B0 3395; 237 km median, 73.0% country, 7.6% @25 km | `B1_cell_head/` |
| B2 | Mapillary E1/E2 baselines, budget 40, 148 eval locations × 5 starts, 3 head seeds | 2 | done 2026-12-16 | never-move 2436, look-around 2869, frontier 3153, confidence stop 3147 (25 steps), oracle E2 3669 | `H0a_headroom/` |
| — | Check: B0/B1, H0a and H5 split by seen / unseen photographer | 3 | done 2026-12-22 | no H0a or H5 conclusion changes; on OSV-5M, unseen photographers score lower at matched places (B1 −453 [−693, −182], B0 −558 [−861, −244]) and B1's CI is ±77, not ±16 | `photographer_split/` |
