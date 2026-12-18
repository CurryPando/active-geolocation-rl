# Response to `Phase2_critique.md` (2026-12-17)

Every point was checked against the raw data before any conclusion changed. The plan, including the rules for reading the new controls (fixed before they were run), is in `Phase2_critique_response_plan.md`.

New and changed tools:
- `baseline_study.py`: new nulls, heading ablations, matched-budget stopping contrasts, and `--policies … --merge` for partial re-runs. The re-run of `frontier_s1_k39` and every earlier ceiling reproduced exactly.
- `heading_diag.py`: new per-view heading diagnostic.
- `fit_fusion.py`: CIs and a nearest-cell sensitivity check. It reproduced the earlier fits exactly.
- `h0b_study.py`: `--diag-robustness` and `--budget-matched`.
- `georl.envs.mapillary_env`: `SurrogateTruthPanoGraphEnv`, `BandDonorPanoGraphEnv`, `road_angle_deg`, `arrive_offset_deg`, with tests.

The pre-review CSVs are kept as `runs/phase2/baselines/*_pre_review.csv` and `runs/phase2/fusion_fit_pre_review.json`.

| # | Point | Checked | Verdict | What changed |
|---|---|---|---|---|
| 1 | The donor null (+66) understates the oracle's luck | Donor distances reproduced: median 8,585 km. The reviewer's +482 band is only 12 locations (CI [+169, +852]), and its real oracle gap is +320, not +436. New nulls in a steeper regime: a surrogate truth at a real look-around distance gives luck **+288 [+222, +354]**; band donors (300–1,500 km, another country; 128 locations) give +244 [+172, +327]. | **Accepted.** The reviewer's direction was right. Their +482 magnitude was not reliable; the matched nulls put luck at ~+250–290. | Luck-corrected movement headroom is **+149 [+96, +205]**. With luck removed, oracle E2 does **not** beat the frontier explorer (−48 [−146, +52]). "~66 is luck" and the "learnable gap ≈ 450–500" are withdrawn (H0a README, `results.md`, PLAN, REGISTRY). The verdict is unchanged. |
| 2 | Road-axis views beat side views; this is why the frontier explorer beats pooling every view | It holds only with the road axis taken from the **graph edge bearings**: +361 [+288, +440] per view, 3 seeds. Relative to the pano's capture compass it is +56 [−37, +143]. Ablation on the same nodes and step cost: facing the roadside after each move costs −224 [−364, −99]; facing back along the road +23 (n.s.). Road-axis views pooled score 3157, the same as the frontier explorer (3153). | **Accepted, and shown to be the cause.** The road axis must come from the graph, not the compass. | `results_heading.md` and a heading section in `results.md`. The frontier explorer's gain over look-around depends on these headings: facing the roadside, it gains only +60 [−56, +172]. Phase 3 logs heading-to-road. |
| 3a | `views(10)` is a reach-ball ceiling, not a budget-40 agent | Mean 163.7 views (median 21 nodes) at d = 10. | **Accepted.** | Relabelled in the H0b README and PLAN (as a clarification; the pre-registered criterion is unchanged). **Budget-matched** (new): along the frontier explorer's own trajectories, text in the views it took adds +19 [+2, +47]; the whole pano at every visited node adds +44 [+11, +89]. |
| 3b | G_sem comes from a few locations | 8 of 100 locations are non-zero; 3 give 87%. Serbia loses −167 from a correct Cyrillic clue. | **Accepted.** | Concentration table in `results_robustness.md`; verdict text. |
| 3c | Calib/eval skew; countries without geocells | Unsupported scripts: 2 of 30 in calibration vs 11 of 100 in eval. Calibration is easier (start8 3077 vs 2858). AW and PF in eval have no geocell (AW, KY, PF and PW overall). | **Accepted.** | `results_robustness.md` §4; H0b README. |
| 3d | Robustness to ε and to how the calibration tie was broken | The reviewer's numbers reproduce. **New:** with the frozen clues, a stricter ε *hurts* (−70 [−147, −2] at 1e-4), while the precision oracle stays at +24 at every ε. | **Accepted, qualified.** Recall caps the gain. Precision is harmless only because ε = 0.2 keeps wrong clues soft. | `results_robustness.md` §2–3; H0b README and PLAN. |
| 4a | The confidence stop has no score advantage over matched fixed budgets | Reproduced (+7 [−43, +61], −5 [−26, +17], −15 [−42, +11]) and extended to the full τ grid. The calibrated stop is significantly *worse* at several τ (−153 [−244, −60]). | **Accepted.** | Matched-budget section in `results.md` / `results_refit.md`. Claim is now "same score, fewer steps". |
| 4b | No CIs in `results_mapillary.md` | Added. The adopted fit is slightly underconfident: pred − real −4 to −150, with one CI excluding 0. The Phase 1 values over-predict by +831 [+636, +1030] at t = 24. | **Accepted.** | "Within ~100 points" became "slightly underconfident, CIs mostly include 0". |
| 4c | The true cell is a nearest-cell proxy | Reproduced (median 37.0 km; 38 of 296 locations in another country). Re-fit without those episodes: β = 0.9; α 0.364–0.390 vs 0.352–0.366, a shift larger than the seed spread. | **Accepted.** | Caveat and sensitivity table; conclusions unchanged. |
| 5.1 | Median of per-seed medians | Reproduced (773 vs 849 km). | **Accepted.** | Pooled median; scores unchanged. |
| 5.2 | Stale `nan` rows | Confirmed. | **Accepted.** | τ ∈ {3250, 3750, 4250} run; `analyse()` now skips τ values the CSV lacks. |
| 5.3–5.5 | REGISTRY row; 94 countries; E1 is rotate-only | All confirmed. | **Accepted.** | REGISTRY, PLAN §6 and Phase 2, H0a README. |
| F1–F3 | Phase 3: richer observation; heading shortcut; Pareto target | — | **Accepted.** | Written into PLAN Phase 3 and the H5 row before any PPO run (below). |

## What changed in the conclusions

- **H0a stays promising, but only on the frontier explorer.** A non-privileged explorer beats look-around by +284 [+191, +380], and that clause carries the pre-registered verdict.
- **The oracle headroom is mostly luck.** About +250–290 of it is luck in the real regime. What remains (+149 [+96, +205]) shows that moving carries information. But once luck is removed, the greedy oracle does no better than the frontier explorer. **There is no demonstrated headroom above the frontier explorer.** Oracle E2 (3669) is a loose ceiling, not a target.
- **Heading is a big part of why moving helps.** The frontier explorer works largely because its camera looks along the road at each new node. On the same nodes with roadside views, its gain over look-around is not significant.
- **H0b stays inconclusive, and small in practice.** The budget-matched gain (+19 [+2, +47]) agrees with the reach-ball G_sem. It comes from a handful of text-rich locations and is capped by recall. A2 stays optional.
- **The H2 refit and the stopping baseline are unchanged.** Calibration and stopping value remain different properties. The Phase 1-parameter stop saves steps at equal score and is the H5 baseline.

## Consequences for Phase 3 (now in PLAN)

- **H5's test is concrete.** The policy is compared, with a paired cluster-bootstrap CI, against the best point of {frontier explorer at k ∈ {8, 16, 24, 32, 39}} ∪ {Phase 1-parameter confidence stop over the full τ grid} that uses no more mean steps. A win on steps alone is reported separately. Oracle E2 is never the gap to close.
- **Expect a small or negative score result.** Paired CIs at matched budgets are ±40–60 points wide. A win on steps at equal score is the more plausible positive outcome.
- **Observation:** the calibrated E[S] plus raw belief diagnostics (views, top-1, margin, entropy, and the Phase 1-parameter E[S]).
- **Diagnostics:** the share of road-axis and roadside views per policy, against `frontier_s1`, the side-facing ablation and the road-axis ceiling.
