# Plan: response to `Phase2_critique.md` (2026-12-17)

Status: **all work packages done (2026-12-17). The outcome is in `Phase2_critique_response.md`.** This file stays as the plan of record, including the rules for reading the new controls, which were fixed before they were run.

Before planning, every number in the critique that a conclusion depends on was re-checked against `runs/phase2/` (scratch scripts, seed 0 for per-view checks, eval half). Most numbers reproduce exactly. Two points need a correction to the reviewer's framing (1 and 2, below).

## Validity assessment

| # | Point | Independent check | Verdict |
|---|---|---|---|
| 1 | The donor null (+66) understates the oracle's cherry-picking | Reproduced exactly: median donor distance 8,585 km; the bands are n = 60 / 120 / 55 / 505 episodes with null gaps +482 / +24 / +37 / +29. **But** the +482 band is 12 locations, CI [+163, +848], and 4 of the 12 carry it (+821, +998, +1623, +1722). In that same band the *real* oracle gap is only +320, so "the null is larger than the real headroom" compares a band estimate with the pooled +436. The 1,500–3,000 km band (look-around null 1120, 24 locations) has a null of only +24. | **Accepted in direction, magnitude unknown.** The +66 is not a valid luck bound, because its episodes sit where the score curve is flat. The +482 is not a valid one either: it comes from a small, heavy-tailed band. The honest statement now is that luck in the real regime is **unmeasured**. The H0a verdict rests on frontier +284 [+191, +380], which needs no null. **Outcome (WP1):** a surrogate-truth null in the real regime gives luck +288 [+222, +354]; a band-donor cross-check gives +244. Luck-corrected headroom is +149 [+96, +205]. The luck-corrected oracle E2 does not beat the frontier explorer (−48 [−146, +52]). The verdict is unchanged; the "learnable gap" is withdrawn. |
| 2 | Road-axis views beat side views by ~315; this explains frontier (3153) > all-views pooled (3053) | **Depends on how the road axis is defined.** Measured from the graph edge bearing, it reproduces: along-axis 2598 vs side 2276, paired per-location **+345 [+269, +422]**. Measured from the Mapillary pano `compass_deg`, it mostly vanishes: 0° 2521, 90° 2418, 180° 2416; axis − side +33 [−64, +130]. The env snaps the camera to the *edge* bearing after a move, so the edge definition is the relevant one. | **Accepted as a finding (with the axis defined by graph edges). Not yet shown to be the cause.** Frontier also visits ~39 distinct nodes, and that confounds the comparison. Showing the heading effect *explains* the 100-point gap needs an ablation (WP2). Side note: pano `compass_deg` evidently is not the travel direction for many captures. Record this in the env docs. **Outcome (WP2): confirmed as the cause.** Per view, 3 seeds: +361 [+288, +440] (compass-relative +56 [−37, +143]). Side-facing frontier on the same nodes −224 [−364, −99]; back-facing +23 (n.s.); road-axis views pooled 3157 ≈ frontier 3153. |
| 3a | `views(10)` is a reach-ball ceiling (~164 views), not a budget-40 agent | Matches `h0b_study.py`: it pools every node within ≤ 10 hops, all 8 headings. | **Accepted.** The README wording "reachable within the 40-step budget" misleads. |
| 3b | G_sem(10) comes from 8 of 100 locations; 3 give 87% | Reproduced: 6 positive, 2 negative, 92 zero; 2973 +932, 1823 +631, 0509 +451; top-3 share 0.869; 0107 (RS) −167. | **Accepted.** The verdict stays inconclusive by the rule, but the CI describes a tail of three locations. Say so. |
| 3c | Calib/eval skew (unsupported scripts 11/100 vs 2/30; calib +219 easier); 4 countries with no geocells | No-geocell countries confirmed: AW, KY, PF, PW. Script and difficulty counts not re-checked (cheap, see WP3). | **Accepted.** Documentation only. |
| 3d | Robustness: ε sweep and tie-break alternatives give the same G_sem | Re-run (`h0b_study.py --diag-robustness`). The reviewer's precision-oracle and tied-setting numbers reproduce. **New:** the reviewer swept ε only for the precision oracle. With the *frozen* clues, a stricter ε hurts: −70 [−147, −2] at ε = 1e-4. | **Accepted, with a qualification.** Recall caps the gain; precision is harmless only because ε = 0.2 keeps wrong clues soft. |
| 4a | Confidence stop vs matched fixed budgets: score differences are within noise | **Outcome (WP4):** reproduced (+7 [−43, +61], −5 [−26, +17], −15 [−42, +11]); full τ grid now in `results.md`. The Phase 1 stop is within noise of the next fixed budget up at every τ ≥ 3500. The calibrated stop is significantly worse at several τ (8.7 steps vs k = 16: −153 [−244, −60]). | **Accepted.** Claim is now: "matches fixed-budget score with fewer steps; no score advantage" (H0a README, PLAN, `results_mapillary.md`). |
| 4b | No CIs in `results_mapillary.md` | Confirmed. **Outcome (WP4):** cluster CIs for the adopted fit and the Phase 1 values. Re-fit reproduced exactly. The adopted fit is slightly underconfident (pred − real −4 to −150; one CI excludes 0). The Phase 1 overconfidence is significant at every t (+831 [+636, +1030] at t = 24). | **Accepted.** "Within ~100 points" became "slightly underconfident, CIs mostly include 0". |
| 4c | Nearest-cell proxy for the true cell (median 36.9 km; 38/296 cross-country) | **Outcome (WP4):** reproduced (median 37.0 km, p90 271, max 2,381; 38 of 296). Re-fit without cross-country episodes: β = 0.9 unchanged; α 0.364–0.390 vs 0.352–0.366, a shift larger than the seed spread. | **Accepted.** Caveat and sensitivity table in `results_mapillary.md`; conclusions unchanged. |
| 5.1 | Median of per-seed medians | Reproduced: never-move 773 reported vs 849 pooled; oracle E1 342 vs 323. | **Accepted.** |
| 5.2 | `nan` rows for τ = 3250 / 3750 / 4250 | Confirmed: `TAUS` has them, the Phase 1 `episodes.csv` does not. | **Accepted. Re-run, don't filter.** The Pareto frontier that WP6 makes the Phase 3 target needs those points. |
| 5.3 | Malformed H0b row in `REGISTRY.md` | Confirmed (verdict text in the Dir column, no date). | **Accepted.** |
| 5.4 | 95 vs 94 countries | Confirmed: 296 locations, 94 countries, 130 with a junction. | **Accepted.** |
| 5.5 | E1 is rotate-only in practice (zoom 1) | Confirmed: only zoom-1 views are rendered and cached. | **Accepted.** |
| F1–F3 | Phase 3: raw belief diagnostics in the observation; log heading-to-road; target the Pareto frontier, not oracle E2 | — | **Accepted.** F3 should be written into the H5 kill criterion *before* Phase 3 training starts. |

**Net effect on conclusions (after WP1, WP2, WP3, WP5):**
- H0a stays **promising**. The pre-registered rule is unchanged. Its second clause (non-privileged frontier beats look-around) carries the verdict.
- The "+436 headroom, of which ~66 is luck" and "learnable gap ≈ 500 / 450" statements are **withdrawn**. Matched-regime luck is ~+250–290. Luck-corrected headroom is +149 [+96, +205]. The luck-corrected oracle is level with the frontier explorer, so there is **no demonstrated headroom above the frontier explorer** from the oracle analysis.
- The frontier explorer's advantage comes with road-axis headings. With side views on the same nodes it no longer beats look-around significantly (+60 [−56, +172]).
- H0b stays **inconclusive**, described more precisely (driven by a tail; a reach-ball ceiling).
- The H2 refit and the stopping baseline are unchanged; only their CIs and wording change.

## Work packages

Order: WP5 and WP3 are documentation and need no compute, so do them first. WP1, WP2 and the τ backfill share **one** `baseline_study.py` re-run (CPU, cached log-probs). WP4 is analysis-only. WP6 last.

### WP1: matched-regime luck control for the oracle (point 1)
Pre-register before running (in `H0a_headroom/README.md`, marked post hoc relative to the original verdict):
1. **Primary: surrogate-truth null (`SurrogateTruthPanoGraphEnv`).** Keep each location's real views and graph. Replace the truth with a point at distance *r* in a uniformly random bearing from the true start node. Draw *r* per episode from the empirical distribution of real look-around errors on the **calibration** half, so the null look-around score lands near the real 2869 (steep part of the curve). Views then carry real, location-consistent evidence that is unrelated to where the surrogate truth sits. Report the null look-around score to show the regime match.
2. **Secondary: band-matched donor null.** Pick a derangement restricted to donors 300–1,500 km away. Report how many locations have such a donor; the rest are excluded (a biased subset, so this is a cross-check only).
3. **Diagnostic:** the existing donor null, stratified by donor distance (the reviewer's table, with location-cluster CIs per band).
4. **Report:** luck-corrected headroom = (oracle E2 − E1) − (null E2 − E1), with a paired cluster CI, overall and by junction / single-road.
5. **Decision rule (fix it now):** if the matched null's CI lower bound is ≥ +200, the oracle headroom adds nothing beyond the frontier result. If the luck-corrected headroom's CI excludes 0, it is a meaningful upper bound on what a learned policy can gain over oracle E1. The formal H0a verdict is not re-graded either way.
- Code: `src/georl/envs/mapillary_env.py` (new env, plus a test that the surrogate truth sits at distance *r*), `scripts/phase2/baseline_study.py` (policies `*_snull`, `*_bnull`; new contrast rows; per-band table).
- Docs: remove "~66 is luck" in `H0a_headroom/README.md`, `PLAN.md` (Phase 2 bullet, line ~325) and `REGISTRY.md`. Replace it with the WP1 numbers.

### WP2: heading relative to the road (point 2)
1. **Diagnostic table** (new `baseline_study.py --heading-diag`, or a small script under `scripts/phase2/`): single-view argmax score by heading relative to the **graph edge bearing** (folded to 0 / 45 / 90 / 135 / 180), 3 head seeds, location-cluster CIs. Also give the same table relative to pano `compass_deg`, with one line on why it differs.
2. **Ablations, in the same baseline re-run:**
   - `ceil_axis_views`: pool only the road-axis views (0° and 180° to the edge) of every node.
   - `ceil_side_views`: pool only the 90° views of every node.
   - `frontier_s1_side_k39`: the frontier explorer, but after each move the camera faces +90° from travel (same nodes, side views).
3. **Reading the result:** if `ceil_axis_views` ≥ frontier and `frontier_s1_side` ≈ or < `ceil_all_views`, the heading explanation holds; rewrite the "surprise" bullet as a finding. If `frontier_s1_side` still clearly beats look-around and pooled-all, node diversity matters more than heading; say that instead.
4. Note in `H0b_semantic/README.md` that `views(d)` pools side views equally, which partly explains why views(10) = 3010 < frontier 3153.

### WP3: H0b reporting (point 3)
Docs, plus one script flag. No new OCR.
- `H0b_semantic/README.md`: rename `views(d)` to "reach-ball ceiling (all headings of every node ≤ d hops; mean ~164 views at d = 10)" and drop "within the 40-step budget".
- Add `h0b_study.py --diag-robustness` to write to `results_diagnostic.md`:
  - a per-location concentration table (non-zero count, top-k share, the largest negative case with an explanation of the Cyrillic / Serbia mechanism);
  - the ε sweep (0.2, 0.05, 0.01, 1e-4) under the precision oracle;
  - the tied-setting alternative (0.7, 0.3) on eval;
  - calib vs eval composition: unsupported-script count, start8 difficulty, no-geocell countries.
- **Recommended addition (small): budget-matched G_sem.** Clues gathered along the actual `frontier_s1_k39` trajectories, added to that agent's own belief. This answers the M1 question directly ("does A2 help the best non-privileged agent?") instead of a reach-ball ceiling. It needs the frontier runs to log visited node ids, which the WP1/WP2 re-run can do. OCR for all nodes of the 100 eval locations is already cached. Report it as exploratory, not as the verdict.
- Verdict text: still inconclusive by the rule. Add: "three locations give 87% of the gain; at this sample size the CI describes those three."

### WP4: stopping claims and H2 refit CIs (point 4)
- `baseline_study.py analyse`: add paired contrasts `confstop_s1_t4000 − frontier_s1_k16`, `t4500 − k24`, `t4500 − k32` and `t4500 − k39`. Reword the README, `results_mapillary.md` and PLAN: "matches score with 3–13 fewer steps; no measurable score advantage over a matched fixed budget."
- `fit_fusion.py`: location-cluster bootstrap CIs (pooled over seeds, as in Phase 1) for NLL, signed gap, pred − real and score-ECE at each reported t.
- `fit_fusion.py`: one-line caveat on the nearest-cell proxy, plus a sensitivity row that refits α/β excluding the 38 locations whose nearest cell is in another country. If (α, β) moves by more than the seed spread, say so.

### WP5: hygiene (point 5)
- `baseline_study.py`: report the pooled median over all (seed, loc, start) runs, and say so in the header line. Regenerate `results.md` and `results_refit.md` with `--analyse-only`.
- Re-run `--fusion phase1` for τ ∈ {3250, 3750, 4250} (in the WP1/WP2 re-run). Make `analyse()` skip τ values absent from the CSV, so stale `nan` rows cannot recur.
- `REGISTRY.md`: fix the H0b row (Status `done 2026-12-17`, Dir `H0b_semantic/`) and update the H0a row after WP1.
- `PLAN.md`: "296 usable locations in 94 countries (130 with a junction)" after the v2 / duplicate-drop bullets.
- `PLAN.md` §6 and `H0a_headroom/README.md` Setup: "E1 as run in Phase 2 is rotate-only (zoom 1); zoom crops are not rendered because A ignores them (full-FOV gating). This is narrower than GeoGuesser Bench's look-and-zoom."

### WP6: Phase 3 design (forward notes)
Write these into `PLAN.md` Phase 3 **before** any PPO run:
- **Observation:** calibrated E[S] (α 0.36, β 0.90) plus raw diagnostics (views seen, top-1 / top-2 margin, entropy, the Phase 1-parameter E[S]). Φ_true stays on the calibrated belief.
- **Diagnostics:** log heading relative to the edge bearing for every view the policy takes. Compare against `frontier_s1` and the WP2 ablations.
- **H5 kill criterion:** the policy must beat the score-vs-steps Pareto frontier of `Frontier(scan 1, k)` ∪ `ConfidenceStop(phase1, τ)` (full τ grid after WP5) at matched mean steps, with a paired cluster-bootstrap CI over locations. Oracle E2 is reported only as a loose ceiling. The WP1 luck-corrected number replaces "learnable gap ≈ 450".

## Deliverables checklist
- [x] WP5: pooled median, τ guard, regenerated `results.md` / `results_refit.md` (scores unchanged), REGISTRY H0b row, PLAN 94 countries and E1 rotate-only, H0a README E1 scope
- [x] WP3: `--diag-robustness` → `H0b_semantic/results_robustness.md`; H0b README and PLAN updated
- [x] WP5 τ ∈ {3250, 3750, 4250} backfill
- [x] WP1: `SurrogateTruthPanoGraphEnv`, `BandDonorPanoGraphEnv` (+ tests); null section, luck-corrected rows and donor-distance table in `results.md`; H0a README, PLAN, REGISTRY
- [x] WP2: `road_angle_deg`, `arrive_offset_deg` ablation env (+ tests), axis / side ceilings, `heading_diag.py` → `results_heading.md`; H0a and H0b READMEs, PLAN
- [x] Baseline re-run of the new policies (`--policies … --merge`, phase1 fusion); `frontier_s1_k39` and ceilings reproduced exactly; `frontier_s1_k39` view sequences logged
- [x] WP3 budget-matched G_sem → `H0b_semantic/results_budget_matched.md`
- [x] WP4: matched-budget stopping section in `baseline_study.py` (both result files); `fit_fusion.py` CIs, proxy caveat and same-country re-fit; hand-written summary in `results_mapillary.md` now kept across re-runs (marker); H0a README, PLAN
- [x] `Phase2_critique_response.md`
- [x] WP6 written into PLAN (Phase 3 block and H5 row)
