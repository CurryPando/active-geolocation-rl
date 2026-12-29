# Phase 2 Review & Critique (Environments E1/E2, H0a, H2 Refit, H0b)

> This review was written by an AI model. Each point was checked against the raw data before any conclusion changed: see [the response](Phase2_critique_response.md).

*Reviewed 2026-12-17 against `PLAN.md`, `experiments/H0a_headroom/`, `experiments/H2_fusion/results_mapillary.md`, `experiments/H0b_semantic/`, `src/georl/`, `scripts/phase2/`, and the raw run artifacts in `runs/phase2/`.*

---

### Overall Assessment

The engineering quality and experimental discipline in Phase 2 are high:
- All **103 unit tests pass** (`uv run pytest -q`).
- The **Mapillary E1/E2 dataset** is cleanly constructed and leak-guarded: 296 locations across 94 countries (130 junction, 166 single-road; 92,640 cached views), all $\ge 1.0\text{ km}$ from OSV-5M train and $\ge 3.93\text{ km}$ apart from each other, with balanced 50/50 calibration/evaluation halves (both 43.9% junction, 69 countries each).
- Both **H0a** and **H0b** follow good pre-registration hygiene: kill criteria written before evaluation, tuning confined to the calibration split, cluster-bootstrap CIs over locations (avoiding within-location correlation inflation), and honest post-hoc diagnostics (the Mapillary $(\alpha, \beta)$ refit and the H0b precision oracle).

**The headline verdicts hold up under data verification:**
- **H0a (perceptual movement headroom) is real**, established cleanly by the *non-privileged* `FrontierExplorer(scan=1)` beating `LookAround(8)` by **+284 [+191, +380]** points (+251 on single-road, +326 on junction graphs) with zero truth access.
- **H2 Mapillary refit holds**: $(\alpha = 0.36, \beta = 0.90)$ is consistent across all 3 head seeds and both `look` and `walk` trajectories, keeping score-space calibration within ~100 points from $t = 1$ to $t = 24$, while surfacing the genuinely useful finding that probability calibration and threshold-stopping quality are distinct properties.
- **H0b (semantic headroom under this OCR pipeline) holds**: `G_sem(10) = +23 [+3, +51]` and `R = 6.2% [2.4, 11.0]` are genuinely recall-limited rather than artifacts of OCR precision, `eps`, or calibration tie-breaking.

However, cross-checking the claims against the raw CSVs, JSONs, and code turned up **four substantive scientific/methodological issues** and **five minor reporting/hygiene issues** that should be corrected before writing up M1 or launching Phase 3.

---

### 1. H0a's Donor Null Control (+66) Severely Underestimates Oracle Cherry-Picking Bias

`H0a_headroom/README.md`, `results.md`, `REGISTRY.md`, and `PLAN.md` all use `DonorPanoGraphEnv` (`oracle_e2_null − oracle_e1_null = +66 [+17, +119]`) to argue that only ~66 points of the oracle's gain is luck-only cherry-picking—e.g., *"Learnable gap: oracle E2 (3669) − best explorer (3153) ≈ 500 points, of which ~66 is luck by the null control."*

That interpretation does not hold up in the data. `DonorPanoGraphEnv` pairs each location with a random derangement across the entire globe (**median donor-to-truth distance: 8,585 km**; only 2 of 296 pairs share a country). Stratifying the evaluation-split null control in `runs/phase2/baselines/episodes.csv` by donor-to-truth distance exposes the problem:

| Donor-to-truth distance | Eval episodes (locs) | `look_around_null` | `oracle_e1_null − look_around_null` | `oracle_e2_null − oracle_e1_null` |
|---|---:|---:|---:|---:|
| 0 – 1,500 km | 60 (12) | 2210 | +119 | **+482** |
| 1,500 – 3,000 km | 120 (24) | 1120 | +192 | +24 |
| 3,000 – 6,000 km | 55 (11) | 311 | +35 | +37 |
| 6,000 – 25,000 km | 505 (101) | **84** | +121 | **+29** |
| **Pooled (reported)** | **740 (148)** | **442** | **+126** | **+66** |

**Why this happens:** GeoGuessr's score $S(d) = 5000 \exp(-d / 1491.7)$ is nearly flat beyond 6,000 km ($|dS/dd| < 0.06\text{ pts/km}$). For **68% of evaluation locations** (101/148), the donor sits >6,000 km away with a mean baseline score of **84 points**, where cherry-picking among 288 wrong-continent views can barely move the score (+29 pts). By contrast, on the 12 evaluation locations where the donor happens to lie within 1,500 km (mean `look_around_null = 2210`, closer to real `look_around = 2869` where $|dS/dd| \approx 2.4\text{ pts/km}$), `oracle_e2_null − oracle_e1_null` jumps to **+482 points**—*larger* than the real movement headroom of **+436 points**.

**Impact & suggested fix:**
- **H0a's verdict still stands**, because `FrontierExplorer(scan=1)` beats `LookAround(8)` by **+284 [+191, +380]** with no truth access at all.
- **Revise the null-control and "learnable gap" claims** in `H0a_headroom/README.md`, `PLAN.md`, and `REGISTRY.md`: do not subtract `+66` from `+436` or from `Oracle E2 − Frontier` (+516). If you want a valid luck-only bound for `OracleExplorer`, the null control must match the baseline score/distance regime (e.g., pair with donors within 500–1,500 km, or evaluate on real views against a shifted surrogate truth at the same initial distance).

---

### 2. Road-Aligned Heading Bias Explains Why `Frontier(scan=1)` (3153) Beats Pooling All Graph Views (3053)

`H0a_headroom/README.md` noted as an untested surprise that pooling every view in the graph (`3053`) scores 100 points *below* `FrontierExplorer(scan=1, k=39)` (`3153`), conjecturing that side views might be weaker. Checking single-view argmax scores across all 148 evaluation locations (head seed 0) grouped by camera angle relative to the road axis confirms a large structural effect:

| Camera angle relative to road | Views ($n$) | Mean single-view score |
|---|---:|---:|
| $0^\circ$ (along road) | 5,791 | **2554.2** |
| $45^\circ$ | 11,582 | 2420.2 |
| $90^\circ$ (perpendicular / roadside) | 11,582 | **2281.8** |
| $135^\circ$ | 11,582 | 2504.9 |
| $180^\circ$ (opposite along road) | 5,791 | **2638.9** |

Perpendicular roadside views ($90^\circ$, often walls, hedges, or storefronts) score **~315 points worse** than road-axis views ($0^\circ / 180^\circ$, which show road markings, poles, signage, and horizon context).

**Why this matters scientifically:**
- In `PanoGraphEnv`, `Move(nid)` automatically snaps the camera to the travel bearing ($0^\circ$). Thus `FrontierExplorer(scan=1)` observes almost exclusively high-value $0^\circ$ road-axis views, while `LookAround(8)`, `scan=8`, and `ceil_all_views` give equal log-pool weight to weaker $90^\circ$ side views.
- In **H0b**, `views(10)` (`3010`) and `views(all)` (`3036`) also pool all 8 headings per node—meaning H0b's visual baseline actually scores *below* `Frontier(scan=1)` (`3153`) despite pooling ~4× more views.
- Documenting this finding turns a "surprise" into a verified insight and prevents Phase 3 RL gains from being misattributed if an agent simply learns to avoid $90^\circ$ headings.

---

### 3. H0b Methodological Nuances: Budget Mismatch in `views(10)`, Extreme Sparsity, and Split Skew

Our independent checks **confirmed** two important robustness properties of H0b that were not explicitly tested in `results_diagnostic.md`:
1. **The precision-oracle conclusion is not an artifact of holding `eps = 0.2` fixed.** Re-running the precision oracle on `eval` at `eps = 0.05`, `0.01`, and `1e-4` (hard country filter) still yields `G_sem(10) = +24 [+3, +52]` (and `start8` gain rises only modestly from `+27` to `+33 [+4, +71]`). Recall truly is the bottleneck.
2. **Calibration tie-breaking did not distort the eval result.** In `runs/phase2/h0b/tune_calib.csv`, six settings (`tau_conf ∈ {0.3, 0.5, 0.7} × script_margin ∈ {0.0, 0.3}`) tied identically at `g_sem = 31.55`, `misleading = 0.107`, `correcting = 0.144`, and `(0.3, 0.0)` won solely by grid order. Evaluating `(0.7, 0.3)` on `eval` gives virtually the same `G_sem(10) = +23 [+3, +51]` and `R = 5.9% [2.3, 10.4]`, while slightly lowering `misleading` from `12.6%` to `10.6%`.

However, four caveats should be stated clearly in `experiments/H0b_semantic/README.md`:
- **`views(10)` is a reach-ball ceiling, not a budget-40 agent.** `README.md` justifies $d = 10$ hops as *"reachable within the 40-step budget, with turns."* While any *single* node at distance 10 is reachable in 10 moves, `h0b_study.py` pools **all** nodes with $h \le 10$ in all directions (median **21.0** nodes, mean **20.5**, max **58**) across all 8 headings = **163.7 views on average** (4× the 40-step budget). Label `views(10)` explicitly as an omniscient $d$-hop reach ceiling.
- **`G_sem(10) = +23` is driven by only 8 of 100 eval locations.** In `rows_eval.csv`, 92 of 100 locations have `G_sem(10) == 0` (6 positive, 2 negative). Just **3 locations** (`2973 CN +932`, `1823 PA +631`, `0509 LY +451`) account for **87%** of the entire gain (`2,013 / 2,316`). Conversely, `0107 RS` (Serbia) loses **−167 points** (`4229 → 4062`) from a *correct* Cyrillic script clue because Cyrillic covers 13 countries including Russia and shifts argmax away from a better nearby Balkan cell.
- **Unsupported-script and missing-geocell exposure is uneven between calib and eval.**
  - Unsupported-script countries (`GR, KH, GE, IL`) make up **11/100** eval locations (5 GR, 3 KH, 2 GE, 1 IL) vs only **2/30** in calib (1 GR, 1 IL).
  - Calibration (`n=30`) is also notably easier visually (`start8 = 3077`) than eval (`n=100`, `start8 = 2858`, −219 pts).
  - Two eval locations (`0183 AW`, `0533 PF`; 4 of 296 overall: `AW, KY, PF, PW`) have countries with **no geocells in Phase 1**, so no country-level clue can ever boost their true country.

---

### 4. Stopping-Rule Claims and H2 Mapillary Refit Details

- **Paired CIs for `ConfidenceStop` vs fixed-budget `Frontier`:** `H2_fusion/results_mapillary.md` notes that the Phase 1 confidence stop sits *"on or slightly above"* fixed budget (`3106` at 12.7 steps vs `3098` at 16 steps), and `H0a_headroom/README.md` notes that `τ = 4500` matches `frontier_s1_k39` (`3147` vs `3153`) in 25.3 vs 38.8 steps. Checking paired cluster-bootstrap CIs on the eval half:
  - `confstop_s1_t4000` (12.7 st) − `frontier_s1_k16` (16.0 st): **+7.3 [−43.2, +60.7]** (indistinguishable in score, saving 3.3 steps).
  - `confstop_s1_t4500` (25.3 st) − `frontier_s1_k24` (24.0 st): **+30.2 [−10.5, +71.0]** (CI includes 0).
  - `confstop_s1_t4500` (25.3 st) − `frontier_s1_k39` (38.8 st): **−5.1 [−26.2, +17.0]** (matches score with 13.5 fewer steps; vs `frontier_s1_k32` at 32.0 st it is **−15.2 [−42.1, +10.7]**).
  So the step-savings claim at `τ = 4500` is supported, while the score-advantage claims over matched fixed budgets are within noise.
- **No bootstrap CIs in `experiments/H2_fusion/results_mapillary.md`:** Like the original H2 table before the Phase 1 revision, `results_mapillary.md` reports only 3-seed means for NLL, signed gap, `pred/real`, and `score-ECE`.
- **Nearest-cell proxy in `fit_fusion.py`:** Defining the true cell as the nearest Phase 1 cell center has a median distance of **36.9 km** (p90 **271.2 km**, max **2,381 km**), and for **38 of 296** locations that nearest cell lies in a different country than `seed.country` (small countries, border proximity, or the 4 countries without geocells). Worth a one-line caveat in `results_mapillary.md`.

---

### 5. Minor Statistical & Reporting Hygiene Issues

1. **Median-of-medians discrepancy in `baseline_study.py` (`results.md` and `results_refit.md`):** `_per_episode()` computes the median `distance_km` across the 3 head seeds per `(loc, start)`, and `analyse()` then reports `d.km.median()` (a median of medians). Unlike means, median-of-medians does not equal the pooled median across runs:
   - `never_move`: reported **773 km** vs pooled **849 km** (+76 km difference).
   - `oracle_e1`: reported **342 km** vs pooled **324 km**.
   Compute the pooled median (or report the mean of per-seed medians) so it is unambiguous.
2. **Stale `nan (nan st)` rows in `experiments/H0a_headroom/results.md`:** Thresholds `τ = 3250, 3750, 4250` print `nan (nan st)` because `TAUS` was expanded for the `refit` run and `--analyse-only` was re-run against the older `episodes.csv`. Either filter `TAUS` to those present in the CSV or re-run those 3 thresholds for `--fusion phase1`.
3. **Malformed `H0b` row in `experiments/REGISTRY.md`:** The `Dir` column contains the verdict summary instead of `` `H0b_semantic/` ``, and the `Status` column is missing the date (`done 2026-12-17`).
4. **Minor location/country count drift in `PLAN.md`:** `PLAN.md` cites "95 countries" from v2 build (300 ok), whereas the final 296 usable locations (after dropping 3 render failures and duplicate `3576`) span **94 countries** (130 junction, 166 single-road).
5. **E1 action scope vs `PLAN.md` §6:** `PLAN.md` §6 describes E1 as `rotate, zoom` (GeoGuesser Bench's look-and-zoom ablation), whereas all Phase 2 E1 runs have `zoom = 1.0` only (no zoom crops rendered). Since StreetCLIP ignores zoom crops anyway (full-FOV gating), this is fine for H0a, but worth stating explicitly so E1 is not conflated with a full look-and-zoom environment.

---

### Forward-Looking Notes for Phase 3 (Tier-S RL: H4, H5, H7)

1. **Don't handicap Tier-S PPO with β = 0.90 saturation alone.** Because `(0.36, 0.90)` is well-calibrated for `Φ_true` and belief summaries but saturates as a stopping signal (performing worse than `(0.45, 0.75)`), the Tier-S policy observation should expose raw belief diagnostics (`n_views`, top-1/top-2 probability margin, entropy, and/or uncalibrated score spread) alongside calibrated `E[S]` so the policy can learn a stronger stopping rule than `ConfidenceStop(phase1)`.
2. **Watch for the road-heading shortcut.** Since $0^\circ / 180^\circ$ views outperform $90^\circ$ views by ~315 points, compare Tier-S PPO directly against `FrontierExplorer(scan=1)` (which already exploits road-axis headings) and log heading-relative-to-road in action diagnostics.
3. **Treat `Oracle E2` (3669) as a loose upper bound, not a clean learnable target.** Because the donor null control (+66) understates cherry-picking in the steep score regime, the truly learnable gap above `FrontierExplorer(scan=1)` (3153) is likely smaller than the ~450 points implied in `H0a_headroom/README.md`. The cleaner Phase 3 target is beating the **score-vs-steps Pareto frontier** of `Frontier(scan=1, k)` and `ConfidenceStop(phase1, τ)` with paired cluster-bootstrap CIs.
