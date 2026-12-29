> This review was written by an AI model. Each point was checked against the raw data before any conclusion changed: see [the response](Phase0_1_critique_response.md).

### Overall Assessment

The engineering and experimental discipline are solid, and **all three headline verdicts follow from the data**:
- **B1 > B0**: The geocell head beats 1-NN retrieval by ~210 GeoGuessr points (3606 vs 3395 on the same 20k queries; 237 vs 280 km median; 73.0% vs 69.1% country), while retrieval still dominates at ≤25 km (19.7% vs 7.6%).
- **H1 is dead**: Expected-score decoding loses to argmax by −39 pts overall (−59 pts on multimodal beliefs) across all 3 seeds with tight cluster-bootstrap CIs.
- **H2 is promising**: The product rule collapses as predicted (NLL 4.91 → 15.78, ECE 0.076 → 0.470), while near-averaging log-pooling (`β ≈ 0.90–0.95`) stays calibrated and still gains +359 argmax points over 8 views.

However, cross-checking the conclusions against the raw data and code turned up **five substantive issues/gaps** worth updating in the writeups (and one important implication for Phase 2–3).

---

### 1. H1's Diagnosis ("Geographic Shift") Is Incomplete — Two Deeper Root Causes Were Missed

Both `PLAN.md` and `H1_decoder/README.md` conclude that expected-score decoding loses because of *"belief miscalibration under geographic shift, not the decoder."* The data contradicts that as the sole cause:

- **Expected-score D still loses badly *in-distribution* (no shift).** In `H2_fusion/results.md`, `α` is fit directly on the in-distribution test calibration half and achieves low ECE (`0.06–0.09`), yet expected-score D **still loses to argmax by 324–379 points** at `t=1` and **325–374 points** at `t=8` (`best`: 2351 vs 2675 and 2660 vs 3034 on `same_sequence`; 1846 vs 2225 and 2280 vs 2605 on `cross_sequence`). Even on train-side `val` (zero shift), the gain is only +3 pts (4429 vs 4426).
- **Why `val` vs `test` confidence flips (`0.23` on val vs `0.42` on test at `w = 1.75`).** The H1 diagnosis table shows the model is *almost twice as confident* on the harder test set (`0.42`) as on the easier val set (`0.23`) at the same temperature `w = 1.75` — I verified this on the full 50k val split (`0.2289` vs `0.4169` on test). The mechanism is the interaction between **75 km haversine label smoothing** (`smoothed_targets`) and **train-vs-test country/density shift**:
  - Train/val is **25.1% US** plus dense Europe/Japan (`DE 5.6%, FR 5.1%, JP 4.2%`), where many cells sit within 75 km of each other, so label smoothing caps target top-1 probability and `fit_log_scale` learns `w = 1.75` to sharpen logits.
  - OSV-5M test is much more area-balanced (**US drops to 11.4%**; `RU 7.1%, AU 5.3%, BR 5.0%, CA 4.6%, IN 3.1%, MX 2.3%, CN 2.1%`), where cells are far apart (>75 km), so raw logits are already sharper and `w = 1.75` oversharpens them.
- **Why expected-score D fails structurally on these cells:** Because geocells (`build_geocells`) are equal-count (100–600 train images) rather than equal-area, dense regions (US/Europe) pack hundreds of cells within GeoGuessr's 1,492 km score decay radius. Any NLL-calibrated distribution with diffuse tails puts heavy aggregate score mass on dense cell clusters, pulling `argmax_x E[S(x, g)]` away from the true mode.

**Suggested change:** Update `H1_decoder/README.md` and `PLAN.md` to reflect that the failure persists even under in-distribution calibration (H2) due to equal-count cell density + diffuse NLL tails + train/test prior shift, not just geographic shift.

---

### 2. H2's Episode Subsets Are Heavily Skewed in Geography and Difficulty

`H2_fusion/README.md` doesn't mention that H2's `t=1` single-view baseline is dramatically harder than the full OSV-5M test set:

| Split | `t=1` Argmax Score | `t=1` Cell Top-1 | Single-view `α` | Top countries |
|---|---:|---:|---:|---|
| Full OSV-5M test (`n=210k`) | 3596 | 29.8% | ~1.1–1.2* | US 11.4%, RU 7.1%, AU 5.3%, BR 5.0%, CA 4.6% |
| H2 `same_sequence` (`n=1,304`) | **2675** (−921) | **18.4%** | **0.601** | RU 11.0%, KZ 5.5%, CN 5.1%, BR 4.6%, CA 4.1%, US 3.6% |
| H2 `cross_sequence` (`n=530`) | **2225** (−1371) | **14.9%** | **0.467** | RU 10.6%, CN 9.8%, BR 7.4%, AR 7.0%, **GL 6.8%, NE 5.1%, BS 4.7%** |

Requiring ≥8 test images within 2 km (`build_episodes`) selects unusual dense test clusters (e.g., Greenland, Niger, Bahamas, Kazakhstan, China, Russia) where the cell head is much weaker.

**Suggested change:** Document this selection bias in `H2_fusion/README.md`, and caveat the *"early, favourable signal for H0a"* (+359 pts, 2675 → 3034): it comes from an unusually hard geographic slice and random views within 2 km rather than an agent navigating.

---

### 3. Calibration/Evaluation Split Leakage in H2 `cross_sequence`

In `eval_fusion.py`, the 50/50 calibration/evaluation split hashes only `anchor_seq`:
- For `same_sequence`, this gives **0 shared images** between calibration and evaluation halves (clean).
- For `cross_sequence`, episodes draw views from *other* sequences within 2 km, so splitting by `anchor_seq` leaves **672 shared image indices** appearing in both the calibration (`n=257`) and evaluation (`n=273`) halves (and nearby anchors from the same 2 km cluster landing on both sides).

Since only 1–2 scalars (`α, β`) are fit, this probably doesn't change the qualitative conclusion (`β ≈ 0.90`), but it's a real split leak and should be noted in `H2_fusion/README.md` (or fixed with a spatial-cluster split if re-run).

---

### 4. Unsigned ECE Hides That `best` and `average` Drift *Underconfident*, Not Overconfident

From `H2_fusion/results.md` alone, it's easy to assume `average` (`β=1.0`, ECE `0.061 → 0.103`, ❌) and `best` (`β=0.95`, ECE `0.071 → 0.094`, ✅) are drifting toward overconfidence like `product`. Checking signed `mean_conf − mean_acc` on `same_sequence` (seed 0) shows the opposite:
- `product` (`β=0`): `-0.062 → +0.469` (severe **overconfidence**)
- `best` (`β=0.95`): `-0.058 → -0.081` (mildly **increasing underconfidence**)
- `average` (`β=1.0`): `-0.040 → -0.092` (**increasing underconfidence**, which is why it fails `ECE(8) ≤ ECE(1) + 0.03`)
- `sublinear 0.75`: `-0.121 → -0.038` (starts underconfident at `t=1`, actually reaches the lowest ECE at `t=8`: `0.064` vs `0.094`)

Why? Averaging keeps confidence roughly flat while top-1 accuracy rises (`18.4% → 22.0%`), widening the underconfidence gap. Adding the sign of miscalibration (or mean confidence vs accuracy) makes the H2 story much sharper and explains *why* `average` fails.

---

### 5. Missing Uncertainty / Minor Hygiene Items

- **No bootstrap CIs in H2:** `experiments/README.md` requires bootstrap CIs. B1 and H1 have them, but `H2_fusion/results.md` reports only 3-seed means. Note that on `same_sequence`, `best`'s `ΔECE` across seeds is `[+0.0242, +0.0159, +0.0284]` — seed 2 is very close to the `0.03` threshold, so CIs on `ΔECE` and on the `+359` argmax gain would be valuable (especially with `n=625` / `n=273`).
- **Misleading 3rd panel in `calibration_vs_views.png`:** The right-hand column plots `mean score (expected-score D)`, where the collapsing `product` rule sits on top. Adding a dashed line for `argmax` (which is above every curve on that plot) would prevent readers from misinterpreting `product` as the best scorer.
- **Stale note in `B0_knn_streetclip/README.md`:** Still says *"There are no CIs yet... Rerun with `georl.eval.bootstrap_ci` once the embeddings are local"*, even though `eval_static.py` already recomputed B0 with cluster-bootstrap CIs (`3395 [3367, 3423]`) in `B1_cell_head/results.md`.

---

### Forward-Looking Note for Phase 2–3

In `PLAN.md` §2, reward shaping is defined as `Φ_true(P_t) = E_{g~P_t}[S(g, g*)]` or `S(decode_D(P_t), g*)`. Now that **H1 is dead** (committing with `argmax`) and **H2 shows `β ≈ 0.9` with diffuse tails**, note the tradeoff when you reach Phase 3 (H4):
- `S(argmax(P_t), g*)` is invariant to `(α, β)` and matches your actual commit decoder, but is **piecewise-constant** (zero shaping reward until the top-1 cell flips).
- `E_{g~P_t}[S(g, g*)]` is smooth, but **depends strongly on `(α, β)`** and inherits the same diffuse-tail / cell-density bias that hurt `expected_score_decode`.

Worth deciding (or ablating) which form of `Φ_true` you want before running H4.