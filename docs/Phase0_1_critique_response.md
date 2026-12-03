# Response to `Phase0_1_critique.md` (2026-12-03)

Each point was checked against the raw data before any conclusion changed. Diagnostics: `scripts/phase1/diag_critique.py` (seed 0). H2 was re-run with the fixes (`scripts/phase1/eval_fusion.py`).

| # | Point | Checked | Verdict | What changed |
|---|---|---|---|---|
| 1 | H1's "geographic shift" diagnosis is incomplete | D loses in distribution in H2 (−347 to −404 at t=8, CIs < 0). Confidence vs local cell density: val 52% dense / 9% sparse; test 18% / 41%. Country mix confirmed (US 24.9% vs 11.4%). | **Accepted, with one correction.** The density-*pull* mechanism is only partly supported: D's pick is denser in just 56.7% of disagreements, it moves a median of 107 km, and D loses most in *sparse* regions (−56 vs −11 dense). The clearer driver is distance-space miscalibration: the belief predicts +166 for D's pick, and D actually gets −109. | `H1_decoder/README.md` diagnosis rewritten; PLAN.md Phase 1 bullet. Verdict stays **dead**. |
| 2 | H2 episodes are a hard, skewed geographic slice | Anchor countries confirmed (RU/KZ/CN; cross-sequence includes GL/NE/BS); t=1 argmax score 2795 / 2412 vs 3596 for the full test set. | **Accepted.** | Selection-bias table in `H2_fusion/README.md` and `results.md`; H0a signal downgraded to "weak evidence, not a headroom estimate". |
| 3 | Calibration/evaluation leak in cross-sequence | 672 shared images confirmed (0 for same-sequence). | **Accepted, fixed.** | Split by spatial component (0.1° grid links), asserted leak-free, used as bootstrap clusters (`multiview.spatial_components`, with a test). Results re-run. |
| 4 | Unsigned ECE hides underconfidence | Confirmed: near-averaging drifts underconfident (best −0.078 → −0.094, average −0.061 → −0.104); product goes +0.45 overconfident. | **Accepted.** | Signed-gap column and plot panel. |
| 5 | No CIs in H2; misleading score panel; stale B0 note | All confirmed. | **Accepted.** | Per-seed cluster-bootstrap CIs (ΔECE, ΔNLL, decoder gap, argmax gain); dashed argmax line on the score panel; B0 README CI note updated. |
| — | Which `Φ_true` form for H4 | — | **Accepted.** | PLAN.md §2: piecewise-constant argmax form vs smooth expected form; ablate both in H4. |

## What changed in the conclusions after the re-run

- **The H2 verdict narrowed.** With the leak-free split and CIs, the NLL-fit near-averaging rule (β = 0.95) is only a borderline pass: seed-mean ΔECE is +0.021, but seeds 0 and 2 are at +0.033 and +0.031. **β = 0.75 passes on every seed** (ΔECE ≤ 0, CI upper ≤ +0.003) but is underconfident at t = 1. No α/t^β rule fit by NLL is calibrated at both ends. Phase 2 default changed from β ≈ 0.9 to **β ≈ 0.75**.
- **The argmax gain from 8 nearby views shrank** from +359 to +214–283 (same-sequence, CIs ≈ [+126, +393]).
- **The product-rule collapse and H1's death are unchanged** and better supported.
