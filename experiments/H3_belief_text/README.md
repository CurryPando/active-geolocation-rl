# H3: a VLM uses the belief summary

- **Status:** code ready, waiting for the Kaggle runs
- **Verdict:** —
- **Milestone:** M1 (probe)
- **Compute:** Kaggle, 2× T4 (shared run with H6)

## Hypothesis
A frozen VLM *uses* the belief summary: with it, its guess from one street-level view is better than without it.

## Rule (fixed 2026-12-23, before any VLM output was seen)
All contrasts are paired by episode, averaged over 3 cell-head seeds, with a cluster bootstrap over locations. The primary model is Qwen3.5-4B.

1. **Uses it:** `belief − image` and `belief − swap` both have a 95% CI lower bound above 0.
2. **Adds to it:** `belief − decoder` has a CI lower bound above 0. The decoder is the argmax cell of the same belief, with no VLM.

| Outcome | Verdict | Consequence |
|---|---|---|
| 1 and 2 | promising | The belief text is the M2 interface |
| 1 only | promising (narrow) | The VLM reads the belief but is no better than committing to it. M2 keeps `commit(D)` as the default |
| not 1 | dead | Change the interface (structured tokens, candidate list), as in PLAN.md §3 |

Test 2 is an addition to PLAN.md. A VLM that only copies line 1 of the text would pass the original criterion.

## Arms

| Arm | Image | Belief text |
|---|---|---|
| `image` | yes | none |
| `belief` | yes | this view's belief |
| `swap` | yes | another location's belief, same wording (the control suggested in `docs/Literature_update_2026-12-22.md` §4) |
| `text` | no | this view's belief |

- `belief − text` shows whether the photo adds anything once the belief is given (secondary).
- **Following the swap:** the share of `swap` guesses within 750 km of the swapped belief's first point (secondary). High means the model copies the text whatever the photo shows.

## Setup
- **Locations:** `eval` and `test` (607). Both were used by earlier studies, but no VLM, prompt or threshold here was chosen on them. Prompts may only be changed using the `dev` block (the 40 `val` locations), and are frozen once the full run starts.
- **Episodes:** the baseline study's starts 0, 1 and 2, first view only (E0). Each start is one block, run in order. If time runs out, only episodes with every arm finished count.
- **Belief:** Mapillary-calibrated (α 0.36, β 0.90), top 5 countries, each with its probability and best cell.
- **Swap donor:** drawn at random from locations whose first point is at least 2,500 km from this belief's first point. It never uses the truth.
- **Seeds:** decoding is greedy, so the 3 seeds are the 3 cell heads behind the belief text.
- **Forced commit:** an answer that cannot be parsed scores the decoder's guess. Raw scores (0 instead) are reported beside it.
- **Second model:** Qwen3.5-9B on block 0, secondary.

## Limits known in advance
- Views are 384 px, so most sign text is unreadable. That handicaps the VLM. H0b found text near only 16% of starts, so the effect should be modest, but this probe does not test sign reading.
- One prompt wording per arm.
- **Rule 2 is slightly demanding.** Line 1 of the text is the best cell of the most probable *country*, not the argmax cell. Copying it exactly would score about 90 points below the decoder (about 2,390 against 2,480, computed without any VLM).

## Results
`results.md`, written by `scripts/phase3b/analyse.py`.
