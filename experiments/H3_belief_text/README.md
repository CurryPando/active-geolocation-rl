# H3: a VLM uses the belief summary

- **Status:** done 2026-12-26
- **Verdict:** **promising (narrow)**: the VLM reads the belief (+572 [+492, +652] over the photo alone), but is no better than committing to it (+35 [−23, +94] over the no-VLM decoder). Same outcome for the 9B.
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

## Changes after the first dev run (2026-12-24, before the full run)
The first dev run (40 validation locations, both models) worked, with one problem. Qwen3.5-4B answered `"Unknown", 0, 0` on 5 of 40 `image` prompts and on no `belief` prompt. Scored as real guesses, those answers put `belief − image` at +1241; scored as abstentions, +866.
- **Scoring:** an answer of 0, 0 now counts as an abstention, so it scores the decoder's guess (raw score 0). This is PLAN.md's forced-commit rule.
- **Prompts, every arm of H3 and H6:** the last line now says that "Unknown" and 0, 0 are not allowed.
- The rule and its contrasts are unchanged. The dev run is repeated with the new wording.

**Second dev run (2026-12-25).** No answer was "Unknown" or 0, 0 from either model, so the prompts are kept as they are. One of the two 4B workers died while loading, so the 4B answered only 296 of 592 prompts and has no dev scores; the 9B answered all of them. The cause was a race: both workers set up the same signature-check cache (sigstore, used by `kernels`) at once, and one failed with `FileExistsError`. The runner now loads the copies one after the other and restarts a dead worker. Batching does not change the answers: all 13 prompts that could be compared gave the same final answer at batch size 1.

## Limits known in advance
- Views are 384 px, so most sign text is unreadable. That handicaps the VLM. H0b found text near only 16% of starts, so the effect should be modest, but this probe does not test sign reading.
- One prompt wording per arm.
- **Rule 2 is slightly demanding.** Line 1 of the text is the best cell of the most probable *country*, not the argmax cell. Copying it exactly would score about 90 points below the decoder (about 2,390 against 2,480, computed without any VLM).

## Results
`results.md`, written by `scripts/phase3b/analyse.py`. All 25,854 prompts were answered by the 4B, and all 8,656 of block 0 by the 9B, in fp16. Points, 95% CI:

| Contrast | Rule | 4B (1,821 episodes) | 9B (607 episodes) |
|---|---|---|---|
| belief − image | 1 | +572 [+492, +652] | +659 [+532, +789] |
| belief − swap | 1 | +1215 [+1128, +1301] | +1439 [+1306, +1569] |
| belief − decoder | 2 | +35 [−23, +94] | −17 [−98, +59] |

Part 1 passes and part 2 fails, so by the rule fixed beforehand M2 keeps `commit(D)` as the default.

## Notes
- **The photo adds a little, not enough.** `belief − text` is +140 [+94, +186], so the model does use the image. It also beats copying line 1 of the text by +127 [+80, +174] (chosen after seeing the results; `../H6_hypotheses/posthoc.md`). But line 1 sits 92 points below the decoder, so the net gain over the decoder is about zero.
- **It trusts the text even when the text is wrong.** With another location's belief, 40% of the 4B's guesses (49% of the 9B's) land within 750 km of that belief's first point, and the score drops well below the photo alone (1302 against 1945). In M2 a wrong belief will mislead the VLM.
- **On its own the VLM is the weaker geolocator:** `image − decoder` is −537 [−639, −432]. Bigger was not better: the 9B is no stronger on any arm. The two models were not compared on the same episodes, so this is only an impression.
- **What this does not show:** one prompt wording, frozen models, 384 px views. A trained VLM could still learn to add to the belief.
