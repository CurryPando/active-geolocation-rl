# H6: competing hypotheses improve recovery

- **Status:** done 2026-12-26
- **Verdict:** **inconclusive: it trades one error for another.** Recovery on deceptive starts +4.6 pp [+2.2, +7.0], but right starts lose 198 points [−263, −138] (−7.4 pp). No prompt reaches the no-VLM decoder.
- **Milestone:** M1 (probe)
- **Compute:** Kaggle, 2× T4 (shared run with H3)

## Hypothesis
Conditioning on competing hypotheses improves **recovery**: the initial top guess is wrong, the final answer is right.

## Rule (fixed 2026-12-23, before any VLM output was seen)
- **Wrong / right:** more than / at most 750 km from the truth (PLAN.md §7's country-scale threshold).
- **Deceptive start:** the first view's top country has probability ≥ 0.33 and its best point is wrong. 0.33 is the median top-country probability on the calibration half.
- **Primary test:** recovery rate on deceptive starts, `hyp − list`, primary model Qwen3.5-4B. Paired, all 3 cell-head seeds pooled, cluster bootstrap over locations.
- **Harm check:** score on confident-*right* starts, `hyp − list`.

| Outcome | Verdict |
|---|---|
| Recovery CI lower bound > 0, and the harm CI is not entirely below 0 | promising: train it in M2 |
| Recovery CI lower bound > 0, but the harm CI is entirely below 0 | inconclusive: it trades one error for another |
| Otherwise | dead as a prompt: analysis only |

## Arms
Every arm sees the same four views from the start node (the first view, then +90°, +180° and +270°). The belief text comes from the first view only. The other three views are the new evidence that makes recovery possible.

| Arm | Belief text | Instruction |
|---|---|---|
| `top1` | first guess only | reason step by step |
| `list` | top 5 with probabilities | reason step by step (**control**: same information and same token limit) |
| `hyp` | top 5 with probabilities | evidence for and against each hypothesis, then choose |

- `list − top1` shows what the list alone does (secondary).
- **No-VLM reference:** the argmax decoder on the belief fused over the same four views. A recovery gain that does not reach it is of little practical use.

## Setup
- **Locations, starts, blocks, seeds and second model:** as in `../H3_belief_text/`.
- **Confident-right starts:** same threshold, first point right. Sampled at random to match the number of deceptive starts per block and head seed.
- **Forced commit:** an answer that cannot be parsed, or is 0, 0 (see the dev-run changes in `../H3_belief_text/`), counts as the initial first guess, so it is never a recovery.

## Limits known in advance
- The deceptive starts are chosen using the truth, so scores on them are low by construction. Only contrasts between arms mean anything.
- On calibration data the truth is within 750 km of one of the 5 listed points in about 54% of wrong starts. That roughly caps what choosing from the list can recover.

## Results
`results.md`, written by `scripts/phase3b/analyse.py`. `hyp − list`, 95% CI:

| | 4B (primary, 1,274 + 1,274 cases) | 9B (431 + 431 cases) |
|---|---|---|
| Recovery on deceptive starts | +4.6 pp [+2.2, +7.0] | +3.0 pp [−0.7, +7.0] |
| Score on confident-right starts | −198 [−263, −138] | −181 [−308, −69] |
| By the rule | inconclusive | dead as a prompt |

Share right at the end (4B):

| | Deceptive | Confident-right |
|---|---|---|
| `top1` | 12.7% | 88.7% |
| `list` | 16.9% | 95.4% |
| `hyp` | 21.5% | 88.0% |
| 4-view decoder, no VLM | **31.1%** | 93.1% |

## Notes
Items marked † were chosen after seeing the results (`posthoc.md`, written by `scripts/phase3b/posthoc.py`). They explain the verdict and do not change it.

- **The prompt makes the model leave its first guess more often, whether that guess is right or wrong.**† Against `list`, it leaves wrong guesses more (49% against 37%) and right guesses more (11% against 4.5%).
- **Overall it loses.**† With right and wrong starts weighted as they really occur (1,619 to 1,274), `hyp − list` is −67 points [−115, −17].
- **Showing the list is what helps.** `list` beats `top1` on both groups (+155 [+76, +237] and +221 [+147, +298]). Use `list` as the default prompt in M2.
- **The decoder is the bar.** Fusing the same four views without a VLM beats `list` by 212 points [127, 298] overall.† The VLM only sees the first view's belief in text and must judge the other three views itself, so the updated belief should be shown at every step.
- **The recovery gain depends on the threshold.**† At 500 km it is +3.8 pp [+1.7, +6.1]; at 1,000 km +1.6 pp [−0.6, +3.7]. The harm holds at all three.
- **Cut-off answers are not the cause.** 2.7% of `hyp` answers on deceptive starts and 3.7% on right starts could not be parsed. Without those cases the contrasts are +5.4 pp and −7.8 pp.†
