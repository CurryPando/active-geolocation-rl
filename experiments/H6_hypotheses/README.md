# H6: competing hypotheses improve recovery

- **Status:** code ready, waiting for the Kaggle runs
- **Verdict:** —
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
- **Forced commit:** an answer that cannot be parsed counts as the initial first guess, so it is never a recovery.

## Limits known in advance
- The deceptive starts are chosen using the truth, so scores on them are low by construction. Only contrasts between arms mean anything.
- On calibration data the truth is within 750 km of one of the 5 listed points in about 54% of wrong starts. That roughly caps what choosing from the list can recover.

## Results
`results.md`, written by `scripts/phase3b/analyse.py`.
