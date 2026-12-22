# H5 follow-ups: is learned stopping better than a short fixed walk? (2026-12-21)

Status: **done 2026-12-21; H5 is negative.** Results, and the choices made for the *decide* items: `experiments/H5_followup/README.md`. The text below is the plan as written beforehand.

## Why H5 needs a follow-up

H5 passed its registered test on the evaluation half (148 locations): the primary policy (`branch_c20_b40_belief`, 20 points per step) scores 2990 in 4.4 steps, +100 [+23, +180] over the reference `confstop_s1_t3000`. Three things stop us from claiming it:

| Problem | Evidence (post hoc, `experiments/H5_when_to_move/results_robustness.md`) |
|---|---|
| **The baseline set had a hole.** Fixed budgets started at k = 8. | Against a mix of k = 4 and k = 5 at the policy's own 4.4 steps, the lead is +55 [−11, +121]. "Take a few steps first" may explain much of the win. |
| **A few locations carry it.** | Without the 3 most favourable locations: +60 [−5, +123] against the reference. |
| **It depends on the graph.** | Against the reference: junction graphs +186 [+98, +278], single roads +32 [−82, +153]. |

The evaluation half is now used, so none of this can be settled on it.

**The question:** does the policy beat the best short fixed walk at the same number of steps, on locations nobody has looked at?

## Follow-up 1: add short fixed budgets to the baselines

- Add the scan-1 frontier explorer at **k = 2, 3, 4, 5, 6** to the registered set (k ∈ {8, 16, 24, 32, 39}, plus the confidence stop at every τ).
- *Decide:* also add a **confidence stop with a minimum number of steps** (walk m steps, then apply the usual rule). The plain confidence stop commits at step 0 in at least half the episodes, so this is the obvious cheap fix for its weakness, and a fairer opponent for "learned when to move".
- **Code:** `KS` and `PARETO_BASELINES` in `scripts/phase3/common.py`. `robustness.py` already runs k = 2–6 in the simulator. `check_sim.py` compares against the Phase 2 CSV, so the new budgets must also be run through `baseline_study.py`, or left out of the parity check.

This needs no new data and should come first.

## Follow-up 2: build new test locations

**How many.** On the evaluation half, the per-location standard deviation of (policy − fixed 4/5-step mix) is 414 points. For 80% power at a two-sided 5% level:

| True lead over the fixed walk | Test locations needed |
|---|---|
| +80 | about 210 |
| **+55 (the estimate we have)** | **about 445** |
| +40 | about 840 |
| +30 | about 1,500 |

+55 comes from the same data that produced the win, so the true lead may be smaller. **Suggested target: 450 new locations.** Another 148 would leave the CI as wide as it is now (about ±66).

**How many seeds.** The last build turned 3,883 attempted seeds into 296 usable locations (7.6%). 450 locations therefore need about **5,900 new seeds**. Only 117 of the old seeds are left, and 111 of those are in countries already at the 8-location cap. The cap will also bind sooner in the second build; if it is raised, report the change in country mix.

**Before building, two things in the pipeline must change:**

1. **Location ids and archiving.** `sample_seeds.py` always numbers from `0000`, so a second seed file would clash with existing ids. `--force` archives the current graphs, views and embeddings instead of adding to them. It needs an append mode: ids from `4000`, a new `--seed`, and a minimum distance to existing seeds. `build_graphs.py` already rejects graphs within 1 km of an accepted location.
2. **Splits must be frozen.** Every split is a permutation of *all* location ids. Adding one location reshuffles them, which would mix used evaluation locations and training locations into the new test set. Write the current split to a file and read it everywhere (`splits` in `scripts/phase3/common.py`, `split_locations` in `scripts/phase2/common.py`, and the inline copies in `baseline_study.py` and `fit_fusion.py`).

**Then:** `build_graphs` → `render_views` → `embed_views` → `cache_cell_logp --seeds 0 1 2`. Keep the leak checks and build settings of the v2 build. The last 300 locations took 3.3 GB of views, so allow about 5 GB. Do not look at scores on the new locations during this step.

## Follow-up 3: train on more locations

PPO trained on 108 locations. At zero step cost it stops after about 14 of 40 steps. On its training locations that matches the 39-step explorer, but on held-out ones it trails it. So it may have had too little data to learn when walking further pays off.

- **The used evaluation half can now become training data.** That gives 256 training locations instead of 108, with the same 40 for validation and no new builds. It can never be a test set again.
- Retrain the 5 costs × 3 seeds (about 70 s per run) into a new `--out`. Keep `runs/phase3/train/`: it is gitignored and holds the policies that produced the H5 result.
- *Decide:* **the training signal.** H5 used `branch`, picked on 40 validation locations, but `branch` came last on the evaluation half (−27 [−63, +8] vs terminal-only). H4 found no arm better than terminal-only reward, so `terminal` is the simpler default.

## Follow-up 4: rerun the test once

Write the rule into `experiments/` before scoring anything. Proposed:

- **Test set:** the new locations only, 5 starts each, 3 head seeds, scored once.
- **Primary policy** (*decide*): one of
  - the **existing** policy, unchanged. This is a straight replication of the H5 result. *(Suggested.)*
  - the **retrained** policy from follow-up 3, with its cost picked on validation. This is a test of the better-trained version.

  Report the other one as secondary, in the same single evaluation.
- **Pass:** both paired 95% CIs (cluster bootstrap over locations) have a lower bound above 0:
  1. policy − best baseline using ≤ the policy's mean steps (the original H5 rule, with the extended baseline set);
  2. policy − best mix of two baselines at the policy's own mean steps.
- **Otherwise:** H5 is negative. Report that a short fixed walk does as well as learned stopping.
- **Secondary, reported either way:** junction vs single-road graphs, results by head seed, results without the most favourable locations, the share of road-axis headings, and the other step costs.

**Junction graphs.** Against the 4/5-step mix the lead is +120 [+19, +235] on 65 junction graphs and +4 [−77, +85] on 83 single roads. That makes sense, since a single road offers fewer choices, but the split was examined after the fact. Treat it as a named secondary hypothesis. Detecting +120 needs about 110 junction locations, and 450 new ones should contain about 200 at the current 44% rate.

## Order of work

1. Freeze the splits to a file; check that the existing results still reproduce.
2. Add the short budgets (and the minimum-steps stop, if wanted). Compare on **validation** only.
3. Add the append mode to `sample_seeds.py`, then build, render and embed the new locations.
4. Retrain on 256 locations.
5. Settle the *decide* items and write down the final rule.
6. Evaluate once.

**Early exit.** If the policy shows no lead over the short budgets on validation in step 2, consider stopping there. Validation has only 40 locations and was used to pick the policy, so a lead there proves little, but no lead at all would make the new build hard to justify.

## Sources

- Results: `experiments/H5_when_to_move/{README,results,results_robustness}.md`; training signal: `experiments/H4_shaping/results.md`.
- The sample-size table, the 414-point spread and the junction figures against the 4/5-step mix were computed for this document from `runs/phase3/eval/eval.csv` and a simulator run of k = 4 and 5. `scripts/phase3/h5_followup.py plan` now writes them (`experiments/H5_followup/results_plan.md`). Sample size = (2.8 × spread / lead)².
- Seed yield: `data/mapillary/seeds.jsonl` and `manifest.jsonl`.
