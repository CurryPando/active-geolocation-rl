# M2 GPU-hours by phase (2026-12-29)

All of M2 comes to **about 4,400 A100-hours**, with a plausible range of 1,100 to 9,000. A smaller core package that answers the main question is **about 1,300**. The first thing to run is a **pilot of about 125**, because it replaces the most uncertain number here with a measured one.

"A100-hour" means one 80 GB A100 for one hour. Nothing in M2 has been run yet, so these are estimates from other people's runs plus our own VLM probe timings.

| | Low | Planned | High | Planned cost at $2.50/h | Planned time on 4 GPUs |
|---|---:|---:|---:|---:|---:|
| Pilot | 30 | 125 | 240 | $310 | 1.3 days |
| Core package (part of Phase 5) | 320 | 1,325 | 2,625 | $3,300 | 14 days |
| Phase 4: single photo, SFT and GRPO | 140 | 380 | 1,025 | $950 | 4 days |
| Phase 5: multi-turn navigation RL (includes the core) | 560 | 2,360 | 4,630 | $5,900 | 25 days |
| Phase 6: extensions, 9B, benchmark | 395 | 1,665 | 3,340 | $4,150 | 17 days |
| **All of M2 (Phases 4–6)** | **1,100** | **4,400** | **9,000** | **$11,000** | **46 days** |

- The low and high columns put every unit cost at its low or high end at once, so the truth is probably inside them.
- The pilot is not in the total. If its settings survive, its run counts as one of the Phase 5 runs.
- Price: Hugging Face Jobs, $10 per hour for four A100s (checked 2026-12-29). Days assume the GPUs never sit idle.

This replaces an earlier rough figure of about 300 GPU-hours for 15 runs, which used 20 hours per run and left out the critic, failed runs and evaluation.

## What one run costs

A100-hours for one run of the 4B model:

| Run | Low | Planned | High | Where it comes from |
|---|---:|---:|---:|---|
| Multi-turn RL | 20 | 60 | 110 | Low: FineEnvs, no critic. Planned and high: VAGEN, with a critic |
| Single-photo GRPO | 15 | 28 | 80 | Planned: FineEnvs' last 750 steps. High: GLOBE. Low: my guess |
| SFT | 2 | 5 | 10 | My guess; no source found |
| Evaluating one multi-turn run | 1 | 4 | 19 | Our Kaggle probe timings |
| Evaluating one single-photo run | 0.5 | 1 | 2 | Our Kaggle probe timings |

**The sources:**

- **[FineEnvs](https://github.com/adithya-s-k/FineEnvs/tree/main/03-geoguesser)** (Qwen3.5-4B, LoRA, 4× A100) is the closest match.
  - 300 steps take about 5 hours, so 20 A100-hours for 4,800 episodes.
  - Its longest run spent about $70 on its last 750 steps: 28 A100-hours for 6,000 episodes.
  - Both work out to 15–17 GPU-seconds per episode, even when the agent took only about one turn. Ours should take more turns if it learns to move well, so 20 hours is a floor.
- **[VAGEN](https://arxiv.org/abs/2510.16907)** (Qwen2.5-VL-3B, multi-turn, with a critic of the same size) reports 30–40 H100-hours per navigation or game task. Its text implies 16–32 per run.
  - Planned: the middle of 16–40 is 28 H100-hours. I count one H100 as two A100s, giving about 60.
  - High: 40 H100-hours, scaled from 3B to 4B, gives about 110.
- **[GLOBE](https://arxiv.org/abs/2506.14674)** (7B, single photo, GRPO) reports 0.44 examples per second on 8 H20s with 33,000 training photos. One pass is about 167 H20-hours, or about 80 A100-hours by raw speed.
- **Our Phase 3b probe:** the 4B took 0.9 T4-seconds for a short answer about one photo, and 4.2 for a long answer about four. By raw speed, an A100 is about 4.8 T4s. Evaluation is 2,295 test episodes (459 locations × 5 starts) plus 1,600 validation episodes, at 4, 8 or 20 turns each.

**Multipliers:**

- **Failed runs and debugging: ×1.85** on training only (×1.3 in the low column). FineEnvs spent about $450 on training, but its four reported runs add up to about $243 by my count.
- **Raw image history: ×1.5.** My guess, for longer prompts.
- **9B instead of 4B: ×2.5.** From our probe, where the 9B used 2.5–2.9 times the GPU time per answer with photos (counting both T4s it was spread over).

## What is in each phase

Planned A100-hours, with failed runs included. Every comparison uses 3 seeds, as PLAN §3 requires.

**Phase 4: 378**

| Runs | Hours |
|---|---:|
| SFT with and without the belief, 6 runs | 56 |
| GRPO with and without the belief, 6 runs | 311 |
| Evaluation | 12 |

**Phase 5: 2,360**

| Runs | Hours | Core? |
|---|---:|---|
| Warm start on example episodes, both kinds of memory, 6 runs | 69 | yes |
| Step-cost pilots, 3 costs × 1 seed | 333 | yes |
| Main recipe, 3 runs | 333 | yes |
| Raw image history instead of the belief, 3 runs | 500 | yes |
| `commit(lat, lon)` instead of `commit(D)`, 3 runs | 333 | |
| No belief-update action, 3 runs | 333 | |
| `Φ_true` shaping, 3 runs | 333 | |
| Evaluation, including step budgets 2–20 | 126 | 90 of it |

The main recipe is the terminal score plus a critic, which is what PLAN's H4 rule falls back to now that H4 is dead. The never-move and confidence-stop baselines need no training.

**Phase 6: 1,664**

| Runs | Hours |
|---|---:|
| Competing hypotheses, trained (H6), 3 runs | 333 |
| 9B scale-up of the main recipe, warm start included, 3 runs | 902 |
| OSM last-mile tool (H8), 3 runs | 333 |
| Evaluation, including GeoGuesser Bench | 96 |

## Suggested order

1. **Pilot, about 125 hours.** One warm start, one multi-turn run, one evaluation. It measures the real cost per run and shows whether the agent collapses to one turn, as FineEnvs' did.
2. **Rest of the core package, about 1,200–1,325 hours.** It asks whether a trained VLM beats never-move and the confidence stop, and whether the belief beats raw image history.
3. **Everything else, about 3,100 hours,** only if the core gives a reason to continue.

**Easiest cuts:**

- **`Φ_true` shaping, 345 hours with evaluation.** H4 found no clear gain from it in M1.
- **9B scale-up, about 930 hours with evaluation.** The 9B agreed with the 4B in the frozen probe, though that says little about training.

## What could change this

- **Cost per multi-turn run** matters most. Multi-turn RL is about 83% of the total, so doubling its cost nearly doubles M2.
- **Training locations are a blocker that GPU-hours don't show.** We have 108 training locations; FineEnvs drew from 3,452 tasks. Phase 5 needs many more first. That is mostly Mapillary downloading, and embedding 1,000 more locations takes about 2 hours on Kaggle.
- **GPU type.** The plan assumes four 80 GB cards in one machine, like FineEnvs. Smaller cards may not fit a 4B model plus a critic. That is untested.
- **Not included:** generating example episodes with a large model or API, hyperparameter searches beyond the step cost, and storage.

After the pilot, put the measured costs into `UNIT` in `scripts/m2/estimate_compute.py` and run it again:

```powershell
uv run python scripts/m2/estimate_compute.py
```
