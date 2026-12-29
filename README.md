# When is it worth moving? RL for street-level geolocation

In a GeoGuessr-style game, an agent is dropped on a street and has to say where it is. It can look around, walk down the road, or guess. This project tests whether reinforcement learning (RL) can teach it **when moving is worth it**.

**The short answer so far:** moving helps, but a small learned policy does not beat a simple stopping rule.

- **Walking beats looking around** by 284 points out of 5,000 (95% CI 191 to 380), using about 39 steps instead of 7.
- **Learned stopping ties a simple rule.** On 459 new locations, the policy was +2 points (−22 to +24) against the best confidence rules at the same number of steps.
- **A frozen vision-language model (VLM) reads the agent's belief but adds nothing measurable to it:** +35 points (−23 to +94) over using the belief alone.

These results are for a very small policy and for frozen VLMs. Training a VLM agent is the next stage, and it has not started.

## Status

- **Milestone 1 is done** (December 2026): perception, environments, baselines, small-policy RL and frozen VLM probes. All of it ran on a 6 GB laptop GPU and Kaggle's free tier.
- **Milestone 2 needs outside compute:** multi-turn RL on a VLM. The estimate is about 4,400 A100-hours, or 1,300 for the core experiments ([docs/M2_compute_estimate.md](docs/M2_compute_estimate.md)).

## Results

The main test: 459 locations nobody had looked at, 5 starts each, 3 seeds, scored once.

| Agent | Score | Steps |
|---|---:|---:|
| Never move | 2516 | 0 |
| Fixed walk, 4 steps | 2938 | 4.0 |
| Confidence stop, at least 2 steps | 3020 | 3.6 |
| **Learned policy (PPO)** | **3029** | **4.0** |
| Fixed walk, 39 steps | 3098 | 38.8 |

The learned policy beats fixed walks of the same length by 91 points (55 to 128), so adapting is useful. The confidence stop just gets the same with two tuned numbers. Details: [experiments/H5_followup](experiments/H5_followup/README.md).

Every hypothesis had its pass and fail rule written before it ran:

| ID | Idea | Verdict | What happened |
|---|---|---|---|
| [H0a](experiments/H0a_headroom/README.md) | Moving shows the model useful new views | Promising | Walking beats looking around by 284 |
| [H0b](experiments/H0b_semantic/README.md) | Moving reveals signs and text that help | Inconclusive | +23; readable text is rare |
| [H1](experiments/H1_decoder/README.md) | Guessing the best expected score beats the top cell | Dead | 39 points worse, on every seed |
| [H2](experiments/H2_fusion/README.md) | The belief stays calibrated as views add up | Promising, narrow | Multiplying views collapses; scaled-down pooling works, though not at every view count |
| [H3](experiments/H3_belief_text/README.md) | A VLM uses the belief text | Promising, narrow | +572 over the photo alone, no clear gain over the belief alone |
| [H4](experiments/H4_shaping/README.md) | Reward shaping helps RL | Dead | Best version +28, not a clear gain |
| [H5](experiments/H5_followup/README.md) | RL learns when to move better than simple rules | Negative | Ties the confidence stop |
| [H6](experiments/H6_hypotheses/README.md) | Arguing for and against each country fixes wrong guesses | Inconclusive | Fixes some wrong guesses, breaks right ones |
| [H7](experiments/H7_memory/README.md) | A belief is better memory than raw past views | Dead | No clear gain; a weak test, since runs stayed short |

H8, a map tool for the last few kilometres, has not been started. [experiments/REGISTRY.md](experiments/REGISTRY.md) has the full record with intervals.

**Limits worth knowing:**

- Mapillary's 360° coverage is uneven, so the locations are not a fair sample of the world.
- Nearly all OSV-5M test photographers also appear in its training set, which flatters the single-photo scores. The findings on moving and stopping hold for both groups ([experiments/photographer_split](experiments/photographer_split/README.md)).
- Both location test sets have been used. A new claim about stopping needs new locations.

## How it works

1. **See.** A frozen StreetCLIP encoder and a small trained head turn each view into probabilities over 3,201 map cells.
2. **Combine.** The views are pooled into one belief: `log P_t(g) = (α / t^β) · Σ log p(g | view) − log Z`.
3. **Decide.** A small policy sees a summary of the belief and the street graph, then turns, moves or commits. It never sees pixels.
4. **Guess.** The guess is the centre of the most likely cell, scored as `5000 · exp(−10d / 14,917 km)`.

The streets are small graphs of Mapillary 360° panoramas: 296 locations in the first build, plus 459 for the final test.

**Episode rules** follow GeoGuesser Bench ([arXiv 2611.02698](https://arxiv.org/abs/2611.02698)): every action except the guess costs one step, up to 40 steps. The benchmark scores a timeout or invalid answer as 0. Here, `ForcedCommitWrapper` submits the agent's current best guess instead, for every policy, so RL can't win just by learning not to time out. Each episode logs both `score` (forced commit, the headline number) and `raw_score` (benchmark rules).

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.11.

```powershell
uv sync --extra embed --extra analysis
uv run pytest -q
```

- The tests need no data, network or GPU, and take about a minute. Without the `embed` extra, the ones that need torch are skipped.
- On Windows and Linux, torch is the CUDA 13.2 build (set in `pyproject.toml`).

## Reproducing the experiments

**The data is not in the repo.** You can rebuild it with the steps below, but Mapillary's coverage changes, so a new build will not match ours exactly. Location ids and splits are frozen in `experiments/splits.json`, and every script reads them from there.

Each phase needs the outputs of the one before it. Caches go to `data/` and run outputs to `runs/`; both are gitignored.

### 1. Cache image embeddings (Kaggle, one session)

1. Import `notebooks/kaggle/embed_osv5m.ipynb` into Kaggle. Set Accelerator to GPU T4 x2 and Internet to On. An `HF_TOKEN` secret is optional.
2. Set `SMOKE_TEST = True` and run it once to check the speed.
3. Set it back to `False`, then Save Version → Save & Run All. To continue in a later session, add the previous output as an input.
4. Download the result: `kaggle kernels output <user>/<slug> -p data/osv5m_streetclip`

### 2. Phase 1: cells, cell head, fusion (H1, H2)

```powershell
uv run python scripts/phase1/train_cell_head.py   # cells + 3 seeds, about 4 min each
uv run python scripts/phase1/eval_static.py       # H1 and the single-photo baselines
uv run python scripts/phase1/eval_fusion.py       # H2
```

### 3. Phase 2: street graphs and baselines (H0a, H0b)

Get a free token at [mapillary.com/dashboard/developers](https://www.mapillary.com/dashboard/developers) and put `MAPILLARY_TOKEN=MLY|...` in a `.env` file. That file is gitignored.

Build the graphs and cache the model's outputs. Allow about 13 GB of disk for all 755 locations.

```powershell
uv run python scripts/phase2/sample_seeds.py
uv run python scripts/phase2/build_graphs.py --target-ok 300
uv run python scripts/phase2/render_views.py
uv run python scripts/phase2/embed_views.py
uv run python scripts/phase2/cache_cell_logp.py --seeds 0 1 2
```

Then run the studies:

```powershell
uv run python scripts/phase2/baseline_study.py --fusion phase1   # H0a; Phase 3 needs its output
uv run python scripts/phase2/fit_fusion.py                       # H2 on Mapillary; H0b needs its output
```

H0b also reads signs with OCR, which needs `uv sync --extra embed --extra analysis --extra ocr`. Its commands are in [experiments/H0b_semantic](experiments/H0b_semantic/README.md).

### 4. Phase 3: RL (H4, H5, H7)

Uses about 1 GB of GPU memory.

```powershell
uv run python scripts/phase3/check_sim.py               # gate: the simulator must match the Phase 2 baselines
uv run python scripts/phase3/run_suite.py --smoke       # whole pipeline in about a minute
uv run python scripts/phase3/run_suite.py               # 45 runs, about 1 hour; resumes if interrupted
uv run python scripts/phase3/evaluate.py --split eval   # evaluation half, once
uv run python scripts/phase3/analyse.py --split eval    # writes results.md and pareto.png
```

The final test on 459 new locations is `scripts/phase3/h5_followup.py`. Its steps are in [experiments/H5_followup](experiments/H5_followup/README.md).

### 5. Phase 3b: frozen VLM probes (H3, H6; Kaggle, about 13 hours)

Prompts are built and scored locally. Only the VLM runs on Kaggle.

1. Build the bundle: `uv run python scripts/phase3b/build_bundle.py`
2. Upload the two files in `runs/phase3b/bundle/` to Kaggle as a **private** dataset. Don't upload `runs/phase3b/jobs_meta.csv`: it holds the true locations.
3. Import `notebooks/kaggle/vlm_probe.ipynb`, add the dataset, and set GPU T4 x2 and Internet On.
4. Run it once with `STAGE = "dev"` (Save Version → Save & Run All). Download the output with `kaggle kernels output <user>/<slug> -p runs/phase3b/out`, then check it with `uv run python scripts/phase3b/analyse.py --dev`.
5. Set `STAGE = "full"` and run again. It takes two sessions: add the first one's output as an input to the second, and finished answers are skipped.
6. Download again and run `uv run python scripts/phase3b/analyse.py`

Both notebooks are generated from `src/georl/`. After changing `perception/embed.py` or `vlm/runner.py`, run `uv run python scripts/build_kaggle_notebook.py`. A test fails if a notebook is out of date.

## Layout

```
src/georl/
  geo.py             distances
  splits.py          the frozen location splits
  envs/              episode rules, street-graph environments, Mapillary graph builder, forced commit, toy world
  perception/        embedding cache, cells, cell head, belief, calibration
  symbolic/          sign reading: OCR text to clues to cell probabilities
  decoders/          top-cell and expected-score guesses
  policies/          never move, look around, random walk, frontier explorer, confidence stop, oracle
  rewards/           score and shaping
  tier_s/            GPU simulator, small policy, PPO
  vlm/               VLM prompts, answer parsing, Kaggle runner
  eval/              episode harness, metrics, bootstrap intervals
scripts/             command-line entry points, by phase
notebooks/kaggle/    generated notebooks; don't edit by hand
experiments/         one folder per hypothesis: rule, setup, results
docs/                literature update, plans, compute estimate; reviews and responses in docs/reviews/
tests/               pytest suite
```

## Where to read more

- [PLAN.md](PLAN.md): the full research plan, with hypotheses, kill criteria and checked literature claims
- [experiments/REGISTRY.md](experiments/REGISTRY.md): every verdict in one table
- [docs/Literature_update_2026-12-22.md](docs/Literature_update_2026-12-22.md): related work, including the closest existing project, [FineEnvs GeoGuesser](https://github.com/adithya-s-k/FineEnvs/tree/main/03-geoguesser)
- [docs/reviews/](docs/reviews/): AI-written critiques of Phases 0 to 2, and what changed because of them

Mapillary imagery is CC-BY-SA 4.0. Creator usernames are kept on every graph node for attribution.
