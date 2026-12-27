# geoguessr_test

A testing ground for combining reinforcement learning with retrieval- and
non-retrieval-based perception in embodied, GeoGuessr-style geolocation. The research
plan, hypotheses and kill criteria are in [PLAN.md](PLAN.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). This uses Python 3.11 for compatibility with the ML stack and Kaggle.

```powershell
uv sync --extra embed --extra analysis   # torch is the CUDA 13.2 build on Windows/Linux (see pyproject.toml)
uv run pytest -q
```

The `embed` extra (torch, transformers, Pillow, pandas) is only needed for the embedding code and its tests. Without it, those tests are skipped. On Windows, PyPI's torch is CPU-only, which is fine for tests. Laptop-GPU training later needs the CUDA build.

## Layout

```
src/georl/
  geo.py             distances (WGS-84 geodesic for scoring, vectorised haversine for decoding)
  rewards/           GeoGuessr score S(d) = 5000·exp(-10d/D); Φ_true shaping potential
  envs/              shared env API + episode rules, ForcedCommitWrapper, ToyGraphEnv, Mapillary graph builder
  perception/        belief state B (log-linear pooling, α/t^β), BeliefGuessProvider (belief + decoder D),
                     embed.py: zip-shard → CLIP embedding cache (inlined into the Kaggle notebook)
  decoders/          argmax and expected-score decoders (D)
  policies/          baselines (NeverMove, RandomWalk)
  tier_s/            Phase 3: batched GPU simulator, small actor-critic, PPO
  vlm/               Phase 3b: belief text, prompts, answer parsing, Kaggle VLM runner
  eval/              episode harness, metrics, bootstrap CIs
scripts/             CLI entry points (build_mapillary_graph.py, build_kaggle_notebook.py)
notebooks/kaggle/    generated Kaggle notebooks (don't edit by hand; re-run the builder)
experiments/         one dir per hypothesis; REGISTRY.md tracks status and verdicts
tests/               pytest suite (no network, no data needed)
```

## Episode rules

These mirror GeoGuesser Bench (arXiv 2611.02698), so raw numbers are comparable:

- Every non-commit action uses one step.
- After the budget runs out the agent gets one final answer turn.
- Timeouts, abstentions and unparseable answers score 0.

`ForcedCommitWrapper` replaces those zero-score endings with decoder D's current guess, for *every* policy. That way an RL agent can't win just by learning not to time out. Every episode record carries both `score` (forced commit, the headline number) and `raw_score` (benchmark rules).

## Caching StreetCLIP embeddings for OSV-5M (Kaggle)

1. Upload `notebooks/kaggle/embed_osv5m.ipynb` to Kaggle (File → Import Notebook).
2. Set Accelerator to GPU T4 x2 and Internet to On. Optionally add an `HF_TOKEN` secret.
3. Set `SMOKE_TEST = True` and Run All once. Check the images/s figure.
4. Set it back to `False`, then Save Version → Save & Run All.
5. To continue in a later session, add the previous output as an input; finished shards are skipped.
6. Download the output: `kaggle kernels output <user>/<slug> -p data/osv5m_streetclip`.

The notebook is generated from `src/georl/perception/embed.py`. After changing that file, run `uv run python scripts/build_kaggle_notebook.py`; a test fails if the notebook is stale.

## Phase 1: geocells, cell head, decoder and fusion (laptop GPU)

Needs the cached embeddings in `data/osv5m_streetclip/`. Outputs go to `runs/phase1/` and `experiments/{B1_cell_head,H1_decoder,H2_fusion}/`.

```
uv run python scripts/phase1/train_cell_head.py   # geocells + 3 head seeds, ~4 min each
uv run python scripts/phase1/eval_static.py       # B1 vs B0, H1 decoder
uv run python scripts/phase1/eval_fusion.py       # H2 beta sweep + calibration_vs_views.png
```

## Phase 3: Tier-S RL (laptop GPU)

Needs the Phase 2 caches (`data/mapillary/`) and baseline CSV (`runs/phase2/`). Uses about 1 GB of VRAM.

```
uv run python scripts/phase3/check_sim.py               # gate: simulator = logged baselines
uv run python scripts/phase3/run_suite.py --smoke       # whole pipeline in about a minute, val only
uv run python scripts/phase3/run_suite.py               # H4, H5, H7: 45 runs, about 1 hour; resumes if interrupted
uv run python scripts/phase3/evaluate.py --split eval   # evaluation half, ONCE
uv run python scripts/phase3/analyse.py --split eval    # results.md + pareto.png in experiments/
```

`train.py` trains a single policy, for tuning on val. Outputs go to `runs/phase3/`.

Location splits are frozen in `experiments/splits.json`; every script reads them from there. The H5 follow-up on 459 new locations is `scripts/phase3/h5_followup.py {plan,train,test,report}` (see `experiments/H5_followup/README.md`). Its `test` split is already used.

## Phase 3b: frozen VLM probes (Kaggle, 2× T4)

Tests H3 and H6. The prompts are built and scored on the laptop; only the VLM runs on Kaggle.

1. Build the bundle (about 35 s): `uv run python scripts/phase3b/build_bundle.py`.
2. Upload the two files in `runs/phase3b/bundle/` to Kaggle as a **private** dataset. Keep `runs/phase3b/jobs_meta.csv` here: it holds the true locations.
3. Import `notebooks/kaggle/vlm_probe.ipynb`, add the dataset as an input, and set Accelerator to GPU T4 x2 and Internet to On.
4. **Dev run:** leave `STAGE = "dev"`, then Save Version → Save & Run All (Commit). It runs in the background; an interactive session can be cancelled part-way. The log shows the estimated time of the full run.
5. Download the output with `kaggle kernels output <user>/<slug> -p runs/phase3b/out`, then run `uv run python scripts/phase3b/analyse.py --dev` and read `runs/phase3b/dev.md`. If a prompt changes, repeat from step 1.
6. **Full run:** set `STAGE = "full"` and save a version the same way. Expect about 13 h, so two sessions: when the first ends, add its output as an input and run again; finished answers are skipped. The report cell says how many answers are missing.
7. Download again and run `uv run python scripts/phase3b/analyse.py`.

The notebook is generated from `src/georl/vlm/runner.py`. After changing that file, run `uv run python scripts/build_kaggle_notebook.py`.

## Building a Mapillary graph (prototype)

Get a free client token at mapillary.com/dashboard/developers, then:

```powershell
$env:MAPILLARY_TOKEN = "MLY|..."
uv run python scripts/build_mapillary_graph.py --lat 48.8584 --lon 2.2945 --radius-m 150 --out data/graphs/paris.json
```

Mapillary imagery is CC-BY-SA 4.0. Creator usernames are kept on every node for attribution.
