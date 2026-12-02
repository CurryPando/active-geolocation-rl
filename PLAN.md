# RL + Perception for Embodied Geolocation: Research Plan

Consolidated from two sources:

- `Ideas from research to address common issues.pdf`: five project ideas (a Gemini research summary, dated 2026-12-01).
- The doc **Active Geolocation Agent: Architecture Proposal** (2026-11-24): a four-component architecture, a training pipeline and an ablation table.

Literature claims were checked against the primary papers on 2026-12-02 (see §10).

This repo is a **testing ground**. Its job is to find out cheaply which ideas hold up, drop the ones that don't, and only then spend compute on the ones that survive. The end goal is one focused paper, not five half-finished ones.

---

## 1. The thesis in one paragraph

Strong geolocation work currently falls into groups that don't overlap:

- **Perception models** (PIGEON, GeoCLIP, GeoSURGE) have good visual intuition but make one passive guess.
- **RL-trained VLMs** (Geo-R, GLOBE, GRE Suite, GeoAgent-CVPR, SpotAgent, GeoVista, REVERSE) reason and use tools such as zoom and web search, but only on static images.
- **Embodied benchmarks** (GeoGuesser Bench, GeoAgent-EMNLP, WanderBench/GeoAoT) let VLMs move around but **train nothing**. Their findings agree: agents use movement badly.
  - On GeoGuesser Bench, *removing* movement raises scores for 9 of 13 models.
  - With an unlimited step budget, 5 of 6 models do worse on GeoAgent-EMNLP.
  - Navigation refines a correct first guess but rarely recovers from a wrong one.

**Our bet:** a perception module that keeps a *belief state* (a probability distribution over geocells) is the right interface between the two halves. It gives the RL'd VLM a compact memory, a dense learning signal and a principled reason to stop, and that is what makes RL for embodied geolocation workable. In particular, it should teach the agent *when movement is worth it*.

**The gap is confirmed but closing.** As of 2026-12-02, no paper was found that trains a navigating geolocation agent with RL. GeoGuesser Bench (UC Berkeley Sky Lab, Nov 2026) explicitly calls its environment "a training ground for such agents, which we leave to future work". Expect concurrent work within months, so speed matters (see §12).

---

## 2. How the two sources fit together

The PDF's five ideas and the doc's architecture largely describe the same system from different angles:

| PDF idea | Matching part of the architecture doc | Status in this plan |
|---|---|---|
| 3. Dual-system spatial memory (perception aggregates, VLM plans) | **A** perception + **B** belief state + **C** VLM policy reading a text summary | **Core**: this *is* the architecture |
| 4. Cost-aware action economy (submit / pan-zoom / move) | Per-step cost, commit bonus, step-budget sweep | **Core, promoted**: the verified benchmark results make "knowing when *not* to move" the central failure to fix |
| 1. Information-gain RL (belief entropy as a dense reward) | "Shaping" section: potential-based shaping with expected score as the potential | **Core**: one reward-design question, several variants |
| 2. Hypothesis splitting / anti-anchoring ("active falsification") | Belief top-K as text; not in the doc | **Evaluation lens** first (recovery rate), method variant second |
| 5. OSM road-graph "last mile" | Not in the doc | **Stretch / follow-up paper** |
| — | **D** expected-score guess decoder | **Core, and the cheapest thing to test** |
| — | Duel / self-play layer | **Dropped** (orthogonal to the research question) |

### A correction to carry forward: the shaping terms telescope

PDF idea 1 proposes
`r_t = λ(H(P_{t-1}) − H(P_t)) + γ·log(P_t(g*) / P_{t-1}(g*)) − c_step`.

Both shaping terms are *potential differences* (Φ₁ = −H(P), Φ₂ = log P(g*)), so over an episode they sum to `Φ(final) − Φ(initial)`. Two consequences shape the experiments:

1. **They are not "dense" under vanilla GRPO.** GRPO assigns one advantage to the whole trajectory, so the shaped return only depends on the *final* belief, and the per-step structure is lost. To get real per-step credit assignment you need turn-level advantages or a critic. Candidates:
   - **HyGAE** (arXiv 2607.23605): a turn-level + token-level hybrid advantage with a unified critic, tested on VIRL street-view navigation.
   - **VAGEN** (arXiv 2510.16907): multi-turn VLM agent RL.
   - **PPO.**
2. **They change the optimal policy.** Ng et al.'s invariance guarantee needs Φ(terminal) to be constant. Here the final belief is rewarded directly:
   - `log P(g*)` is a proper scoring rule. It rewards a *correct* confident belief, which is probably fine and arguably desirable.
   - `−H(P)` rewards confidence *regardless of correctness*. The policy can game it by seeking out views that make the perception module overconfident.
   - **Always ablate these two terms separately**, and log entropy drop vs. true-cell probability gain to detect gaming.

### Name collisions to watch

- **GeoAgent (CVPR 2026, Jin et al.)**: static-image RL.
- **GeoAgent (EMNLP 2026 *Findings*, arXiv 2608.29483)**: an embodied navigation benchmark, evaluation only.
- **Geo-R1 (arXiv 2510.00072)**: cross-view RL for geospatial reasoning.
- **Geo-R (arXiv 2601.00388, AAAI 2026)**: retrieval-free RL with a Haversine reward.
- A third, unrelated "Geo-R1" (arXiv 2509.21976) is about remote sensing. Don't cite it.

---

## 3. Hypotheses and kill criteria

Each hypothesis has a cheap test and a pre-stated condition under which we stop pursuing it. "Gain" means a mean GeoGuessr score difference with a 95% bootstrap CI that excludes 0, across ≥ 3 seeds. The thresholds are placeholders; fix them once the baseline variance is known.

| ID | Hypothesis | Cheapest test | Kill / pivot if… |
|---|---|---|---|
| **H0** | **Navigation has headroom** over a strong static model, at least on hard locations | Heuristic and oracle policies over cached perception in a navigable env (Phase 2) | Even an *oracle* explorer gains little over static on the hard split → reframe the paper around static decoding/hedging and the negative result |
| **H1** | Expected-score decoding beats argmax-cell / VLM coordinates when the belief is multimodal | Perception only, no RL (Phase 1) | No gain on multimodal beliefs → drop D, keep argmax |
| **H2** | Multi-view belief fusion is calibrated and improves monotonically with views | Product vs. tempered product vs. learned pooling; measure ECE and true-cell NLL vs. #views | All fusions overconfident and not fixable → feed per-view top-K instead of a fused belief |
| **H3** | A VLM *uses* the belief summary (top-K + entropy as text) | Static VLM with vs. without belief in prompt | No gain → VLM ignores it; try structured tokens or drop the text interface |
| **H4** | Belief-based shaping improves sample efficiency and/or final score vs. terminal-only reward | Small-policy RL first (Phase 3), then VLM | No gain, or gain only via the entropy term with signs of gaming → terminal-only + `log P(g*)` at most |
| **H5** | **RL with action costs learns *when* to move**: it beats both "never move" and "always explore", and gives a better score-vs-steps Pareto frontier | Tiered action costs, paired/contrastive rollouts from the same start | RL agent ≤ max(never-move, tuned step budget) → report as negative, keep a simple step cost |
| **H6** | Conditioning on competing hypotheses raises **recovery** (initial top-1 wrong → final correct) | Recovery-rate metric on a deceptive-start split | No recovery gain over H4/H5 agent → keep only as analysis |
| **H7** | Belief-state memory degrades less with horizon than raw image history | Score vs. step budget (2/5/8/12/20) for both memory types | Curves equal → memory is not the bottleneck at our horizons |
| **H8** *(stretch)* | An offline OSM query tool closes the "last mile" (< 1 km) | Only after the core is done | — |

**Order matters.** H0 decides whether the navigation story exists at all. H1 and H2 are nearly free and produce reportable numbers whatever happens later.

**Why H0 is a real risk, not a formality.** The verified results cut both ways:

- **GeoGuesser Bench (40-step budget).** No-movement *beats* movement for most frontier models. Opus 4.8 scores 4646 static vs. 4352 with movement on the Competition split.
- **WanderBench / GeoAoT (training-free).** Acting gives modest gains, for example o3 goes from 318.8 to 180.3 km mean error.
- **GeoAgent-EMNLP.** Initial distance strongly predicts success (β = −0.43, p < 0.001).

So untrained agents waste movement, but the information is there to be used. Untrained agents underperforming does not prove that movement carries little information. The oracle/greedy headroom study separates the two.

---

## 4. System components

These are taken from the architecture doc, with changes noted.

- **A. Perception.** Cell-embedding contrastive model in the style of GeoSURGE (multi-granularity geocells, image scored against every cell), so its output is a distribution. **Start with an off-the-shelf encoder** plus a trained geocell head, rather than reproducing GeoSURGE from scratch:
  - **StreetCLIP**: CC-BY-NC-4.0, so research use is fine but nothing commercial.
  - **GeoCLIP**: `pip install geoclip`; the repo states no license, so ask the authors or treat it as all-rights-reserved.

  Train and evaluate on *street-level* imagery: **OSV-5M** (5.1M Mapillary images, 225 countries, CC-BY-SA 4.0), not Flickr-style MP-16. Segmentation fusion is an ablation, not a default.
- **B. Belief state.** `P_t(g) ∝ Π_views p(g | view)^τ`, with temperature τ learned or tuned for calibration; learned attention pooling is the alternative. Exposes top-K regions, entropy and expected score.
- **C. VLM policy.** Qwen2.5-VL / Qwen3-VL, 3B first, LoRA. Input: current view, belief summary as text, and an **evidence scratchpad** of crops it chose to keep (from PDF idea 3). It never sees the full raw history. Actions, grouped as the PDF's cost tiers:
  - Tier 0: `commit`
  - Tier 1: `rotate`, `zoom`, `read_text`
  - Tier 2: `move` along the pano graph
- **D. Guess decoder.** `argmax_x E_{g~P}[score(x, g)]` over candidate points (cell centroids plus retrieval refinements). The VLM can output coordinates directly or defer to D; which is better is itself an ablation.
- **Score function (verified).** `S(d) = 5000·exp(−10d / D)`, where D is the haversine diagonal of the map's bounding box. For the world map, **D = 14,916.862 km**, so the decay constant is **1491.686 km**. The doc's 1492.7 was slightly off.
  - Compute distances as geodesic on WGS-84 (geopy), matching GeoGuesser Bench.
  - GeoGuessr's own rule is unpublished.
  - Under this rule, declining to guess is never optimal.

---

## 5. Two-tier experiment strategy (how to iterate cheaply)

Multi-turn VLM RL with images is slow and expensive. Most of the questions above can be settled first with a **small policy over cached perception features**:

- **Tier S (small/fast).** Precompute perception outputs for every node and heading in the environment. The policy is an MLP or small transformer over (belief summary, action candidates), trained with PPO. One run takes minutes to hours on a single GPU. Use it for H0, H4, H5 and H7 in their *mechanism* form: does shaping help, does the cost tier structure help, where do extra steps stop paying off.
- **Tier L (VLM).** Only for hypotheses that survived Tier S, plus anything that needs language: reading signs (H3), hypothesis queries (H6), OCR.

This split is also a paper asset. Tier S results show the effect comes from the belief/reward design and not from VLM quirks, and Tier L shows it carries over to a real agent.

**Baselines that reviewers will ask for:**

- **Never move**: commit at t=0. On GeoGuesser Bench this beats most untrained agents, so it is the bar to clear.
- Random walk at a matched step count.
- **Greedy information-gain planner**: pick the action whose expected entropy reduction is largest, no learning. If RL can't beat this, the RL claim is weak.
- **Training-free acting prompt** (GeoAoT-style).
- Static perception only.
- Static VLM.
- Untrained VLM agent in the env (the GeoGuesser Bench setting).
- Oracle explorer (uses ground truth to choose views): an upper bound on headroom.

**Rollout tooling:**

- GeoGuesser Bench advertises "restorable state". It cites PivotRL (arXiv 2603.21383) for branching rollouts from intermediate states. That is the mechanism the contrastive rollouts in H5 need: fork the same state into commit / look / move branches.
- DriveAgent-R1 (ICLR 2026) is the precedent for mode-contrastive RL. Its arXiv v1 called this "Forced-Contrastive Mode RL"; the ICLR version renamed it Cascaded RL with Mode-Partitioned GRPO.

---

## 6. Environments

The environment is the **#1 risk**, ahead of modeling (the doc's view, and it still holds).

| Env | Actions | Use | Status (verified 2026-12-02) |
|---|---|---|---|
| **E0: Static** | none | Perception, decoder, static VLM (H1–H3) | **OSV-5M** (CC-BY-SA 4.0, Mapillary). Ready to use. |
| **E1: Crop-world** | rotate, zoom on one 360° pano | Tier-1 actions only, so "look harder" can be tested without movement | Can be built from any 360° pano source |
| **E2: Pano graph** | rotate, zoom, move | Full embodied task | Candidates below |

**E2 candidates:**

- **GeoGuesser Bench** (282 tasks, 40-step budget, rotate/tilt/zoom/8-direction move, fully offline package).
  - Release is promised ("will release the package"); no license or link was found yet.
  - The abstract says it supports training.
  - **First choice for evaluation, if it is released.**
  - The Competition split is only 42 rounds, so CIs will be wide.
- **WanderBench** (CVPR Findings 2026; HF `Yushuo-Zheng/WanderBench`).
  - CC BY 4.0. 1,047 graphs, about 32.7K nodes, 2048×1024 panos, move + rotate, no zoom.
  - **Caveat:** the release is graph metadata plus *Google Street View pano IDs*. The imagery has to be fetched under Google's terms, and the locations were picked by an LMM.
- **GeoAgent-EMNLP.** 1,200 locations in 100 cities, live Google Street View API, 8-step budget. The code/environment is "publicly released" per the abstract, but a model summary of its datasheet says the data "should not be used to train" (unverified). **Evaluation only, at most.**
- **Mapillary sequences**: build our own graph. This is the open-license route, but 360° coverage is patchy.
- **StreetLearn** (Manhattan/Pittsburgh only) and **VIRL** (used by HyGAE): fallbacks for debugging RL, not for geolocation claims.

**Rules:**

- No large-scale Google Street View scraping, and no bots on live GeoGuessr (both prohibited by terms of service).
- Cache everything locally.
- Keep a single env API (`reset(seed) → obs`, `step(action) → obs, reward, done, info`) so every policy tier runs against every env.

---

## 7. Evaluation protocol

**Metrics:**

- GeoGuessr score (primary).
- Median km; accuracy at 1 / 25 / 200 / 750 / 2500 km.
- Steps used, tokens, abstention / step-limit-hit rate.
- **Recovery rate** and **refinement rate**: among episodes where the initial top-1 country is wrong / right, the fraction that end right.
- Belief calibration: ECE and true-cell NLL vs. step.
- Pareto curves of score vs. steps/tokens.

**Splits:**

- Overall.
- By **recognizability**, defined as static-perception confidence/correctness at t=0 (easy / medium / hard).
- **Deceptive-start** split (PDF idea 2): starts where static top-1 is a confident wrong answer and the cues are lookalikes (steppe Kazakhstan vs. Montana and similar). It can be built automatically from E0 predictions.
- Held-out countries/regions, to check for memorization.

The likely headline result: *"untrained agents waste movement; a belief-grounded RL agent learns when movement pays, gaining mainly on hard/deceptive locations, and never doing worse than not moving."* A clean result restricted to the hard split is still a paper.

---

## 8. Phased roadmap with go/no-go gates

Each phase ends with a working system and a reportable number.

**Phase 0: Ground truth and setup (≈1–2 weeks)**
- ✅ Literature claims verified (§10).
- **Environment decision.** Watch for the GeoGuesser Bench package release and email the authors about license and training use. In parallel, assess WanderBench imagery access and Mapillary feasibility.
- Repo skeleton, score function, eval harness, experiment registry.
- **Gate:** a usable E2 source exists. If not, E1 (crop-world) becomes the main embodied env and the paper narrows to active *viewing*.

**Phase 1: Static perception, belief, decoder (H1, H2)**
- Geocells (semantic or S2), encoder + cell head, fusion variants, decoder D.
- Output: static baseline numbers, calibration plots, decoder result.

**Phase 2: Headroom study (H0) — the most important gate**
- In E2/E1 with cached perception: never-move, random, greedy info-gain and oracle policies; score vs. step budget, by recognizability split.
- **Gate:** if oracle headroom on the hard split is small, stop the navigation line and write up Phases 1–2 (calibrated belief + hedged decoding + a headroom analysis is a modest but honest paper). Otherwise continue.

**Phase 3: Tier-S RL (H4, H5, H7 mechanisms)**
- PPO small policy: terminal-only vs. `log P(g*)` vs. entropy vs. expected-score potential; step cost and tiers; contrastive paired rollouts.
- Output: which reward/cost recipe to carry into the VLM phase. Expect roughly 2–3 ideas to be cut here.

**Phase 4: Static VLM (H3)**
- Cold-start SFT on reasoning traces, then GRPO with a distance reward (the Geo-R / GLOBE recipe); with and without belief in the prompt.
- **Gate:** RL ≥ SFT and the belief prompt helps. Otherwise fix the interface before navigation.

**Phase 5: VLM navigation RL (core result)**
- Multi-turn RL with the surviving recipe from Phase 3. Turn-level advantages (HyGAE-style or turn-level GRPO; see §2), with PPO as the fallback if unstable.
- Run the ablation table (§9) and the H6/H7 analyses.

**Phase 6: Stretch**
- Active falsification as a method (H6 variant), OSM last-mile (H8), 7B scale-up.

---

## 9. Ablation table (from the doc, extended)

| # | Configuration | Question |
|---|---|---|
| 1 | Perception only (argmax vs. decoder D) | Static baseline strength; does hedging help? |
| 2 | + static VLM, SFT | Does a VLM add anything over A? |
| 3 | + static VLM, GRPO | Does RL beat SFT here? |
| 4 | + belief summary in prompt | Does the VLM use what A provides? |
| 5 | + navigation, terminal reward only | Does exploring help, and on which split? |
| 6 | + shaping: `log P(g*)` / entropy / expected-score potential | Which signal helps; does any get gamed? |
| 7 | + cost tiers / contrastive rollouts | Better Pareto frontier vs. never-move and a tuned step budget? |
| 8 | Belief memory vs. raw-history memory, budgets 2–20 | Does belief memory prevent horizon degradation? |
| 9 | Direct coordinates vs. decoder D at commit | Does hedging help the embodied agent? |
| 10 | vs. greedy info-gain planner and GeoAoT-style prompting (no RL) | Is RL needed at all? |

---

## 10. Verified claims (checked 2026-12-02)

✅ = confirmed in the primary source · ⚠️ = confirmed with a correction · ❌ = not supported · ❓ = still open

### GeoGuesser Bench ([arXiv 2611.02698](https://arxiv.org/html/2611.02698); UC Berkeley, Nov 2026)

| Claim from the PDF / doc | Status | What the paper actually says |
|---|---|---|
| Best agent Claude Opus 4.8 4,352 vs. human champions 4,770 | ✅ | 4352.4 ± 128 (207 km) vs. 4770.3 (70.2 km); Competition split = 42 World Cup Grand Final rounds |
| Best agent averages ≤ 3.1 movement calls | ⚠️ | "the four best … average at most 3.1 move_* calls per episode", the top four models, not Opus alone |
| Weak agents score zero on 39–46% of episodes | ⚠️ | 45.7% (Competition) / 38.6% (Synthetic), **pooled over all models**; about 20% hit the 40-step limit, 15–19% abstain |
| Navigational reasoning causes 60–80% of failures | ⚠️ | True, but it is **GeoGuesser Bench's** finding (FM2: 60.1–80.2% of failed episodes), not GeoAgent's as the PDF says |
| Top static VLMs do nearly as well without movement | ⚠️ | Stronger than that: no-movement **raises** scores for 9/13 models (Competition) and 10 (Synthetic) |
| Planner–Worker–Compressor harness | ✅ | Their own system (Gemini planner, fine-tuned Qwen2.5-VL-7B worker); the Compressor cuts planner tokens about 60% with mixed accuracy effect |
| Score `5000·exp(−10d/D)` | ✅ | D = 14,916.862 km (world) |
| Offline env usable for training | ⚠️ | Fully offline, the abstract says it supports training, RL left to future work; **package not yet released, license unknown** |

### GeoAgent-EMNLP ([arXiv 2608.29483](https://arxiv.org/html/2608.29483v1))

| Claim | Status | What the paper actually says |
|---|---|---|
| Venue EMNLP '26 | ⚠️ | EMNLP 2026 **Findings** |
| "Refinement, not recovery" / confirmation bias | ✅ | Qualitative ("better at confirmation than recovery"); median initial distance 847 km (success) vs. 2,341 km (fail), logistic β = −0.43, p < 0.001 |
| More steps degrade accuracy | ✅ | Unlimited budget worse than 8 steps for 5 of 6 models (e.g. Gemini 3.0 Flash city acc. 50.1 → 39.5); plateau after about action 5 |
| Knowledge and exploration rank models differently | ⚠️ | Not tested as a ranking; it notes that static skill "does not directly translate" (Geo-R1 is worse when agentic) |
| Environment | — | Live Google Street View, 1,200 locations / 100 cities, 8 steps, no zoom; evaluation only |

### Other papers cited in the PDF

| Paper | Status | Notes |
|---|---|---|
| Geo-R (AAAI '26, [2601.00388](https://arxiv.org/html/2601.00388)) | ✅ | Haversine coordinate reward, retrieval-free |
| Geo-R1 ([2510.00072](https://arxiv.org/html/2510.00072v1)) | ⚠️ | Exists, but it is **cross-view** geospatial RL, not street-view geolocation |
| GeoVista ([2511.15705](https://arxiv.org/abs/2511.15705), ICML '26) | ✅ | 7B, zoom + web search, SFT → RL (CasPO), hierarchical country/state/city reward |
| REVERSE ([2605.26861](https://arxiv.org/html/2605.26861v1)) | ⚠️ | 4B; process rewards for where to look / what to query / what to trust; 48.3% @25 km on Im2GPS3k. The PDF's "rivals >10× larger models" is not confirmed |
| GeoPAVE (EMNLP '26 main, [2608.29880](https://arxiv.org/pdf/2608.29880)) | ⚠️ | Hypothesize → verify (support / refute / refine) using **web search**; the word "veto" is the PDF's, not the paper's |
| DriveAgent-R1 (ICLR '26, [2507.20879](https://arxiv.org/abs/2507.20879v2)) | ⚠️ | Forced-contrastive mode RL in v1; renamed Cascaded RL / MP-GRPO in the ICLR version |
| AdaptVision (CVPR '26, [2512.03794](https://arxiv.org/abs/2512.03794)) | ✅ | Low-res first, crop tool on demand, DTPO |
| Vision tool-use RL analysis (ICML '26, [2602.01334](https://arxiv.org/abs/2602.01334)) | ✅ | "Intrinsic learning dominates"; tool RL mainly reduces tool-induced harm, rather than teaching the model to master tools. Supports the PDF's "conservative, not corrective" claim |

### Newly found, relevant (not in either source)

| Paper | Why it matters |
|---|---|
| **WanderBench / GeoAoT** ([2603.10463](https://arxiv.org/html/2603.10463v1), CVPR Findings '26) | **Closest prior work.** Navigable pano graphs + action-taking agent, but **training-free**. Must cite and beat. Possible E2 source (see §6) |
| SpotAgent ([2602.09463](https://arxiv.org/html/2602.09463v3)) | GRPO geolocation agent, single image |
| Thinking with Map ([2601.05432](https://arxiv.org/html/2601.05432)) | Multi-turn agent-in-the-map geolocation; related to idea 5 |
| HyGAE ([2607.23605](https://arxiv.org/pdf/2607.23605)) | Turn-level advantage for multi-turn VLM RL; tested on VIRL street-view navigation |
| VAGEN ([2510.16907](https://arxiv.org/pdf/2510.16907)) | Multi-turn VLM agent RL framework |
| PivotRL ([2603.21383](https://arxiv.org/abs/2603.21383)) | Branching rollouts from intermediate states (for contrastive rollouts) |

### Still open ❓

- GeoGuesser Bench package release date and license.
- The GeoAgent-EMNLP datasheet's "no training" clause and data license (only seen in a model summary).
- GeoCLIP license (none stated in the repo).
- Whether CC-BY-SA on OSV-5M imposes anything on trained weights.
- **Concurrent work:** repeat the search monthly (keywords: embodied / interactive geolocation + RL / GRPO / PPO).
- Claims that were already noted in the doc: GeoSURGE's geographic-embedding gain comes from one IM2GPS ablation, and Street View performance (GWS15k) is much lower than the Flickr benchmarks, so measure on our own target data.

---

## 11. Proposed repo layout

```
PLAN.md
README.md
pyproject.toml
configs/                 # hydra/yaml configs, one per experiment
src/georl/
  envs/                  # static (E0), crop-world (E1), pano-graph (E2), shared API
  perception/            # geocells, encoders, cell heads, belief fusion
  decoders/              # argmax, expected-score
  policies/              # never-move, random, greedy-infogain, oracle, small-RL, VLM
  rewards/               # score fn, shaping terms, step costs
  training/              # PPO (tier S), SFT + GRPO (tier L)
  eval/                  # metrics, splits (recognizability, deceptive-start), plots
experiments/
  H0_headroom/           # each: README (hypothesis, kill criterion), config, results.md
  H1_decoder/
  ...
data/                    # gitignored; caches of panos and perception outputs
docs/lit/                # one-page notes per paper (verified claims only)
```

**Conventions:**

- Every experiment directory states its hypothesis and kill criterion *before* running.
- ≥ 3 seeds; bootstrap CIs.
- Results logged to W&B or CSV, with a one-line verdict: **promising / inconclusive / dead**.

---

## 12. Open decisions (need your input)

1. **Compute budget.** This is the open comment in the architecture doc. The plan assumes 3B first and 7B only as a scale-up. What GPUs and hours are available decides how much of Phase 5 is feasible.
2. **Environment source.** GeoGuesser Bench (best fit, not released yet), WanderBench (open metadata, imagery depends on Google), or our own Mapillary graph (open, more work). Contacting the GeoGuesser Bench authors early is cheap and high-value.
3. **Venue and timeline.** The gap is open now, and the strongest benchmark group says it is next on their list. Consider an early workshop paper on Phases 1–3 (headroom + Tier-S RL), then the full VLM paper. NeurIPS/ICLR-style (method + ablations) vs. CVPR-style framing changes which of Phases 5–6 must be finished.
4. **Paper scope.** Recommended core:
   - the belief-state interface (A+B+D);
   - learning *when* to move, through action costs plus belief-based reward (ideas 4 + 1);
   - recovery analysis (idea 2, as evaluation).

   OSM last-mile (idea 5) is a strong *second* paper and shouldn't be squeezed into the first.
