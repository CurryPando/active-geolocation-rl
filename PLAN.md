# RL + Perception for Embodied Geolocation: Research Plan

Consolidated from:

- Five project ideas from a Gemini research summary (2026-12-01).
- An architecture proposal (2026-11-24): a four-component architecture, a training pipeline and an ablation table.
- An AI review of the first plan. All six points were accepted, some with refinements (see §11).

Literature claims were checked against the primary papers on 2026-12-02 (see §10).

This repo is a **testing ground**. Its job is to find out cheaply which ideas hold up, drop the ones that don't, and only then spend compute on the ones that survive.

---

## 0. Constraints and strategy

**Resources.** This is one person working independently. Compute is:

- **Laptop:** RTX A1000, 6 GB VRAM.
- **Kaggle free tier:** about 30 GPU-hours/week (the quota floats). The GPUs are 2× T4 (16 GB each, no bf16) or a P100, possibly being retired. Sessions are capped at about 12 h. Check the current limits in account settings.

**Strategy.** The project is split into two milestones.

- **Milestone 1 (M1) is the deliverable for now.** It is built so that *every experiment fits on the laptop or a Kaggle session*. M1 must stand alone as a workshop paper *and* serve as the pitch for compute access.
- **Milestone 2 (M2), multi-turn VLM RL, only starts once external compute is secured.** M2 needs on the order of several 40–80 GB GPUs for weeks. It is planned here so the pitch can say exactly what the compute is for.

**What this rules out in M1:**

- Training the perception encoder end to end. Instead, freeze a CLIP-family encoder, cache its embeddings once, and train only small heads on top.
- Multi-turn VLM RL.
- Anything that needs the full OSV-5M images on disk at once. Work on a subset and stream.

**What makes M1 cheap.** Almost everything runs on **cached embeddings**: StreetCLIP features computed once per image or view. Training a geocell head, belief fusion, decoding, the headroom study and Tier-S RL policies all then cost minutes on the laptop. VLMs appear in M1 only as frozen inference *probes* on Kaggle.

---

## 1. The thesis in one paragraph

Strong geolocation work currently falls into groups that don't overlap:

- **Perception models** (PIGEON, GeoCLIP, GeoSURGE) have good visual intuition but make one passive guess.
- **RL-trained VLMs** (Geo-R, GLOBE, GRE Suite, GeoAgent-CVPR, SpotAgent, GeoVista, REVERSE) reason and use tools such as zoom and web search, but only on static images.
- **Embodied benchmarks** (GeoGuesser Bench, GeoAgent-EMNLP, WanderBench/GeoAoT) let VLMs move around but **train nothing**. Their findings agree that untrained agents waste their action budget:
  - On GeoGuesser Bench, a look-and-zoom-only setting beats full movement for 9 of 13 models. Part of that gain comes from fewer timeouts, which score 0.
  - With an unlimited step budget, 5 of 6 models do worse on GeoAgent-EMNLP.
  - Navigation refines a correct first guess but rarely recovers from a wrong one.

**Our bet:** a perception module that keeps a *belief state* (a probability distribution over geocells) is the right interface between the two halves.

- The belief also takes in symbolic evidence, such as text read on signs.
- Its expected GeoGuessr score is a geometry-aware, ungameable training signal.
- It gives the agent a compact memory, a value for "commit now" and a principled reason to move or stop.

Whether this lets RL teach an agent *when moving is worth it* is still open. In M1 it did not: for a small policy, expected-score shaping gave no gain (H4) and learned stopping only tied a simple confidence rule (H5). M2 asks the same question of a VLM agent.

**The gap is narrower than first thought** (revised 2026-12-22; `docs/Literature_update_2026-12-22.md`).

- **No published paper found** trains a navigating street-level geolocation agent with RL. GeoGuesser Bench (UC Berkeley Sky Lab, Nov 2026) explicitly leaves training to future work.
- **One public project has done it:** FineEnvs GeoGuesser (code since Sep 2026, no paper found). It trains a 4B VLM with GRPO on Mapillary panoramas with look, zoom and move. The trained agent collapses from 6.7 turns per episode to 1.1. It is not compared with never-move, a fixed budget or a stopping rule.
- **So we do not claim to be first to train such an agent.** What we can claim:
  - a controlled test of *when moving pays*, with forced commit and tuned simple baselines;
  - the finding that learned stopping ties a two-parameter confidence stop (H5);
  - a trained geocell belief, fused over movement, as the agent's interface. Beliefs over locations are not new in themselves (GeoBayes, EAGLE).

A fast, cheap M1 is still worth more than a slow, complete M2.

---

## 2. How the sources fit together

| PDF idea | Matching part of the architecture doc | Status |
|---|---|---|
| 3. Dual-system spatial memory | **A** perception + **B** belief + **C** VLM reading a summary | **Core**: this *is* the architecture |
| 4. Cost-aware action economy (submit / pan-zoom / move) | Step cost, commit bonus, budget sweep | **Core, central**: "knowing when not to move" is the verified failure |
| 1. Information-gain RL | Potential-based shaping | **Core**, but with the expected-score potential `Φ_true` (§4), not entropy |
| 2. Hypothesis splitting / anti-anchoring | Belief top-K as text | **Evaluation lens** (recovery rate); M1 probe, M2 method |
| 5. OSM "last mile" | — | **Follow-up paper** |
| — | **D** expected-score decoder | **Core, cheapest test** |
| — | Duel / self-play | **Dropped** |

### Reward shaping: what actually works

PDF idea 1 proposed `λ·ΔH + γ·Δlog P(g*) − c_step`. Three problems, the third raised by the review:

1. **The terms telescope.** Both are potential differences, so the episode sum is `Φ(final) − Φ(initial)`.
2. **Entropy can be gamed.** `−H(P)` rewards confidence whether or not it is correct.
3. **Entropy ignores geography.** A 50/50 split between two cells 15 km apart has the same entropy as one between Brazil and Australia.

**Adopted signal.** The potential is the ground-truth expected score, measured in GeoGuessr points:
`Φ_true(P_t) = E_{g~P_t}[S(g, g*)]` or `S(decode_D(P_t), g*)`.

- **It can't be gamed.** It only rises if the belief moves toward the truth.
- **It is geometry-aware.**
- **It is the "commit-now value".** `Φ_true(s') − Φ_true(s)` is exactly the marginal score a move bought. So the step cost has a direct meaning: *a move must buy at least `c` points*. This unifies ideas 1 and 4.
- **Where it applies.** It needs g*, so it exists only during training.
- **Entropy is kept only as a logged diagnostic**, never as a reward.

**Which form of `Φ_true`: decide (or ablate) before H4.** Phase 1 changed the trade-off (`experiments/H1_decoder/`, `experiments/H2_fusion/`):

- `S(argmax(P_t), g*)` matches the actual commit decoder (H1 → argmax) and does not depend on the fusion parameters (α, β). But it is **piecewise constant**: the shaping reward is zero until the top-1 cell flips.
- `E_{g~P_t}[S(g, g*)]` is smooth. But it **depends strongly on (α, β)**, and it inherits the distance-space miscalibration of the belief's tails that sank expected-score decoding. H2's rules are underconfident at small t, which would understate the commit-now value early in an episode.
- Default for H4: ablate both. Treat the smooth form as valid only once B is checked for calibration in distance space (predicted vs realised score), not just top-1 ECE.

**When shaping can matter at all.** Suppose `Φ(terminal) := 0`, which is what Ng et al.'s invariance needs. Under trajectory-level GRPO with every rollout in a group starting from the same `s₀`, the shaping then adds the same constant `−Φ(s₀)` to every rollout in the group. Group normalization removes it **exactly**.

So shaping only changes learning when advantages are computed **per turn**:

- **A critic.** Tier-S PPO in M1; HyGAE (arXiv 2607.23605) in M2.
- **Discounting** with γ < 1.
- **Branch-and-compare forks.** PivotRL-style (arXiv 2603.21383): fork the same state `s_t` into commit / look / move branches and compare their returns. This is also the contrastive mechanism idea 4 needs. DriveAgent-R1 (ICLR 2026) is the precedent for mode-contrastive RL.

### Name collisions to watch

- **GeoAgent (CVPR 2026, Jin et al.)**: static-image RL.
- **GeoAgent (EMNLP 2026 *Findings*, arXiv 2608.29483)**: embodied benchmark, evaluation only.
- **Geo-R1 (arXiv 2510.00072)**: cross-view RL.
- **Geo-R (arXiv 2601.00388, AAAI 2026)**: Haversine-reward RL.
- A third "Geo-R1" (arXiv 2509.21976) is about remote sensing. Don't cite it.

---

## 3. Hypotheses and kill criteria

"Gain" means a mean GeoGuessr score difference with a 95% bootstrap CI that excludes 0, across ≥ 3 seeds. The thresholds are placeholders until baseline variance is known. **M1** marks what runs on the laptop / Kaggle.

| ID | Hypothesis | Test | Kill / pivot if… | M |
|---|---|---|---|---|
| **H0a** | **Perceptual headroom**: views elsewhere in the graph carry visual evidence that A can use | Oracle and greedy policies over cached A outputs in E1/E2 | Small *and* H0b small → movement isn't worth learning; write up static + headroom | M1 |
| **H0b** | **Semantic headroom**: moving reveals text or symbols (signs, shields, phone codes, domains) that A misses | 50–100 episodes: OCR + language ID + gazetteer over neighbouring nodes (A2, §4); count how often a useful clue appears within k steps | Rare → the navigation story rests on H0a alone | M1 |
| **H1** | Expected-score decoding beats argmax when the belief is multimodal | Perception only | No gain → drop D | M1 |
| **H2** | Some fusion rule stays calibrated as the number of views grows | Product vs. tempered product vs. **sublinear log-pooling** (§4); ECE and true-cell NLL vs. #views, including correlated views from the same road | All overconfident → feed per-view top-K instead of a fused belief | M1 |
| **H3** | A VLM *uses* the belief summary | Frozen VLM probe, with vs. without belief text, static views | No gain → change the interface (structured tokens, candidate list) | M1 (probe) |
| **H4** | `Φ_true` shaping with per-turn advantages beats terminal-only reward on sample efficiency or final score | Tier-S PPO: terminal-only vs. `Φ_true` shaping vs. branch-compare | No gain → terminal reward + critic only | M1 |
| **H5** | **RL with action costs learns *when* to move.** It beats forced-commit never-move, always-explore and a tuned fixed budget, with a better score-vs-steps Pareto frontier | Tier-S PPO with cost tiers | ≤ best fixed baseline → negative result, simple step cost. Concrete test (fixed after Phase 2): paired CI vs the best frontier-explorer / confidence-stop point at ≤ the same mean steps (§8, Phase 3) | M1 (mechanism), M2 (VLM) |
| **H6** | Conditioning on competing hypotheses improves **recovery** (initial top-1 wrong → final right) | M1: frozen-VLM probe on the deceptive-start split. M2: trained | No recovery gain → analysis only | M1 probe / M2 |
| **H7** | Belief memory degrades less with horizon than raw image history | M1: Tier-S with belief vs. a stacked-embedding history. M2: VLM context | Equal → memory isn't the bottleneck | M1 / M2 |
| **H8** | An offline OSM tool closes the "last mile" | — | — | later |

**Why H0 is real risk, and why it is split.** H0a uses a CLIP-family encoder, and that family is largely blind to small text, road shields, phone area codes and domain extensions. Those are exactly the clues humans move down a road to find. A small H0a alone would be a **false negative** for navigation. Decision rule:

| H0a | H0b | Meaning |
|---|---|---|
| small | small | Navigation dead → static paper |
| small | large | Navigation alive, but the belief must ingest symbolic evidence (A2) |
| large | — | Proceed with the full plan |

---

## 4. System components

- **A. Visual perception.** Frozen **StreetCLIP** encoder (CC-BY-NC-4.0, research only), whose embeddings are cached once. A trained **geocell head** sits on top: a GeoSURGE-style multi-granularity cell-embedding head, or a PIGEON-style head over semantic cells with haversine label smoothing. Training data is a street-level subset of **OSV-5M** (CC-BY-SA 4.0).
  - **Full-FOV gating.** Only full-field-of-view views (fixed FOV, any heading) update the belief. Zoomed crops are out of distribution for A, so they go to A2 instead.
  - GeoCLIP is a fallback encoder. Its repo states no license, so ask the authors before using it.
- **A2. Symbolic evidence channel** (new, from the review). Laptop-cheap and VLM-free:
  - OCR (PaddleOCR or EasyOCR) on views and zoom crops.
  - Script and language ID (e.g. the fastText LID model).
  - A gazetteer match against GeoNames place names, plus regex patterns for phone prefixes, domain suffixes and road-number formats.

  This produces a likelihood over cells `p(text | g)` that B can fuse. In M2 the VLM gets a matching action: emit a soft region filter or candidate coordinates, which then reweight `P_t`. Either way, a clue such as "RUTA 40 – BARILOCHE" *changes the belief*. So it also changes `Φ_true` (the agent is rewarded for finding it) and the decoder D (which stops hedging over the wrong region).
- **B. Belief state.** Log-linear pooling over evidence: `log P_t(g) = (α / t^β) · Σ_i log p(g | v_i) + Σ_j log p(text_j | g) − log Z`.
  - β = 0 is the product rule, which assumes independent views and **collapses** on correlated views from the same road.
  - β = 1 is a pure average, which stops accumulating evidence.
  - β ∈ (0.5, 1) is sublinear accumulation.
  - The optional variant weights each view by its novelty, i.e. its distance from the views already seen.

  α and β are fit on validation data for calibration. Learned attention pooling is a later alternative. The belief exposes top-K regions, `E[score]` for the decoded point (this is the "commit-now value") and entropy (diagnostic only).
- **C. Policy.**
  - **M1:** a Tier-S small network over (belief features, A2 hits, action candidates).
  - **M2:** a Qwen VLM (2–4B first; check which Qwen3-VL sizes are current), LoRA. Input: current view, belief summary and an evidence scratchpad of crops it chose to keep. It never sees the full raw history.
  - **Actions:**
    - Tier 0: `commit(decoder_D)`, which relies on the belief, or `commit(lat, lon)`, which overrides the belief using symbolic evidence.
    - Tier 1: `rotate`, `zoom`, `read_text`.
    - Tier 2: `move`.
- **D. Guess decoder.** `argmax_x E_{g~P}[S(x, g)]` over candidate points.
- **Score (verified).** `S(d) = 5000·exp(−10d / D)`, with D = 14,916.862 km for the world map (decay constant 1491.686 km). Distances are geodesic on WGS-84 (geopy). Declining to guess is never optimal.

---

## 5. Experiment strategy and baselines

**Tier S (small/fast, M1).** Cache A's outputs for every node × heading, plus A2's outputs.

- The policy is an MLP or small transformer trained with PPO (CleanRL or SB3).
- Runs take minutes to hours on the laptop.
- This tier covers H0a/b, H4, H5 and H7 in their *mechanism* form.

**Tier L (VLM).**

- **M1:** frozen inference probes on Kaggle (H3, H6), e.g. Qwen2.5-VL-3B/7B in fp16 or 4-bit on 2× T4, optionally a small API budget.
- **M2:** RL training.

The split is itself a paper asset. Tier S shows that the effect comes from the belief and reward design, not from VLM quirks.

**Fairness rule: a forced-commit wrapper on everything.** GeoGuesser Bench scores timeouts, abstentions and unparseable answers as 0. It gives one final answer prompt at the step limit but **no auto-submit**.

- **Every** policy in our tables, including untrained VLMs and prompting baselines, is wrapped so that a timeout, abstention or invalid output auto-submits decoder D's current guess.
- Without this, an RL agent could look much better just by having learned not to time out.
- We also report raw numbers without the wrapper, to compare with the benchmark.

**Baselines (all wrapped):**

- **Never move**: forced commit from the first view, E0.
- **Look-only**: E1, i.e. GeoGuesser Bench's "no movement" condition.
- Random walk at matched steps.
- **Greedy info-gain planner** (non-learned). The greedy choice uses predicted Δ`E[score]` from the belief alone, not g*.
- Tuned fixed step budget.
- GeoAoT-style prompting (M1 probe if Kaggle time allows).
- Oracle explorer (upper bound, uses g*).

---

## 6. Environments

Three environments, kept cleanly separate as the review asked:

| Env | Actions | GeoGuesser Bench analogue | Use |
|---|---|---|---|
| **E0: Static** | none (one view, forced commit) | — | H1, H2 (single view), H3 |
| **E1: Look-only** | rotate, zoom on one 360° pano | its "No Movement" ablation (look-and-zoom, 40 steps) | H0 (look headroom), H5 tier 1 |
| **E2: Pano graph** | rotate, zoom, move | its main setting | H0, H4, H5, H7 |

**Sources:**

- **E0:** an OSV-5M subset. Ready now.
- **E1/E2 for M1: build our own small graphs from Mapillary.** Mapillary is CC-BY-SA and its API is free with a token. Target a few hundred locations, each a graph of about 20–30 nodes (WanderBench-sized), stored as cached embeddings plus a few full-FOV crops per node.
  - This is the only option that is open-licensed *and* fits laptop storage. 360° coverage is patchy, so filter for 360° sequences and accept some regional bias. Report that bias.
  - **E1 as run in Phase 2 is rotate-only.** Only zoom-1 views are rendered and cached, because A ignores zoom crops (full-FOV gating, §4). That is narrower than GeoGuesser Bench's look-and-zoom ablation, so Phase 2 E1 numbers are not a look-and-zoom baseline. Zoom comes back with A2 crops.
- **GeoGuesser Bench:** the target evaluation env once released (license unknown; contact the authors). Its Competition split is only 42 rounds, so CIs will be wide.
- **WanderBench:** CC BY 4.0 graph metadata, but the imagery is Google Street View pano IDs, so it falls under Google's terms.
- **GeoAgent-EMNLP:** live Google Street View, and possibly no training allowed. Evaluation reference only.

**Rules:**

- No large-scale Google Street View scraping, and no bots on live GeoGuessr.
- Use one env API (`reset(seed) → obs`, `step(a) → obs, r, done, info`) across all tiers.

---

## 7. Evaluation protocol

**Metrics:**

- GeoGuessr score (primary, forced-commit and raw).
- Median km; accuracy at 1 / 25 / 200 / 750 / 2500 km.
- Steps and tokens used; timeout and abstain rate (raw).
- **Recovery** and **refinement** rate.
- Calibration (ECE and true-cell NLL vs. step).
- Score-vs-steps Pareto curves.
- **Clue-discovery rate**: how often the agent reaches an A2-detectable clue.

**Splits:**

- Overall.
- **Recognizability**, defined as A's confidence/correctness at t=0.
- **Deceptive-start**: confident-wrong t=0 predictions.
- **Text-available vs. text-free**, from A2.
- Held-out regions.

**Likely M1 headline** (rewritten 2026-12-22 to match the results): *"Moving helps a street-level geolocation agent, but learning when to stop adds nothing over a simple rule. Walking on beats looking around, and stopping adaptively beats short fixed walks. An RL policy does both, yet on 459 new locations it only ties a confidence stop with two tuned numbers."*

| Clause | Evidence |
|---|---|
| Walking on beats looking around | frontier − look around +284 [+191, +380] (H0a), with 39 steps against 7 |
| Adaptive stopping beats short fixed walks | policy − mix of fixed walks at equal steps +91 [+55, +128] (H5 follow-up) |
| RL only ties the simple rule | policy − best mix of stopping rules at equal steps +2 [−22, +24] (H5 follow-up) |

- **Dropped from the earlier headline:** "mostly semantic" (H0b: readable text adds only about 20 points), the expected-score reward (H4: no gain) and "learns when moving pays" (H5: a tie).
- **Scope:** a small policy over a cached belief, Mapillary imagery, argmax commit. For VLMs there are only the frozen, static probes of Phase 3b: they read the belief but add nothing measurable to it (H3). Nothing here is about trained VLM agents (M2).

---

## 8. Roadmap

### Milestone 1: laptop + Kaggle (target: workshop paper and compute pitch)

**Phase 0: Setup (≈1–2 weeks)**
- ✅ Literature claims verified (§10).
- ✅ Repo skeleton, score function, `Φ_true`, forced-commit wrapper, eval harness, experiment registry, ToyGraphEnv. 27 tests pass (2026-12-02).
- ✅ Mapillary graph builder: works against the live API (tested on 10 diverse locations, 2026-12-02).
- ✅ Email to the GeoGuesser Bench authors: sent 2026-12-02; waiting for a reply.

**Phase 1: Perception, belief, decoder: H1, H2** *(laptop)*
- Cache StreetCLIP embeddings for an OSV-5M subset. A ViT-L/336 in fp16 fits in 6 GB, and it can run overnight, or on Kaggle for larger subsets.
  - ✅ Embeddings cached (2026-12-03): the full test set (210,122 images) plus train zips 00–19 (1,000,000 images), at 61 img/s on 2× T4 with no failures. Produced by `notebooks/kaggle/embed_osv5m.ipynb`.
  - ✅ Baseline **B0**, StreetCLIP 1-NN retrieval: 282 km median, 69.1% country accuracy, 19.8% within 25 km (`experiments/B0_knn_streetclip/`). H1 and the cell head must beat this.
  - ✅ Kaggle output downloaded into `data/osv5m_streetclip/`.
  - **Rule for Phase 1:** split train/validation **by `sequence`**, not by image. Frames from the same sequence are near-duplicates.
- ✅ Geocells, the cell head, fusion variants (β sweep) and decoder D (2026-12-03, laptop GPU; `scripts/phase1/`).
  - ✅ **B1** static baseline: 3,201 semantic geocells, MLP head with haversine label smoothing. Score 3606 vs B0's 3395 on the same queries; 237 km median, 73.0% country. Retrieval still wins at 25 km (B0 19.7% vs 7.6%) (`experiments/B1_cell_head/`).
  - ✅ **H1 dead:** expected-score decoding loses to argmax by 39 points (59 on multimodal beliefs), all seeds. It also loses *in distribution* with cell-level ECE ≈ 0.1 (−347 to −404 at 8 views in H2). The belief is miscalibrated in **distance space**: it predicts +166 for D's pick where D disagrees with argmax, and D actually gets −109. Geographic shift alone does not explain it. Phase 2–3 commit with argmax (`experiments/H1_decoder/`).
  - ✅ **H2 promising, narrower than first reported** (revised after `docs/reviews/Phase0_1_critique.md`: leak-free spatial split, signed gaps, bootstrap CIs). The product rule collapses robustly (NLL ×3, ECE 0.45 at 8 views). Near-averaging (β ≈ 0.95) drifts *underconfident* and is a borderline pass (2 of 3 seeds exceed ΔECE +0.03). **β = 0.75 passes on every seed with CIs** but is underconfident at t = 1. No α/t^β rule fit by NLL is calibrated at both ends. Extra views within 2 km improve argmax score by +214 to +283 (same-sequence). That comes from random static views in an unusually hard geographic slice, so it is weak evidence for H0a, not a headroom estimate (`experiments/H2_fusion/`).
  - **Lesson:** the sequence-held-out validation split is much easier than OSV-5M test (val 4426 vs test 3587). The cells are equal-count and train is 25% US vs test 11%, so confidence depends strongly on local cell density, and that density mix shifts between splits. Fit calibration parameters on in-distribution held-out data, split spatially. For Phase 2, re-fit α and β on Mapillary episodes, and check signed calibration per step, not just pooled NLL.
- Output: static baseline, calibration-vs-views plots, decoder result. ✅
- **Follow-ups (not blocking Phase 2):** PIGEON-style retrieval refinement inside the top cell, for the 25 km gap; a geographically held-out validation split.

**Phase 2: Environment + headroom: H0a, H0b** *(laptop; Kaggle for bulk embedding if needed)*
- Build E1/E2 graphs and cache A and A2 outputs per node × heading.
  - Graph pipeline written (2026-12-08; `scripts/phase2/`, logic in `georl.envs.mapillary_build` / `pano_render`). It has four stages, each resumable: `sample_seeds` → `build_graphs` → `render_views` → `embed_views`.
    - ✅ Seeds: 900 from OSV-5M test locations across 153 countries, capped at 12 per country, ≥ 5 km apart, and ≥ 2 km from every OSV-5M train image (leak guard).
      - **Bias to report:** the 2 km rule skews seeds toward sparsely covered areas.
    - Live smoke test (2026-12-14, 10 seeds) found two problems:
      - **9 of 10 seeds had no 360 pano within 800 m.** Fix: search 3 km around each seed and recentre on the densest pano spot. The OSV-5M leak check now runs on the built graph's nodes (≥ 1 km) rather than the seed.
      - **The one graph built was a clump.** Four drives of the same motorway gave 30 nodes within 39 m, with degree up to 10. Fix: thin to one node per 10 m across *all* sequences, not per sequence.
    - ✅ Compass convention confirmed from the contact sheet: views along an edge's bearing look down the road.
    - Second smoke test (seeds 0010–0019): 1 of 10 ok. The 3 km search works (0010 found 1,386 panos), so the empty seeds are real: **about 10% of OSV-5M seeds have 360 coverage within 3 km.** The one ok graph was a single straight road.
    - Response (option A; option B was seeding from Mapillary's coverage tiles):
      - 4,000 seeds from 201 countries, interleaved by country (seed cap 40).
      - At most 8 ok locations per country in `build_graphs`.
      - Recentring prefers spots where several drives meet, i.e. junctions.
      - The first run is archived in `data/mapillary/_archive/`.
    - **Bias to report:** yield is uneven by country (360 contributors cluster).
    - **Bulk build v1** (2026-12-16; 10 m spacing, ≤ 30 nodes): 284 ok in 95 countries.
      - 39 of those countries have only 1 location. By region: Europe 116, Asia 65, Americas 56, Africa and Middle East 40, Oceania 7.
      - All graphs are ≥ 1.02 km from any OSV-5M train image.
      - **Too small to say much about movement:** each graph covers about 300 m of road, and 187 of 284 have no junction (median 1 drive).
    - **v2 defaults:** 20 m spacing, ≤ 60 nodes (about 1.2 km of road), 30 m links (must exceed the spacing, or crossing roads disconnect).
      - `--rebuild` archives v1 and re-attempts only the 661 seeds whose search found any pano.
      - The 3 km search now shrinks on HTTP 5xx too. It had failed on 60 busy European seeds.
    - **Bulk build v2 (2026-12-16):** 300 ok in 95 countries (stopped at `--target-ok 300`); rejected 87 train_leak, 114 too_small, 43 no_panos.
      - Nodes median 36 (37 graphs hit the 60 cap); edge median 22.6 m; extent median 333 m (p10–p90 268–506 m).
      - All graphs connected; hop diameter median 31 (p10–p90 24–43), so a 40-step budget can cross most graphs once.
      - **Junctions still scarce:** 131 of 300 have ≥ 1 (v1: 97), 102 have ≥ 3, 48 have ≥ 10. 169 have none, 122 of them a single drive. This is the structure of 360° coverage (one contributor driving one road), not a build setting.
      - Captures skew recent: 145 of 300 latest-captured in 2025–2026.
      - All ≥ 1.0 km from train (median 2.6 km); leak rejects had median 0.16 km.
    - **Render v2:** 300 locations × 8 headings, 93k views, 3.3 GB. 4 locations had whole drives with no thumbnail of any size (Mapillary lists them as 360° but serves nothing).
      - `render_views.py` now trims a graph to its largest connected set of rendered nodes, or marks it `render_failed` under 25 nodes. 2582 trimmed 38 → 32 nodes; 0213, 1173, 2610 dropped. Backfill with `build_graphs.py --target-ok 300`.
    - **Embed v2:** 297 locations, 92,864 views, StreetCLIP fp16 768-d, 147 MB. Every shard matches its zip's view list; all finite and unit-norm. Same-node views have cosine 0.93 vs 0.76 for random pairs.
    - Optional: backfill 3 locations to reach 300 (`build_graphs.py --target-ok 300`, render, embed).
    - **Duplicate dropped:** 0589 and 3576 (Morocco) recentred onto the same spot and shared 28 panos; 3576 is marked `overlap`. `build_graphs.py` now rejects any graph with a node < 1 km from an accepted location (`--min-loc-sep-km`). **296 locations remain, in 94 countries** (130 with a junction, 166 single-road). The "95 countries" above counts the 300 built before render failures and the duplicate were dropped.
    - **Cell log-probs cached:** `cache_cell_logp.py` runs a Phase 1 head (seed 0, its fitted temperature) over all 92,640 views → `data/mapillary/cell_logp/s0.npy` (fp16, 593 MB, memory-mapped). Swapping heads means re-running this, not re-embedding.
    - **Envs built:** `georl/envs/mapillary_env.py`: `MapillaryWorld` (loads once, shared) and `PanoGraphEnv`, with `make_e1` (rotate, zoom) and `make_e2` (also move). 8 headings at 45°; truth = start node; after a move the camera faces the travel direction; illegal moves/zooms cost a step. `reset_to(loc, node, heading)` for matched evaluation sweeps. `LookAround` baseline added.
    - **Smoke check (not a result):** budget 40, argmax decoder, 3 random starts × 296 locations, episode-level CIs (too narrow: starts within a location are correlated).

      | Policy | All | Single-road | Junction |
      |---|---|---|---|
      | Never move | 2576 | 2463 | 2720 |
      | Look around 8 headings (E1) | 2973 | 2868 | 3108 |
      | Random walk 8 steps (E2) | 2991 | 2930 | 3069 |
      | Random walk 39 steps (E2) | 3061 | 2986 | 3156 |

      Looking around adds ~400 points over the first view; random movement adds ≤ ~90 more, within noise. Single-view scores sit well below OSV-5M test (3596).
    - **Baseline study / H0a done (2026-12-16): promising.** `scripts/phase2/baseline_study.py`, `experiments/H0a_headroom/`. Budget 40, 148 eval locations × 5 starts, 3 head seeds, cluster CIs over locations:
      - Never move 2436 → look around 2869 → frontier explorer (1 heading per node, 39 steps) 3153 → oracle E2 3669.
      - Movement headroom (oracle E2 − E1) +436 [+339, +538]. ~~A luck-only null control gives +66.~~ **Revised after review (2026-12-17):** that null sat in the flat part of the score curve. A surrogate-truth null in the real regime puts the oracle's luck at +288 [+222, +354]. That leaves a luck-corrected headroom of +149 [+96, +205], and the oracle E2, minus its luck, does not beat the frontier explorer (−48 [−146, +52]). Oracle E2 is a loose ceiling, not a learnable target.
      - Confidence stop (τ = 4500) matches the frontier explorer with 25 steps instead of 39 (paired −5 [−26, +17]): the "when to stop" baseline H5 must beat. It saves steps at equal score; against a matched fixed budget its score difference is within noise at every τ (checked after review).
      - Walking ahead beats turning around at every budget; junction graphs gain more, single roads still gain.
      - **Heading matters (post hoc):** views along the road (graph edge bearing) beat roadside views by +361 [+288, +440] per view. A frontier explorer facing the roadside after each move loses 224 points and no longer beats look-around significantly. Pooling only road-axis views (3157) matches the frontier explorer. The capture compass is not a usable road axis.
    - **α/β re-fit on Mapillary (2026-12-16):** `scripts/phase2/fit_fusion.py`, `experiments/H2_fusion/results_mapillary.md`. β = 0.9, α = 0.36 on all 3 heads and both look / walk sequences; self-assessed score close to realised from t = 1 to 24, slightly underconfident (−4 to −150 points; CIs include 0 except one point). The Phase 1 values (0.45, 0.75) over-predict by +831 [+636, +1030] at t = 24. The fit uses the nearest cell as truth; dropping cross-country cases keeps β = 0.9 and raises α to 0.36–0.39 (CIs and caveat added after review).
      - **But the calibrated belief is a worse stopping signal:** confidence stop needs 22 steps for 3106 points vs 12.7 with the Phase 1 values, and falls significantly below a matched fixed budget at several τ (e.g. 8.7 steps vs k = 16: −153 [−244, −60]). Calibration ≠ stopping value.
      - Use (0.36, 0.90) for anything that reads probabilities (smooth Φ_true for H4, belief summaries). Keep the Phase 1-parameter confidence stop as the H5 baseline to beat. `baseline_study.py --fusion {mapillary,phase1}` switches.
    - **H0b done (2026-12-17): inconclusive, at the edge of small.** `scripts/phase2/ocr_panos.py`, `scripts/phase2/h0b_study.py`, `src/georl/symbolic/`, `experiments/H0b_semantic/`. EasyOCR (12 script families) on original panos; clues → country sets; parameters frozen on 30 calibration locations, verdict on 100 eval locations × 5 starts × 3 seeds.
      - Clues on top of every view within 10 hops (a reach-ball ceiling of ~164 views, not a budget-40 agent): +23 [+3, +51]; correcting clue within 10 hops when A's country is wrong: 6.2% [2.4, 11.0].
      - Text is rare in reach (any clue within 10 hops: 16% of starts). A precision oracle gives the same gain, so recall, not precision, is the limit; that holds at the soft ε = 0.2 (with a hard country filter the frozen clues lose 70 points).
      - The gain is concentrated: 8 of 100 locations have any; 3 give 87% of it.
      - For the actual budget-40 frontier agent (its own trajectories), text inside the views it took adds +19 [+2, +47]; the whole pano at every visited node, +44 [+11, +89]. Same conclusion.
      - Gate (§3): H0a promising → full plan proceeds. A2 is not required for the M1 belief; keep it optional and revisit with a better reader or text-dense locations.
    - Next: Tier-S PPO (H4/H5) against the H0a baselines.
- ~~Never-move, look-only, random, greedy and oracle policies~~ (done, see H0a), ~~plus the OCR clue study~~ (done, see H0b).
- **Gate:** apply the decision table in §3.

**Phase 3: Tier-S RL: H4, H5, H7** *(laptop)*
- PPO: terminal-only vs. `Φ_true` shaping vs. branch-compare forks; cost tiers; belief vs. stacked-history memory.
- Output: a Pareto plot against every wrapped baseline.
- Scripts written (2026-12-21; `scripts/phase3/`, logic in `georl.tier_s`). A batched GPU simulator reproduces the logged Phase 2 baselines exactly. The full suite is 45 distinct runs of about 70 s. Criteria: `experiments/{H4_shaping,H5_when_to_move,H7_memory}/`.
- ✅ **Run and evaluated once (2026-12-21).**
  - **H4 dead:** no arm beats terminal-only on score − cost (Φ expected +28 [−6, +61], branch −27 [−63, +8]).
  - **H5 passes the registered test but is fragile:** 2990 points in 4.4 steps, +100 [+23, +180] over the reference. A fixed 4–5-step walk, missing from the baseline grid, cuts that to +55 [−11, +121] (post hoc). From about 9 steps up PPO only matches the baselines, and it never beats frontier k = 39.
  - **H7 dead by criterion, weakly tested:** +69 [−4, +144]; policies stopped long before the longest budgets.
  - **The evaluation half is now used.** Follow-up claims need new locations, and baselines at k = 2–6.
- ✅ **H5 follow-up (2026-12-21): H5 is negative.** 459 new locations, scored once, rule fixed first (`experiments/H5_followup/`).
  - The unchanged H5 policy (3029 points, 4.0 steps) ties the best simple rule at equal steps: +2 [−22, +24]. That rule is a **confidence stop with a minimum of 2 steps**.
  - It beats short fixed walks (+91 [+55, +128]), so stopping adaptively helps; learning it does not add anything.
  - Retraining on 256 locations instead of 108 changed nothing (+3 [−23, +29]). The lead on junction graphs is not confirmed (+29 [−10, +70]).
  - **From here on:** the minimum-step confidence stop is the baseline to beat, also for M2. Splits are frozen in `experiments/splits.json`; the `test` split is used too.
- ✅ **Photographer check (2026-12-22):** OSV-5M shares photographers between train and test (arXiv 2611.38924). H0a and H5 hold for seen and unseen photographers alike (`experiments/photographer_split/`).
  - B1 scores 453 [182, 693] points lower on unseen photographers at matched places, and is more overconfident there (+6 points matched, +22 raw). Quote OSV-5M levels with that caveat and with photographer-clustered CIs (±77, not ±16).
- **Fixed before any PPO run (2026-12-17, from the Phase 2 review; `docs/reviews/Phase2_critique_response.md`):**
  - **What to expect.** Phase 2 shows no headroom above the frontier explorer once the oracle's luck is removed: the luck-corrected oracle E2 − frontier is −48 [−146, +52]. The confidence stop already matches fixed budgets with fewer steps. So H5 may well win on *steps at equal score* rather than on score. A negative score result is plausible and will be reported as such. Paired CIs at matched budgets are about ±40–60 points wide, so smaller effects cannot be resolved with 148 eval locations.
  - **Observation (Tier-S):** the calibrated self-assessed score E[S] (α 0.36, β 0.90) **plus** raw belief diagnostics: views seen, top-1 probability, top-1 − top-2 margin, entropy, and the Phase 1-parameter E[S] (α 0.45, β 0.75), which ranks episodes better for stopping. The β = 0.9 belief alone saturates as a stopping signal (H2 follow-up). `Φ_true` (H4) stays on the calibrated belief.
  - **H5 criterion, made concrete.** Baseline Pareto set = scan-1 frontier explorer at k ∈ {8, 16, 24, 32, 39} ∪ Phase 1-parameter confidence stop at τ ∈ {1500, …, 4500} (full grid in `experiments/H0a_headroom/results.md`). For a policy with mean steps n̄, the reference is the baseline point with the highest score among those using ≤ n̄ mean steps.
    - **Pass:** the paired score difference has CI lower bound > 0 (cluster bootstrap over the 148 eval locations, 3 head seeds, the same 5 starts).
    - **Steps-only win:** CI includes 0 and the policy uses fewer mean steps than the cheapest baseline point it matches. Report it as such; it does not pass H5 on score.
    - Always also report the difference vs frontier k = 39 and vs look-around. Report oracle E2 (3669) only as a loose ceiling, never as the gap to close.
  - **Diagnostics:** log the heading relative to the road axis (graph edge bearing, `georl.envs.mapillary_env.road_angle_deg`) of every view a policy takes. Report the share of road-axis (0°) and roadside (90°) views next to `frontier_s1` (mostly road-axis), the side-facing ablation, and the road-axis ceiling (3157). Any gain over the frontier explorer has to be shown not to come only from road-axis headings it already uses.
  - **Starts and splits:** tune on the calibration half only. Evaluate once on the eval half, with the baseline study's starts, so that paired contrasts against the logged baselines are valid.

**Phase 3b: Frozen VLM probes: H3, H6** *(Kaggle, about 10–20 GPU-h total)*
- A Qwen-VL 3B/7B static probe with vs. without the belief summary.
- A hypothesis-conditioned prompt on the deceptive-start split.
- ✅ **Done (2026-12-26).** 34,510 answers, about 13 h on 2× T4.
  - **H3 promising (narrow):** the 4B reads the belief (+572 [+492, +652] over the photo alone) but does not beat the no-VLM decoder (+35 [−23, +94]). The 9B agrees. It also follows a *wrong* belief about 40% of the time.
  - **H6 inconclusive:** asking for evidence for and against each hypothesis recovers more wrong starts (+4.6 pp [+2.2, +7.0]) but breaks right ones (−198 points [−263, −138]).
  - **The 4-view decoder, with no VLM, beats every prompt on wrong starts** (31.1% right, against 21.5% for the best prompt).
  - **For M2:** keep `commit(D)` as the default; show the list of candidates, without the for-and-against instruction; refresh the belief text after every view. The VLM has to earn its place by adding to the belief (Phase 5's belief-update action), not by guessing coordinates. The decoder is the baseline to beat.
- **Setup.** Rules were fixed before any VLM output was seen: `experiments/H3_belief_text/`, `experiments/H6_hypotheses/`. How to run: `README.md`, "Phase 3b".
  - **Models:** Qwen3.5-4B (primary; the size M2 starts with, and the model FineEnvs trained), Qwen3.5-9B on a third of the episodes (secondary).
  - **H3** adds two controls to with / without the belief: another location's belief (does the model read it?) and the no-VLM decoder (does the model add anything?).
  - **H6** compares the hypothesis prompt with a control that has the same information and token limit, on 1,274 deceptive cases, plus as many confident-right cases to catch harm.
  - The bundle sent to Kaggle holds no true locations. Prompts may change only on the `dev` block (validation locations).
- **Optional (not started):** a static-image GRPO pilot on a 2–3B model with QLoRA on 2× T4. This only shows the M2 pipeline runs; it is not a result.

**M1 deliverables:**

- A public repo with the env builder, cached-feature pipeline and baselines.
- A 4–8-page workshop paper.
- A one-page compute pitch for M2: hypotheses, the M1 evidence and an estimate of GPU-hours.

### Milestone 2: needs external compute

- **Phase 4:** static VLM SFT → GRPO with a distance reward, with and without the belief (H3 trained).
- **Phase 5:** multi-turn VLM navigation RL with the recipe that survived M1:
  - per-turn advantages (HyGAE-style or branch-compare);
  - `Φ_true` shaping;
  - the belief-update action (A2 in the VLM);
  - `commit(D)` vs. `commit(lat, lon)`.
- **Phase 6:** H6 as a method, H8 OSM last-mile, 7B scale-up, GeoGuesser Bench evaluation.

**Where to ask for compute:**

- Faculty at your institution.
- The GeoGuesser Bench or WanderBench groups, as collaborators who have the environment and a reason to want a trained agent.
- Academic cloud credit programs and national research compute programs. Check which are open at that time.

---

## 9. Ablation table

| # | Configuration | Question | M |
|---|---|---|---|
| 1 | Perception only: argmax vs. decoder D | Static strength; does hedging help? | M1 |
| 2 | Fusion: product vs. tempered vs. sublinear (β) | Which rule stays calibrated over views? | M1 |
| 3 | Belief with vs. without A2 symbolic evidence | Does symbolic evidence fix the CLIP blind spot? | M1 |
| 4 | Tier-S: terminal-only vs. `Φ_true` vs. branch-compare | Does shaping help once advantages are per turn? | M1 |
| 5 | Tier-S: cost tiers vs. fixed budgets vs. never-move / look-only | Does RL learn *when* to move (Pareto)? | M1 |
| 6 | Tier-S: belief memory vs. stacked history | Does belief memory avoid horizon degradation? | M1 |
| 7 | Greedy info-gain planner vs. RL | Is RL needed at all? | M1 |
| 8 | Frozen VLM ± belief summary; ± hypothesis prompt | Does a VLM use the belief? Does it recover more? | M1 probe |
| 9 | VLM SFT vs. GRPO (static) | Does RL beat SFT here? | M2 |
| 10 | VLM navigation RL: terminal vs. `Φ_true`; `commit(D)` vs. `commit(lat, lon)` | Does the M1 recipe transfer to a VLM? | M2 |
| 11 | Belief memory vs. raw image history in VLM context, budgets 2–20 | Horizon degradation with a real VLM | M2 |

---

## 10. Verified claims (checked 2026-12-02)

✅ confirmed · ⚠️ confirmed with a correction · ❓ open

### GeoGuesser Bench ([arXiv 2611.02698](https://arxiv.org/html/2611.02698); UC Berkeley, Nov 2026)

| Claim | Status | What the paper says |
|---|---|---|
| Opus 4.8 4,352 vs. human champions 4,770 | ✅ | 4352.4 ± 128 (207 km) vs. 4770.3 (70.2 km); Competition split = 42 World Cup rounds |
| Best agent averages ≤ 3.1 moves | ⚠️ | "the four best … average at most 3.1 move_* calls", the top four models, not Opus alone |
| Weak agents score zero 39–46% of the time | ⚠️ | 45.7% / 38.6%, **pooled over all models**; ≈ 20% hit the 40-step limit, 15–19% abstain |
| Navigational reasoning causes 60–80% of failures | ⚠️ | GeoGuesser Bench's finding (FM2 60.1–80.2%), not GeoAgent's |
| Static VLMs nearly as good without movement | ⚠️ | Their "No Movement" is **look-and-zoom only, 40 steps** (E1-like, *not* single-view). It raises scores for 9/13 models (Competition), e.g. Opus 4646 vs. 4352, and step-limit endings drop 19.1% → 4.5%, so part of the gain is fewer zero-scored timeouts |
| Scoring of failures | ✅ | Step limit, error, unparseable answer or "I do not know" → 0; one final answer prompt at the limit, no auto-submit |
| Planner–Worker–Compressor | ✅ | Their own system; the Compressor cuts planner tokens about 60% with mixed accuracy effect |
| Score `5000·exp(−10d/D)` | ✅ | D = 14,916.862 km (world) |
| Usable for training | ⚠️ | Offline, and the abstract says it supports training, with RL left to future work; **not released yet, license unknown** |

### GeoAgent-EMNLP ([arXiv 2608.29483](https://arxiv.org/html/2608.29483v1))

| Claim | Status | What the paper says |
|---|---|---|
| Venue | ⚠️ | EMNLP 2026 **Findings** |
| Refinement, not recovery | ✅ | Qualitative; median initial distance 847 km (success) vs. 2,341 km (fail), β = −0.43, p < 0.001 |
| More steps degrade accuracy | ✅ | Unlimited budget worse for 5/6 models; plateau after about action 5 |
| Knowledge vs. exploration rank models differently | ⚠️ | Not tested as a ranking; it notes that static skill "does not directly translate" |
| Environment | — | Live Google Street View, 1,200 locations / 100 cities, 8 steps, no zoom; evaluation only |

### Other papers cited in the PDF

| Paper | Status | Notes |
|---|---|---|
| Geo-R (AAAI '26, [2601.00388](https://arxiv.org/html/2601.00388)) | ✅ | Haversine coordinate reward |
| Geo-R1 ([2510.00072](https://arxiv.org/html/2510.00072v1)) | ⚠️ | Cross-view geospatial RL, not street-view geolocation |
| GeoVista ([2511.15705](https://arxiv.org/abs/2511.15705), ICML '26) | ✅ | 7B, zoom + web search, SFT → CasPO, hierarchical reward |
| REVERSE ([2605.26861](https://arxiv.org/html/2605.26861v1)) | ⚠️ | 4B, process rewards; "rivals >10× larger models" not confirmed |
| GeoPAVE (EMNLP '26, [2608.29880](https://arxiv.org/pdf/2608.29880)) | ⚠️ | Support / refute / refine using web search; "veto" is the PDF's word |
| DriveAgent-R1 (ICLR '26, [2507.20879](https://arxiv.org/abs/2507.20879v2)) | ⚠️ | FCM-RL in v1 → Cascaded RL / MP-GRPO in the ICLR version |
| AdaptVision (CVPR '26, [2512.03794](https://arxiv.org/abs/2512.03794)) | ✅ | Coarse-to-fine crop tool, DTPO |
| Vision tool-use RL analysis (ICML '26, [2602.01334](https://arxiv.org/abs/2602.01334)) | ✅ | "Intrinsic learning dominates"; tool RL mainly reduces tool-induced harm |

### Newly found, relevant

| Paper | Why it matters |
|---|---|
| **WanderBench / GeoAoT** ([2603.10463](https://arxiv.org/html/2603.10463v1)) | Closest prior *paper*: navigable graphs plus an acting agent, **training-free**; o3 goes from 318.8 to 180.3 km |
| SpotAgent ([2602.09463](https://arxiv.org/html/2602.09463v3)) | GRPO geolocation, single image |
| Thinking with Map ([2601.05432](https://arxiv.org/html/2601.05432)) | Multi-turn map agent; related to idea 5 |
| HyGAE ([2607.23605](https://arxiv.org/pdf/2607.23605)) | Turn-level advantage for VLM agent RL (VIRL street view) |
| VAGEN ([2510.16907](https://arxiv.org/pdf/2510.16907)) | Multi-turn VLM agent RL framework |
| PivotRL ([2603.21383](https://arxiv.org/abs/2603.21383)) | Branching rollouts from intermediate states |

### Added 2026-12-22 (details and reading depth in `docs/Literature_update_2026-12-22.md`)

| Work | Why it matters |
|---|---|
| **FineEnvs GeoGuesser** ([repo](https://github.com/adithya-s-k/FineEnvs/tree/main/03-geoguesser), no paper found) | **Closest existing work:** RL on a moving GeoGuessr agent; it learned to stop looking |
| ActiveGeo ([2609.19662](https://arxiv.org/abs/2609.19662)) | GRPO with a gain-minus-cost reward for choosing drone views and stopping; no confidence-stop baseline |
| GeoBayes (AAAI '26, [paper](https://ojs.aaai.org/index.php/AAAI/article/view/37855)) | Bayesian updates over candidate locations; one static image, training-free |
| EAGLE ([2611.25866](https://arxiv.org/abs/2611.25866)) | Belief grid + PPO for aerial target search |
| ERGeoBench ([2605.31251](https://arxiv.org/abs/2605.31251)) | Look-around benchmark on street-view panoramas (our E1); evaluation only |

### Still open ❓

- GeoGuesser Bench release and license.
- The GeoAgent-EMNLP datasheet's "no training" clause.
- GeoCLIP license.
- Whether CC-BY-SA terms reach trained weights.
- ~~Current Qwen-VL small-model lineup.~~ Qwen3.5 comes in 0.8B, 2B, 4B and 9B, all with vision, Apache 2.0 (checked 2026-12-23).
- Kaggle quota details.
- **Concurrent work:** repeat the search monthly (last: 2026-12-22). Include GitHub and Hugging Face, not only papers.

---

## 11. AI review of the first plan: evaluation and changes

| # | Review point | Verdict | What changed |
|---|---|---|---|
| 1 | GeoGuesser Bench's "No Movement" is look-and-zoom, not static; add a forced-commit wrapper | **Accepted, verified** in the paper (caption: "move_* tools removed, look-and-zoom only, 40 steps"; failures score 0, no auto-submit) | E0/E1/E2 split cleanly (§6); wrapper applied to all baselines and RL, raw numbers also reported (§5); §1 and §10 wording fixed |
| 2 | CLIP blindness to text → false negative on H0 | **Accepted** | H0 split into H0a / H0b with a decision table (§3). The semantic study uses a VLM-free OCR + LID + gazetteer pipeline (A2), not an API, so it runs on the laptop |
| 3 | One-way belief bottleneck; zoom crops are OOD for A | **Accepted, extended** | Full-FOV gating; zoom crops feed **A2**, not A. A2 adds symbolic likelihoods into B even in M1 (no VLM needed); the VLM belief-update action and `commit(D)` vs. `commit(lat, lon)` come in M2 (§4) |
| 4 | Replace `−H(P)` with ground-truth expected-score potential | **Accepted, refined** | `Φ_true` adopted, entropy kept as a diagnostic only. Added the observation that same-start GRPO groups cancel potential shaping *exactly*, so per-turn advantages are required, not optional (§2) |
| 5 | Product rule collapses on correlated views | **Accepted** | Sublinear log-pooling `α/t^β` plus optional novelty weighting in B; H2 measures calibration vs. #views on same-road views (§3, §4) |
| 6 | Compress solo scope; Phases 1–3 + VLM probe as Milestone 1 | **Accepted**; matches the compute constraint | Roadmap restructured into M1 (laptop + Kaggle) / M2 (external compute) (§0, §8); every hypothesis and ablation tagged by milestone |

**Points not fully adopted:** the review suggests an "API-backed VLM probe". M1 defaults to open Qwen-VL on Kaggle (free, reproducible) and keeps a small frontier-API budget optional, mainly so H3/H6 can also be shown on a strong model.

---

## 12. Repo layout

```
README.md  PLAN.md  pyproject.toml  uv.lock
src/georl/
  geo.py, splits.py      # distances; the frozen location splits
  envs/                  # E1 look-only, E2 pano graph, Mapillary graph builder, toy world, forced-commit wrapper
  perception/            # encoder caching, geocells, cell head, belief fusion (β pooling), calibration
  symbolic/              # A2: OCR → clues (script, phone, domain, place names) → p(text|g)
  decoders/              # argmax, expected-score
  policies/              # never-move, look-around, random walk, frontier explorer, confidence stop, oracle
  rewards/               # score fn, Φ_true
  tier_s/                # batched simulator, small policy, PPO
  vlm/                   # frozen VLM probe: prompts, answer parsing, Kaggle runner
  eval/                  # episode harness, metrics, bootstrap CIs
scripts/phase{1,2,3,3b}/ # one script per stage or study
scripts/m2/              # GPU-hour estimate for M2
experiments/<H-id>/      # README (hypothesis + kill criterion, written first), results.md
notebooks/kaggle/        # self-contained notebooks for Kaggle runs (embedding, VLM probes)
docs/                    # literature update, H5 follow-up plan, M2 compute estimate
docs/reviews/            # reviews of Phases 0–2 and the responses to them
tests/                   # pytest suite
data/, runs/             # gitignored caches and run outputs
```

**Conventions:**

- Hypothesis and kill criterion written before running.
- ≥ 3 seeds; bootstrap CIs.
- Each experiment ends with a one-line verdict: **promising / inconclusive / dead**.
- **Laptop discipline:**
  - fp16 everywhere;
  - batch sizes sized for 6 GB;
  - cache to disk, never recompute embeddings;
  - Kaggle notebooks checkpoint every hour, given the session cap.

---

## 13. Open decisions

1. **Mapillary vs. waiting for GeoGuesser Bench** for E1/E2 in M1. Recommended: build Mapillary graphs now and treat GeoGuesser Bench as a later evaluation target.
2. **Frontier-API budget for the M1 probes** (optional; none is assumed).
3. **Venue and timing** for the M1 workshop paper. Pick the next embodied-AI, agents or geospatial workshop deadline that is about 3 months out.
4. **Who to pitch for M2 compute** and when. Recommended: after the Phase 2 gate passes, since that result is the strongest argument.
