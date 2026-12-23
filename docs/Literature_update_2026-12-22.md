# Literature update (2026-12-22)

The last check was 2026-12-02 (`PLAN.md` §10). This one covers what has appeared since, and what that check missed.

**How deeply each source was read:** **[F]** = the relevant sections and tables of the full text; **[A]** = abstract only. Check an [A] entry before citing any detail from it.

## Bottom line

1. **The novelty claim in PLAN §1 needed narrowing** (now done). I still found no *paper* that trains a navigating street-level geolocation agent with RL. But a public project, **FineEnvs GeoGuesser**, has done it since September 2026: GRPO on a 4B VLM, in a Mapillary environment with look, zoom and move. The last check missed it.
2. **That agent learned to stop looking.** It went from 6.7 turns per episode to 1.1. Several papers report the same collapse in other visual-agent tasks. This is the failure this project is about, now shown at VLM scale.
3. **Our H5 result fills a gap.** The two papers closest to H5, which train an agent to stop by weighing quality against cost (ActiveGeo and EvoSearch), do not report a tuned confidence stop as a baseline. H5 does, and finds a tie. CLOSER does test a threshold, but for verifying a detected object (§3).
4. **OSV-5M has a leak that affects our perception numbers.** Test photographers also appear in training. Separating them drops StreetCLIP nearest-neighbour retrieval (our B0 method) from 69.6% to 42.4% country accuracy. Our own data has the same overlap (§2).
5. **"Belief over locations" is no longer new by itself.** GeoBayes, EAGLE and BEEP each use one. What remains ours is a trained geocell belief, fused over movement at street level, and used for reward, memory and stopping.

**Nothing published since 2 December scoops the project.** The two findings that matter most (1 and 4) both predate the last check.

---

## 1. FineEnvs GeoGuesser: the closest existing work [F]

[Repo](https://github.com/adithya-s-k/FineEnvs/tree/main/03-geoguesser) · first commit 2026-09-08 · no paper found · read: README, LEARNINGS, DESIGN, REPRODUCE

| | FineEnvs | This project |
|---|---|---|
| Imagery | Mapillary 360°, 86,366 panoramas | Mapillary 360°, 755 locations in the frozen splits |
| Actions | look, zoom, **move**, pin, guess (plus map helpers) | rotate, zoom, move, commit |
| Policy | Qwen3.5-4B + LoRA, multi-turn GRPO, 4× A100 | small PPO policy over a cached belief, laptop |
| Movement cost | yes (0.05 of a 0–1 reward per move, in DESIGN.md) | yes (20 points of 5,000 for the H5 policy) |
| Timeouts | score 0 | forced commit for every policy |
| Simple baselines | **none** (no never-move, fixed-budget or stop-rule arm) | full set |

**Result.** On 200 held-out tasks, their score rises from 0.4825 to 0.6445 (paired gain +0.162 ± 0.014) and median error falls from 1,226 to 662 km.

| | Before RL | After RL |
|---|---|---|
| Turns per episode | 6.7 | **1.1** |
| Episodes with no guess | 29.5% | 0.5% |

The authors say plainly that this is not the agent they set out to build. The run with the highest action cost collapsed hardest. Run 3, at a fifth of that cost, kept 2.4 turns but gained less (+0.072); it also differed in batch accumulation, so cost is not isolated.

**What it means for us**

- **Cite it and reword the claim.** Suggested: *"No published paper trains a navigating street-level geolocation agent with RL. The one public attempt we know of collapses to a single look."*
- **It supports the forced-commit rule.** Part of its gain is simply no longer failing to answer. The authors do not say how much, and there is no forced-commit arm to separate it.
- **It shows what M2 has to beat.** An M2 agent must beat never-move and the minimum-step confidence stop, not just its own untrained base.
- **It could save M2 work.** The environment, task splits, imagery and two trained adapters are public. The repo is Apache-2.0 and the imagery CC BY-SA 4.0. Its environment has not been tested here.

---

## 2. Photographer leakage in OSV-5M [F]

**[Where or Who? Photographer Leakage Flips Visual Geolocation Rankings](https://arxiv.org/abs/2611.38924)** (2026-11-28, missed)

OSV-5M separates train and test by distance (1 km) and by sequence, but not by photographer: 98.24% of test images come from someone who is also in training. The authors re-split by photographer, with a size-matched random control. On 126,972 test images, country accuracy falls:

| Method | Control | Photographer-disjoint | Change |
|---|---|---|---|
| PLONK (generative) | 73.17% | 46.55% | −26.6 |
| **StreetCLIP nearest neighbour (our B0 method)** | 69.58% | 42.38% | **−27.2** |
| QuadTree classifier (frozen backbone; the closest to our B1) | 59.25% | 20.25% | **−39.0** |

Reduced coverage explains little of it: in cells that still have training images, the drops are 24.8 to 36.2 points.

**The same overlap in our data** (measured for this document from the cached metadata):

| Our data | Overlap with the photographers of our 1M training images |
|---|---|
| OSV-5M test images | **96.9%** |
| Mapillary `eval` locations (148) | 44.6% have at least one such node |
| Mapillary `test` locations (459) | 41.0% have at least one such node |

`eval` and `test` also share 71 photographers with each other.

**What is and isn't at risk** (now tested; see the update below)

- **At risk: absolute numbers.** B0 and B1 on OSV-5M are above what they score on unseen photographers.
- **At risk: calibration.** B1 is far more overconfident on unseen photographers. That may affect the H2 fits and anything that thresholds confidence, including the H5 baseline.
- **At risk: CI width.** Locations by the same photographer are not independent, and we bootstrap over locations. The paper bootstraps over photographers.
- **Probably safer: paired contrasts** such as H4 and H5, since both arms see the same locations. This still needs checking, because leakage could change how much extra views help.
- **Not the explanation for low Mapillary scores.** Single-view scores there (about 2,440–2,580) are far below OSV-5M test (about 3,600), but that holds for familiar photographers too.

**Update, same day: the split has been run** (`experiments/photographer_split/`). Matched on place, B1 scores 453 [182, 693] points lower on unseen photographers and B0 558 [244, 861] lower. **H0a and H5 hold in both groups**, and clustering by photographer barely moves their CIs. The OSV-5M CIs become about five times wider.

**Still recommended:** report OSV-5M numbers with the unseen-photographer score and photographer-clustered CIs. The authors' [disjoint splits](https://huggingface.co/datasets/TrustAIRLab/WoW-PD) would allow a clean B1 retrain, limited to the images we have cached.

---

## 3. RL agents that stop looking, and learned stopping

### The collapse is a known pattern

| Paper | Finding |
|---|---|
| [Diversity Over Frequency](https://arxiv.org/abs/2606.00096) (ICML 2026) [F] | Names it **"tool-use collapse"**: accuracy rises to 59.2% while tool use falls to about 2%. Rewarding tool calls keeps them but barely helps. Entropy regularisation works best |
| [PyVision-RL](https://arxiv.org/abs/2602.20739) (Feb 2026) [F] | Calls it "interaction collapse". Adds 0.1 reward per tool call when the answer is right |
| [ACT3D](https://arxiv.org/abs/2610.21783) (Oct 2026) [F] | RL from scratch stays near **one interaction per episode** early on, reaching 2.0 later. Starting from supervised trajectories, it grows from 2.7 to 8.7 |
| [Demystifying Thinking With Images](https://arxiv.org/abs/2612.12272) (**new**, 8 Dec) [A] | Zooming helps mainly when the input lacks resolution. Models mostly zoom on questions they already get right |

With the crop-and-zoom analysis already in PLAN (2602.01334), these are the related work for "RL learns not to look".

### Learned stopping, and what it is compared with

| Paper | What it does | Stopping baselines |
|---|---|---|
| [ActiveGeo / ActiveMoPT](https://arxiv.org/abs/2609.19662) (Sep 2026) [F] | **Closest in method to H5.** A drone picks viewpoints and when to stop, using GRPO with a gain-minus-cost reward. 0.414 mIoU at 1.45 views, against 0.400 for 4 fixed views | Fixed and random view counts only. No confidence stop |
| [EvoSearch](https://arxiv.org/abs/2611.32214) (Nov 2026) [F] | Satellite search. Learns to stop by finishing several branches from the same state and comparing quality and cost | Fixed scan orders and task-adapted VLMs. I saw no confidence-stop baseline |
| [CLOSER](https://arxiv.org/abs/2610.28476) (Oct 2026) [F] | A verifier with an explicit "uncertain" output, for object search | **Does test a confidence threshold.** Under domain shift the threshold's deferral rate falls from 81% to 47%; theirs falls from 85% to 79% |
| [Rethinking Active Perception with Passive VLMs](https://arxiv.org/abs/2612.03306) (**new**, 2 Dec) [F] | Compares ways of choosing views. A frozen VLM with a plain prompt scores 69.9, a **trained view selector 63.9, random views 64.3** | Includes a calibrated-stop method (60.2) |
| [BEEP](https://arxiv.org/abs/2612.14252) (**new**, 9 Dec) [F] | A frozen VLM reads a predicted belief and uses its uncertainty to decide where to look and when to stop | Compared with other agents, not with a trained policy |

**What it means for us**

- **H5's negative result is useful to report.** ActiveGeo beats fixed budgets, as our policy does (+91 [+55, +128]). Our data shows that such a win can disappear against a two-parameter confidence stop.
- **ActiveGeo repeats the cost cliff.** Raising its view cost from 0.01 to 0.1 cut it to exactly 1.0 view. Together with FineEnvs, that argues for sweeping the cost in M2 rather than picking one value.
- **CLOSER suggests where learning might still win.** Thresholds broke under distribution shift. Our `test` split has new locations but was built the same way. Held-out regions would be a harder and more interesting test; the tie already holds for unseen photographers (`experiments/photographer_split/`).

### Training recipes worth borrowing for M2

- [OPO](https://arxiv.org/abs/2611.04943) (NeurIPS 2026) [F]: branches only at *uncertain* look actions, then compares siblings. A cheaper form of our branch-and-compare arm.
- [TAR](https://arxiv.org/abs/2611.40947) (Nov 2026) [F]: charges only for calls that did not support the answer. Search falls about 20% with accuracy within 0.5%. Flat cost penalties did worse.
- [CARTER](https://arxiv.org/abs/2612.16930) (**new**, 10 Dec) [F]: a linear probe predicts whether a tool is needed at all.
- [When Fine-Grained Credit Assignment Helps and Hurts](https://arxiv.org/abs/2610.35497) (Oct 2026) [A]: process rewards help most on episodes of 60+ turns, much less on shorter ones. **Consistent with H4 being dead** on our short episodes.

---

## 4. Beliefs over locations

| Paper | Belief | How ours differs |
|---|---|---|
| [GeoBayes](https://ojs.aaai.org/index.php/AAAI/article/view/37855) (AAAI 2026, missed) [A] | An MLLM scores hypotheses and updates their probabilities clue by clue. Aimed at **confirmation bias** | One static image, no training, no movement; probabilities come from the MLLM |
| [EAGLE](https://arxiv.org/abs/2611.25866) (Nov 2026, missed) [F] | A grid belief with uncertainty, and PPO with an uncertainty-reduction reward | Aerial search for a given target on a 5×5 grid, not "where on Earth am I?" |
| [BEEP](https://arxiv.org/abs/2612.14252) (**new**) [F] | A belief over objects in a room, read by a frozen VLM | Indoor 3D. **The best precedent for H3** |
| [GeoVerdict](https://arxiv.org/abs/2612.26261) (**new**, 16 Dec) [F] | A graph of arguments for and against each candidate. Backtracking from early wrong choices matters in its ablation | One static image, no training. Relevant to **H6** |

**A cheap improvement to H3.** [Do Embodied VLMs Actually Use Their Scene-Graph Memory?](https://arxiv.org/abs/2611.02056) [A] gives the model *another episode's* memory and counts how many answers change. The same swap with our belief text would show whether the VLM reads it, which an accuracy difference alone cannot.

---

## 5. Perception: how far behind is our encoder?

Standard OSV-5M test, so **all of these numbers include the leak in §2**:

| Method | Score | Country |
|---|---|---|
| B0, StreetCLIP nearest neighbour, 1M images (ours) | 3395 | 69.1% |
| **B1, frozen StreetCLIP + cell head, 1M images (ours)** | **3596** | **72.8%** |
| [HierLoc](https://arxiv.org/abs/2601.23064) (ICLR 2026), **also frozen StreetCLIP** [F] | 3862 | 80.3% |
| HierLoc, DINOv3 [F] | 3963 | 82.9% |
| [Pinpoint](https://arxiv.org/abs/2606.04133) (NeurIPS 2026), retrieval + reranking [F] | 4114 | **84.8%** |
| [DIG](https://arxiv.org/abs/2611.13180) (Nov 2026), diffusion, best variant [F] | **4129** | 83.5% |

- **HierLoc is the useful comparison.** It gets about 270 points more from the same frozen encoder, with about five times our training images. So a better head and more data could help without touching the encoder.
- **A free add-on to try:** [Know Where Photos Don't](https://arxiv.org/abs/2612.17307) (**new**, 10 Dec) [F] re-scores candidates by matching the photo to GeoNames place descriptions with CLIP. It needs no training, and it helped most in sparsely photographed areas. It could act as a prior on the belief. Its gain on top of StreetCLIP is untested.
- **A caution on frozen encoders:** [What Does CLIP Learn for Regional Geolocalization?](https://arxiv.org/abs/2608.21761) [A] finds frozen CLIP stuck near 39% within one metro area, against 76–82% once the encoder is adapted. That fits our weak 25 km accuracy.

---

## 6. Also relevant

**Benchmarks**

- [ERGeoBench](https://arxiv.org/abs/2605.31251) (May 2026, missed) [F]: 2,207 street-view panoramas in single-view, full-panorama and look-around (yaw, pitch, zoom) settings. **This is our E1**, so cite it beside GeoGuesser Bench. Nothing is trained, and there is no movement.
- [SIGNPOST-Bench](https://arxiv.org/abs/2608.04244) (Aug 2026) [A]: misleading sign text raises median error from 282 to 1,347 km. Relevant if A2 returns.
- [UrbanGround](https://arxiv.org/abs/2608.27456) (Aug 2026) [A] and [CityLoop](https://arxiv.org/abs/2612.09755) (**new**, 6 Dec) [A]: city navigation with a known destination. Different task, same long-horizon failures.

**Other RL on static-image geolocation:** [GeoSACRL](https://arxiv.org/abs/2612.16780) (**new**, 10 Dec) [A], [HoloGeo](https://arxiv.org/abs/2607.15255) [A] and [Geo-ADAPT](https://arxiv.org/abs/2603.13628) [A], which learns how long to reason depending on how locatable the image is.

**RL for embodied navigation at scale:** [WorldWalker](https://arxiv.org/abs/2612.30215) (**new**, 18 Dec) [A] trains a 122B model with SFT then closed-loop RL, taking success from 42.7% to 83.4%. The recipe works when the goal is explicit.

**A hobby project to watch:** [aehsan275/geoguessr](https://github.com/aehsan275/geoguessr) [pull request text only] trains a GRPO *zoom* policy. It scores 4,295.0 against 4,292.0 without zooming, on 5,000 images, with no CI given.

---

## 7. Status of the papers already in PLAN

- **No paper listed in PLAN §10 has a new arXiv version since 2 December.**
- **GeoGuesser Bench:** still v1. I found no code or data release.
- **Geo-R1 (2510.00072):** now titled *Unlocking Zero-Shot Geospatial Reasoning via Indirect Rewards*, ICML 2026. Update the citation.
- **HyGAE (2607.23605):** accepted at ECCV 2026. Its full title is *Hybrid Advantage Estimation with Unified Critic for VLM Agentic Reinforcement Learning*.

---

## 8. Suggested actions

| Priority | Action | Affects | Cost |
|---|---|---|---|
| 1 | ✅ Done: reword the novelty claim; add FineEnvs, GeoBayes, EAGLE, ActiveGeo and ERGeoBench to PLAN | PLAN §1, §10 | writing |
| 2 | ✅ Done: split B1, H0a and H5 by seen / unseen photographer; cluster CIs by photographer | every headline number | `experiments/photographer_split/` |
| 3 | Present H5 as *learned stopping against a tuned stop rule*, set against the collapse papers | the M1 paper | writing |
| 4 | Add the belief-swap control to the H3 probe | H3 | small addition to a planned run |
| 5 | Test stopping rules on held-out regions (the H5 tie already holds for unseen photographers) | H5 follow-up | needs a fresh test set |
| 6 | For M2: start from supervised trajectories, sweep the step cost, keep entropy up, always report never-move | M2 design | planning |
| 7 | Try the GeoNames text prior and a HierLoc-style head | B1 | laptop |

---

## 9. How the search was done, and its limits

- **arXiv API:** 17 date-bounded keyword queries returning several hundred papers, screened by title, then abstract. Image geolocation was covered from December 2025; adjacent RL topics mostly from June to September 2026.
- **Web and GitHub search**, plus a cross-check against the [Awesome Worldwide Image Geolocalization](https://github.com/Jia-py/Awesome-Worldwide-Image-Geolocalization) list (last updated August 2026).
- **Not covered:**
  - Citation tracking. Semantic Scholar refused the requests (rate limit).
  - OpenReview submissions, which were only reached through web search.
  - Adjacent RL work from before June 2026, which is only partly covered.
- "I found no paper" means exactly that. Most of these are preprints, and their results are the authors' own.
- **Overlap figures in §2** came from a one-off script over `meta_train.parquet`, `meta_test.parquet`, the `ids_train_*` files, the Mapillary graphs and `experiments/splits.json`. No existing project files were changed for the literature search.
- **Next check:** late January 2027, in line with PLAN's monthly rule.
