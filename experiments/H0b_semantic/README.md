# H0b: Semantic headroom from moving

- **Status:** done 2026-12-17 (pre-registered before any evaluation-split OCR; parameters frozen in runs/phase2/h0b/params.json)
- **Verdict:** **inconclusive, at the edge of small.** G_sem(10) = +23 [+3, +51]; R = 6.2% [2.4, 11.0]. Both upper bounds miss the "small" thresholds (50, 10%) by about one point. The CI excludes 0, but the gain comes from a few locations: 8 of 100 have any non-zero G_sem(10), and 3 of them give 87% of it (`results_robustness.md`).
- **Milestone:** M1
- **Compute:** laptop (EasyOCR on the RTX A1000; ~2 s per pano node)

## Hypothesis
Moving reveals text and symbols (signs, scripts, phone codes, domains, place names) that the visual channel A (StreetCLIP + Phase 1 cell head) misses, so a VLM-free symbolic channel (A2) adds score beyond what pooling every reachable view already gives.

H0a was **promising** (visual movement headroom about +400), so by PLAN §3 navigation proceeds either way. H0b decides whether the M1 belief must ingest symbolic evidence (A2) or can rest on A alone.

## Kill criterion (written before running the evaluation split)
At reach **d = 10 graph hops** from the start (reachable within the 40-step budget, with turns), on the **evaluation split**, 95% CI by cluster bootstrap over locations, pooled over 3 head seeds:

- **G_sem** = score(views ≤ 10 hops + clues ≤ 10 hops) − score(views ≤ 10 hops). Views are all 8 headings of every node in reach, fused with the Mapillary-fit α, β. This is the gain from text *on top of* an agent that has already seen everything visual in reach.
- **R** = P(a correcting clue lies within 10 hops | A's country at the start node is wrong). A correcting clue names the true country and excludes A's top country.

*Clarification (2026-12-17, after the external review; the criterion itself is unchanged):* "reachable within the 40-step budget" holds for any **one** node at 10 hops, not for the whole ball. `views(10)` pools every node within 10 hops (median 21 nodes, mean 163.7 views, max 58 nodes). That is about 4× what a budget-40 agent sees. Read `views(d)` as an **omniscient reach-ball ceiling**, not as an agent.

Verdict:
- **Large** if the G_sem CI lower bound is > +100 **or** the R CI lower bound is > 20%.
- **Small** if the G_sem CI upper bound is < +50 **and** the R CI upper bound is < 10%.
- **Inconclusive** otherwise.

This measures what *this pipeline* can read. EasyOCR misses whole scripts (see Setup), so a small result is a lower bound on semantic headroom, not proof that there is none. The audit below estimates how far the pipeline falls short.

## Setup
- **Locations:** the H0a calibration / evaluation split (same permutation). Calibration: the first 30 calibration locations. Evaluation: the first 100 evaluation locations (PLAN asks for 50–100). Same 5 starts per location as H0a.
- **Images:** original Mapillary panos (2,880–10,560 px wide), capped at 5,760 px (16 px/deg), band +45° to −30° elevation, OCR'd in wrapping tiles at native resolution. The rendered 384 px views are too small to read (4.3 px/deg).
- **OCR:** one EasyOCR text detector (CRAFT) and 12 recognisers: Latin (39 languages), Cyrillic, Arabic, Devanagari, Bengali, Thai, Simplified and Traditional Chinese, Japanese, Korean, Telugu, Kannada. Per box, the most confident read wins, with a Latin preference for Latin text and a homoglyph guard against Latin text read as Cyrillic.
  - Not covered: Greek, Hebrew, Georgian, Armenian, Khmer, Lao, Sinhala, Myanmar and Ethiopic scripts. Tamil's model fails to load in EasyOCR 1.7.2. Of the 296 locations, 21 are in GR, IL, GE, KH, LA, LK or BT; there only Latin text can be read.
- **Clues** (`georl.symbolic`), each mapping to a country set:
  - Non-Latin script (at least 2 letters).
  - `+CC` calling code.
  - ccTLD domain (vanity TLDs excluded).
  - Country names (endonyms).
  - Orthography-specific Latin letters (ł, ő, ř, ș, ñ, ø, Vietnamese vowels, ...).
  - About 150 street-sign words by language.
  - Gazetteer place names: 76k city / region names from OSV-5M **train** metadata, at least 5 letters, in at most 5 countries, with a stoplist of common words and brands.
- **Fusion:** `log P(g) += Σ_clues log p(clue | g)`, where p is 1 inside the clue's countries and ε outside, each distinct clue counted once. The argmax decoder is the same as in H0a.
- **Tuned on calibration only, then frozen** (`runs/phase2/h0b/params.json`): OCR confidence threshold, the confidence and margin a non-Latin read needs, ε, and whether the gazetteer is used. The stoplist may also be extended from the calibration audit. The objective is calibration G_sem at d = 10.
- **Audit:** contact sheets of the crops behind accepted clues (`h0b_study.py --audit`), checked by eye, to estimate precision.

## How to reproduce
```
uv run --extra embed --extra ocr python scripts/phase2/ocr_panos.py --split calib --n 30
uv run --extra embed python scripts/phase2/h0b_study.py --tune
uv run --extra embed --extra ocr python scripts/phase2/ocr_panos.py --split eval --n 100
uv run --extra embed python scripts/phase2/h0b_study.py --eval
```

## Results
See `results.md` (evaluation, the verdict), `results_diagnostic.md` (exploratory: OCR precision), `results_budget_matched.md` (exploratory, after the review: clue gain along the frontier agent's real trajectories; `h0b_study.py --budget-matched`), `results_robustness.md` (exploratory, after the review: concentration, ε sweep, tied settings, split composition; `h0b_study.py --diag-robustness`) and `results_calib.md` (calibration, not for the verdict).

Evaluation split: 100 locations × 5 starts × 3 head seeds; 3,883 panos read, 2 failed to download.

- **G_sem(10) = +23 [+3, +51]** on top of the reach-ball ceiling views(10) = 3010. Over the whole graph it is +34 [+6, +73].
- **Budget-matched, for the actual agent** (`results_budget_matched.md`, exploratory, added after the review). Along the H0a frontier explorer's own 39-step trajectories (visual score 3151), text inside the views it took adds **+19 [+2, +47]**. Text anywhere in the pano of every node it visited adds +44 [+11, +89], an optimistic bound since it includes headings the agent never looked at. Both agree with the reach-ball G_sem(10): a small, reliable gain driven by a few locations (8 of 100 non-zero; 2973 CN +1156).
- **The gain is concentrated.** 92 of 100 eval locations have G_sem(10) exactly 0. Three give 87% of the summed gain: 2973 CN +932, 1823 PA +631, 0509 LY +451. Two lose: 1892 BD −56, and 0107 RS −167. In Serbia a *correct* Cyrillic clue (13 countries, Russia among them) moves the argmax away from a closer Balkan cell. At n = 100 the CI mostly describes these few locations.
- **Clues are rare within reach.** Any clue within 10 hops: 16% of starts; one naming the true country: 8.8%; a decisive one (≤ 3 countries): 2.6%.
- **R = 6.2% [2.4, 11.0]**, with A's start country wrong in 67% of starts.
- **Clues add more for an agent that hasn't moved much:** on the start node's 8 views, clues within 20 hops add +53 [+13, +104]. Pooling more views already recovers much of what the text says.
- **Precision is poor but not what limits the gain.** Script clues name the true country only 26% of the time (31 clues); hallucinated Cyrillic, Telugu and Kannada on non-matching signs make up most errors. But the exploratory precision oracle, which keeps only clues that name the true country, gives +24 [+3, +52], the same as the frozen clues. With ε = 0.2 a wrong clue rarely overturns the visual belief. Dropping script clues instead loses most of the gain (+10). **The limit is recall: most starts have no readable text in reach.**
  - *Qualification (`results_robustness.md`):* that holds at the frozen ε = 0.2, which keeps wrong clues soft. With a stricter ε the frozen clues *hurt*: −70 [−147, −2] at ε = 1e-4, close to a hard country filter. The precision oracle stays at +24 [+3, +52] for every ε. So recall caps the gain, and the soft ε is what keeps poor precision from costing score. A reader with better precision could trust its clues more, but would still gain at most what recall allows.
  - The result does not depend on how the calibration tie was broken. The 6 settings that tied on every calibration criterion give G_sem(10) +22 to +24 and R 5.9–6.2% on eval. The (0.7, 0.3) setting has the fewest misleading clues (10.6% vs 12.6%).

**Split composition (`results_robustness.md` §4).** Calibration (30 locations) is easier than eval: start8 3077 vs 2858, A's start country wrong in 62% vs 67%. It also has fewer locations in countries whose script EasyOCR cannot read: 2 (GR, IL) vs 11 (GR 5, KH 3, GE 2, IL 1). Two eval locations (AW, PF) are in countries with no Phase 1 geocell, so no country clue can help there. Over all 296 locations there are four such countries: AW, KY, PF, PW.

**Interpretation for the decision table (PLAN §3).** H0a is promising, so navigation proceeds regardless. H0b says this OCR pipeline adds about +20–35 points and corrects few wrong countries; that is not enough to make A2 a required part of the M1 belief. A2 stays an optional channel: worth revisiting with a better reader (Greek, Hebrew, Georgian, Tamil and other unsupported scripts; a stronger detector) or in text-dense urban sets, where calibration showed most of the clues.


## Notes / surprises
- **views(d) pools roadside views at full weight.** Roadside views score ~360 points worse than road-axis views (`../H0a_headroom/results_heading.md`). That is part of why views(10) = 3010 sits below the H0a frontier explorer (3153), which sees mostly road-axis views from fewer nodes.
- Many locations are rural or forest roads with no text at all. In the first calibration location (a forest boardwalk in Sweden), detection found 0 boxes in 25 nodes. That is the dataset, not a detector failure: a positive control in Korea read "부천 / Bucheon" and "김포 / Gimpo".
- Original resolution varies by camera. Some panos are only 1,440 px wide (4 px/deg), where nothing is readable.
- **Calibration audit, done before the evaluation OCR.** Of 63 clue crops checked by eye, 44 were right (about 70%). Chinese, Arabic and Vietnamese signs read well. The errors, and the fixes frozen before evaluation:
  - Short Vietnamese words read as Thai or Cyrillic. Fix: the minimum number of script letters became a tuned parameter (2 or 3).
  - Vietnamese stacked accents read as Latvian, macron or eth letters. Fix: those letter groups need at least 2 such letters, and a read with Vietnamese letters drops letter groups that exclude Vietnam.
  - Shop names that are also gazetteer places ("Paris" on a salon in Vietnam, "Volcano Tours", "Price"). Fix: stoplist extended.
  - Greek signs come out as Latin text, as expected, since EasyOCR has no Greek model.
- **Tie-break (added after tuning, before evaluation).** Many parameter settings tied on calibration G_sem (+32). The rule became: G_sem rounded to the point, then fewest misleading clues, then most correcting clues. Frozen: `tau_conf=0.3, tau_script=0.8, script_margin=0, eps=0.2, gazetteer=off, min_script_chars=2`. With the gazetteer on, G_sem was equal but there were more misleading clues.
- **Calibration preview (not the verdict):** 30 locations. G_sem(10) = +32 [+0, +82]; R = 14% [1, 30]; a clue lies within 10 hops for 23% of starts; A's start country is wrong in 62% of starts. That is inconclusive under the rule, and CIs at this sample size are wide.
