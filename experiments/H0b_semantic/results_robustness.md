# H0b robustness (eval split, exploratory)

Not part of the pre-registered test. Added after the AI review (`docs/reviews/Phase2_critique.md`, point 3). `views(d)` is a **reach-ball ceiling**: all 8 headings of every node within d hops, pooled. It is not a budget-40 agent. Frozen parameters: `{'tau_conf': 0.3, 'tau_script': 0.8, 'script_margin': 0.0, 'eps': 0.2, 'gazetteer': False, 'min_script_chars': 2}`.

## 1. Where G_sem(10) comes from

8 of 100 locations have a non-zero G_sem(10) (6 positive, 2 negative); the other 92 contribute exactly 0. The top 3 give 87% of the summed gain (2013 of 2316). At this sample size the G_sem CI mostly describes these few locations.

| loc | country | G_sem(10), mean over starts × seeds | views(10) → views+clues(10) | clues within 10 hops of any start |
|---|---|---|---|---|
| 2973 | CN | +932 | 3645 → 4576 | script:HAN, script:TELUGU |
| 1823 | PA | +631 | 3061 → 3691 | country:panama |
| 0509 | LY | +451 | 684 → 1134 | letters:umlaut, script:ARABIC |
| 2562 | VN | +243 | 3398 → 3642 | letters:d_stroke, letters:vietnamese, script:CYRILLIC, script:THAI, word:vietnamese |
| 0692 | LB | +156 | 4247 → 4403 | script:ARABIC |
| 0924 | PS | +126 | 4533 → 4659 | script:ARABIC, script:TELUGU |
| 1892 | BD | -56 | 4653 → 4597 | country:nippon, letters:vietnamese, script:BENGALI, script:CYRILLIC, script:HAN, script:KANNADA |
| 0107 | RS | -167 | 4229 → 4062 | script:CYRILLIC |

## 2. Clue strength ε

ε is the likelihood a clue gives to cells outside its countries; 1e-4 is close to a hard country filter.

| clues | ε | G_sem(10) | start8 gain(10) | correcting given A wrong (10) | misleading (10) |
|---|---|---|---|---|---|
| frozen | 0.2 | +23 [+3, +51] | +26 [+1, +59] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| frozen | 0.05 | +23 [+2, +51] | +30 [+1, +68] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| frozen | 0.01 | +23 [+2, +51] | -16 [-67, +36] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| frozen | 0.0001 | -70 [-147, -2] | -105 [-216, -12] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| precision oracle | 0.2 | +24 [+3, +52] | +27 [+2, +61] | 6.2% [2.4, 11.0] | 0.0% [0.0, 0.0] |
| precision oracle | 0.05 | +24 [+3, +52] | +33 [+4, +71] | 6.2% [2.4, 11.0] | 0.0% [0.0, 0.0] |
| precision oracle | 0.01 | +24 [+3, +52] | +33 [+4, +71] | 6.2% [2.4, 11.0] | 0.0% [0.0, 0.0] |
| precision oracle | 0.0001 | +24 [+3, +52] | +33 [+4, +71] | 6.2% [2.4, 11.0] | 0.0% [0.0, 0.0] |

## 3. Settings tied with the frozen one on calibration

6 settings tie on every calibration criterion (G_sem to the point, misleading, correcting); the frozen one won by grid order. Each re-scored on eval:

| tau_conf | tau_script | script_margin | eps | gazetteer | min_script_chars | G_sem(10) | start8 gain(10) | correcting given A wrong (10) | misleading (10) |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 0.8 | 0 | 0.2 | False | 2 | +23 [+3, +51] | +26 [+1, +59] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| 0.3 | 0.8 | 0.3 | 0.2 | False | 2 | +24 [+3, +52] | +28 [+3, +61] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| 0.5 | 0.8 | 0 | 0.2 | False | 2 | +23 [+3, +51] | +26 [+1, +59] | 6.2% [2.4, 11.0] | 11.0% [5.8, 17.2] |
| 0.5 | 0.8 | 0.3 | 0.2 | False | 2 | +24 [+3, +52] | +28 [+3, +61] | 6.2% [2.4, 11.0] | 11.0% [5.8, 17.2] |
| 0.7 | 0.8 | 0 | 0.2 | False | 2 | +22 [+2, +50] | +25 [+0, +58] | 5.9% [2.3, 10.4] | 10.6% [5.6, 16.4] |
| 0.7 | 0.8 | 0.3 | 0.2 | False | 2 | +23 [+3, +51] | +27 [+2, +60] | 5.9% [2.3, 10.4] | 10.6% [5.6, 16.4] |

## 4. Calibration vs evaluation locations

| split | locations | unsupported-script countries | countries with no geocell | start8 | views(10) | A's start country wrong |
|---|---|---|---|---|---|---|
| calib | 30 | 2 (GR 1, IL 1) | 0 | 3077 | 3343 | 62% |
| eval | 100 | 11 (GE 2, GR 5, IL 1, KH 3) | 2 (AW 1, PF 1) | 2858 | 3010 | 67% |

No clue can raise the true country's cells for a location whose country has no geocell; the nearest-cell truth still scores, but country-level evidence cannot help there.
