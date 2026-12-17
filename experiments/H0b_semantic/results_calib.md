# H0b results (calib split)

30 locations x 5 starts x 3 head seeds. Frozen parameters (tuned on calibration): `{'tau_conf': 0.3, 'tau_script': 0.8, 'script_margin': 0.0, 'eps': 0.2, 'gazetteer': False, 'min_script_chars': 2}`.

## Score with clues (mean over episodes, 95% cluster-bootstrap CI over locations)

| reach d (hops) | views(d) | views+clues(d) | G_sem(d) | start8 | start8+clues(d) | clue gain at start8 |
|---|---|---|---|---|---|---|
| 0 | 3077 | 3086 | +9 [+0, +25] | 3077 | 3086 | +9 [+0, +25] |
| 1 | 3131 | 3160 | +29 [+0, +66] | 3077 | 3097 | +20 [+0, +48] |
| 2 | 3173 | 3197 | +24 [+3, +53] | 3077 | 3097 | +20 [-0, +49] |
| 5 | 3268 | 3283 | +14 [-0, +38] | 3077 | 3090 | +13 [-15, +44] |
| 10 | 3343 | 3375 | +32 [+0, +82] | 3077 | 3144 | +67 [+1, +156] |
| 20 | 3336 | 3378 | +42 [-14, +139] | 3077 | 3157 | +80 [+4, +189] |
| all | 3332 | 3374 | +42 [-14, +139] | 3077 | 3157 | +80 [+4, +189] |

## Clue presence within reach

`correcting | A wrong`: among starts where A's start-node country is wrong, a clue names the true country and excludes A's. `misleading`: some clue excludes the true country.

| d | any clue | correct clue | decisive correct (<=3 countries) | correcting given A wrong | misleading |
|---|---|---|---|---|---|
| 0 | 3.3% [0.0, 8.0] | 3.3% [0.0, 8.0] | 0.7% [0.0, 2.0] | 1.1% [0.0, 3.5] | 0.7% [0.0, 2.0] |
| 1 | 6.0% [1.3, 12.7] | 5.3% [0.7, 12.0] | 1.3% [0.0, 3.3] | 1.4% [0.0, 4.0] | 1.3% [0.0, 3.3] |
| 2 | 8.0% [2.0, 16.0] | 7.3% [1.3, 16.0] | 2.0% [0.0, 5.3] | 3.2% [0.0, 8.1] | 2.0% [0.0, 4.7] |
| 5 | 14.7% [5.3, 26.7] | 14.0% [4.7, 26.0] | 4.0% [0.0, 10.7] | 5.8% [0.4, 12.7] | 5.3% [0.7, 11.3] |
| 10 | 23.3% [10.0, 38.7] | 21.3% [8.7, 36.7] | 6.7% [0.0, 16.7] | 14.4% [1.2, 30.0] | 10.7% [2.7, 20.7] |
| 20 | 26.7% [13.3, 43.3] | 23.3% [10.0, 40.0] | 6.7% [0.0, 16.7] | 15.5% [1.2, 32.0] | 14.7% [3.3, 28.0] |
| all | 26.7% [13.3, 43.3] | 23.3% [10.0, 40.0] | 6.7% [0.0, 16.7] | 15.5% [1.2, 32.0] | 16.7% [3.3, 30.0] |

A's start-node country is wrong in 61.6% of episodes.

## Clue precision by kind (distinct clues per location)

| kind | clues | names true country | median countries named |
|---|---|---|---|
| script | 12 | 42% | 7 |
| letters | 6 | 83% | 4 |
| word | 2 | 100% | 1 |

Pano resolution: median original width 5760 px; 6% of nodes below 4096 px; 0 nodes failed to download.

## Pre-registered verdict

At d = 10: G_sem = +32 [+0, +82]; R = 14.4% [1.2, 30.0] -> **INCONCLUSIVE** (large: G_sem CI low > +100 or R CI low > 20%; small: G_sem CI high < +50 and R CI high < 10%).
