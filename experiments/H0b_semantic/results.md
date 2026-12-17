# H0b results (eval split)

100 locations x 5 starts x 3 head seeds. Frozen parameters (tuned on calibration): `{'tau_conf': 0.3, 'tau_script': 0.8, 'script_margin': 0.0, 'eps': 0.2, 'gazetteer': False, 'min_script_chars': 2}`.

## Score with clues (mean over episodes, 95% cluster-bootstrap CI over locations)

| reach d (hops) | views(d) | views+clues(d) | G_sem(d) | start8 | start8+clues(d) | clue gain at start8 |
|---|---|---|---|---|---|---|
| 0 | 2858 | 2863 | +5 [-0, +13] | 2858 | 2863 | +5 [-0, +13] |
| 1 | 2920 | 2926 | +6 [+0, +15] | 2858 | 2862 | +4 [-2, +13] |
| 2 | 2954 | 2963 | +9 [-0, +23] | 2858 | 2870 | +12 [-1, +32] |
| 5 | 2996 | 3013 | +18 [+2, +40] | 2858 | 2874 | +17 [-5, +48] |
| 10 | 3010 | 3033 | +23 [+3, +51] | 2858 | 2884 | +26 [+1, +59] |
| 20 | 3058 | 3091 | +33 [+7, +70] | 2858 | 2910 | +53 [+13, +104] |
| all | 3036 | 3071 | +34 [+6, +73] | 2858 | 2908 | +51 [+12, +102] |

## Clue presence within reach

`correcting | A wrong`: among starts where A's start-node country is wrong, a clue names the true country and excludes A's. `misleading`: some clue excludes the true country.

| d | any clue | correct clue | decisive correct (<=3 countries) | correcting given A wrong | misleading |
|---|---|---|---|---|---|
| 0 | 2.0% [0.6, 3.6] | 1.6% [0.4, 3.0] | 0.8% [0.0, 1.8] | 1.1% [0.2, 2.3] | 0.6% [0.0, 1.6] |
| 1 | 3.8% [1.8, 6.2] | 3.0% [1.2, 5.0] | 1.0% [0.0, 2.4] | 1.6% [0.3, 3.3] | 1.0% [0.0, 2.4] |
| 2 | 6.6% [3.6, 10.4] | 4.4% [1.8, 7.4] | 1.6% [0.0, 3.6] | 2.5% [0.4, 5.2] | 3.2% [1.2, 5.6] |
| 5 | 11.4% [6.6, 16.8] | 7.4% [3.4, 12.0] | 2.2% [0.2, 4.8] | 4.8% [1.5, 9.2] | 8.0% [4.2, 12.4] |
| 10 | 16.2% [10.0, 23.2] | 8.8% [4.4, 14.0] | 2.6% [0.6, 5.2] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| 20 | 20.8% [13.4, 29.0] | 12.6% [6.8, 19.2] | 4.8% [1.2, 9.4] | 9.6% [4.1, 16.4] | 17.0% [10.2, 24.6] |
| all | 23.0% [15.0, 32.0] | 14.0% [8.0, 21.0] | 6.0% [2.0, 11.0] | 11.1% [4.9, 18.5] | 19.0% [12.0, 27.0] |

A's start-node country is wrong in 67.4% of episodes.

## Clue precision by kind (distinct clues per location)

| kind | clues | names true country | median countries named |
|---|---|---|---|
| script | 31 | 26% | 7 |
| letters | 14 | 21% | 2 |
| country | 3 | 67% | 1 |
| word | 2 | 100% | 1 |
| phone | 1 | 100% | 1 |

Pano resolution: median original width 5760 px; 8% of nodes below 4096 px; 2 nodes failed to download.

## Pre-registered verdict

At d = 10: G_sem = +23 [+3, +51]; R = 6.2% [2.4, 11.0] -> **INCONCLUSIVE** (large: G_sem CI low > +100 or R CI low > 20%; small: G_sem CI high < +50 and R CI high < 10%).
