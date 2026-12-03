# B1 results (written by `scripts/phase1/eval_static.py`)

OSV-5M test, 210,122 images. Score CIs: cluster bootstrap over sequences. Accuracies in %.

## Full test set

| Model | Score [95% CI] | Median km | @1 | @25 | @200 | @750 | @2500 | Country % |
|---|---|---|---|---|---|---|---|---|
| B1 s0 argmax | 3596 [3580, 3612] | 237 | 0.0 | 7.4 | 45.8 | 74.6 | 88.9 | 72.8 |
| B1 s0 expected-score | 3557 [3541, 3573] | 249 | 0.0 | 5.7 | 44.3 | 73.9 | 88.6 | 71.5 |
| B1 s1 argmax | 3594 [3578, 3611] | 236 | 0.0 | 7.4 | 45.9 | 74.4 | 88.7 | 73.0 |
| B1 s1 expected-score | 3555 [3539, 3571] | 249 | 0.0 | 5.8 | 44.3 | 73.8 | 88.4 | 71.6 |
| B1 s2 argmax | 3598 [3583, 3615] | 237 | 0.0 | 7.4 | 45.8 | 74.7 | 88.9 | 73.0 |
| B1 s2 expected-score | 3559 [3543, 3575] | 249 | 0.0 | 5.7 | 44.3 | 73.9 | 88.6 | 71.6 |

## Like-for-like with B0 (B0's 20k query draw, `rng(0)`)

| Model | Score [95% CI] | Median km | @1 | @25 | @200 | @750 | @2500 | Country % |
|---|---|---|---|---|---|---|---|---|
| B0 1-NN (recomputed) | 3395 [3367, 3423] | 280 | 0.0 | 19.7 | 44.9 | 67.0 | 84.8 | 69.1 |
| B1 s0 argmax | 3606 [3581, 3632] | 237 | 0.0 | 7.6 | 46.2 | 74.7 | 89.2 | 73.0 |
| B1 s0 expected-score | 3575 [3549, 3599] | 249 | 0.0 | 5.9 | 44.6 | 74.3 | 89.0 | 71.6 |
| B1 s1 argmax | 3606 [3581, 3632] | 235 | 0.0 | 7.5 | 46.2 | 74.6 | 89.2 | 73.1 |
| B1 s1 expected-score | 3571 [3545, 3596] | 247 | 0.0 | 6.0 | 44.7 | 74.1 | 88.9 | 72.0 |
| B1 s2 argmax | 3609 [3585, 3635] | 239 | 0.0 | 7.5 | 45.9 | 74.8 | 89.4 | 73.0 |
| B1 s2 expected-score | 3568 [3543, 3593] | 251 | 0.0 | 5.9 | 44.3 | 74.2 | 89.0 | 71.9 |

## Cell-level calibration (single view, after temperature scaling)

| Seed | Temp scale w | Cell top-1 % | True-cell NLL | ECE |
|---|---|---|---|---|
| 0 | 1.751 | 29.79 | 4.727 | 0.1271 |
| 1 | 1.756 | 29.68 | 4.740 | 0.1304 |
| 2 | 1.756 | 29.77 | 4.772 | 0.1275 |
