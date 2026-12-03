# H2 results (written by `scripts/phase1/eval_fusion.py`)

Episodes: {'val': 77, 'same_sequence': 1304, 'cross_sequence': 530}; 8 views within 2.0 km of the anchor. Parameters fit on the calibration half of each test set; metrics on the evaluation half (n = 625 same-sequence, 273 cross-sequence episodes). Metrics averaged over seeds [0, 1, 2].

Pass = ECE(t=8) ≤ ECE(t=1) + 0.03 and NLL(t=8) ≤ NLL(t=1) (kill criterion in README.md).

## Fitted parameters (α, β), seed 0

| Rule | same_sequence calib | cross_sequence calib | train-side val (reference) |
|---|---|---|---|
| product | α=0.601, β=0.00 | α=0.467, β=0.00 | α=1.993, β=0.00 |
| tempered | α=0.141, β=0.00 | α=0.108, β=0.00 | α=0.652, β=0.00 |
| sublinear 0.25 | α=0.218, β=0.25 | α=0.169, β=0.25 | α=0.925, β=0.25 |
| sublinear 0.5 | α=0.325, β=0.50 | α=0.258, β=0.50 | α=1.311, β=0.50 |
| sublinear 0.75 | α=0.465, β=0.75 | α=0.379, β=0.75 | α=1.849, β=0.75 |
| average | α=0.650, β=1.00 | α=0.532, β=1.00 | α=2.558, β=1.00 |
| best | α=0.609, β=0.95 | α=0.467, β=0.90 | α=2.107, β=0.85 |

## same_sequence

| Rule | NLL t=1 | NLL t=8 | Mean NLL over t | ECE t=1 | ECE t=8 | Max ECE over t | Cell top-1 t=1 → t=8 | Score, expected-score D, t=1 → t=8 | Score, argmax, t=1 → t=8 | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| product | 4.911 | 15.784 | 9.896 | 0.076 | 0.470 | 0.470 | 18.4 → 22.0 | 2345 → 3023 | 2675 → 3034 | ❌ |
| tempered | 6.692 | 5.140 | 5.142 | 0.182 | 0.091 | 0.186 | 18.4 → 22.0 | 359 → 2894 | 2675 → 3034 | ✅ |
| sublinear 0.25 | 6.079 | 4.955 | 4.949 | 0.177 | 0.080 | 0.177 | 18.4 → 22.0 | 711 → 2866 | 2675 → 3034 | ✅ |
| sublinear 0.5 | 5.434 | 4.751 | 4.773 | 0.162 | 0.061 | 0.162 | 18.4 → 22.0 | 1582 → 2836 | 2675 → 3034 | ✅ |
| sublinear 0.75 | 4.988 | 4.581 | 4.652 | 0.118 | 0.064 | 0.118 | 18.4 → 22.0 | 2150 → 2760 | 2675 → 3034 | ✅ |
| average | 4.944 | 4.521 | 4.627 | 0.061 | 0.103 | 0.103 | 18.4 → 22.0 | 2376 → 2625 | 2675 → 3034 | ❌ |
| best | 4.915 | 4.522 | 4.623 | 0.071 | 0.094 | 0.094 | 18.4 → 22.0 | 2351 → 2660 | 2675 → 3034 | ✅ |

## cross_sequence

| Rule | NLL t=1 | NLL t=8 | Mean NLL over t | ECE t=1 | ECE t=8 | Max ECE over t | Cell top-1 t=1 → t=8 | Score, expected-score D, t=1 → t=8 | Score, argmax, t=1 → t=8 | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| product | 5.728 | 16.005 | 10.218 | 0.090 | 0.466 | 0.466 | 14.9 → 19.0 | 1847 → 2595 | 2225 → 2605 | ❌ |
| tempered | 7.185 | 5.547 | 5.789 | 0.148 | 0.086 | 0.164 | 14.9 → 19.0 | 254 → 2433 | 2225 → 2605 | ✅ |
| sublinear 0.25 | 6.754 | 5.439 | 5.628 | 0.146 | 0.083 | 0.157 | 14.9 → 19.0 | 393 → 2423 | 2225 → 2605 | ✅ |
| sublinear 0.5 | 6.254 | 5.320 | 5.478 | 0.140 | 0.087 | 0.143 | 14.9 → 19.0 | 1005 → 2399 | 2225 → 2605 | ✅ |
| sublinear 0.75 | 5.838 | 5.232 | 5.371 | 0.119 | 0.083 | 0.119 | 14.9 → 19.0 | 1607 → 2335 | 2225 → 2605 | ✅ |
| average | 5.739 | 5.243 | 5.354 | 0.069 | 0.118 | 0.118 | 14.9 → 19.0 | 1952 → 2237 | 2225 → 2605 | ❌ |
| best | 5.729 | 5.222 | 5.348 | 0.090 | 0.105 | 0.111 | 14.9 → 19.0 | 1846 → 2280 | 2225 → 2605 | ✅ |
