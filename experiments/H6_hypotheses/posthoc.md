# Phase 3b follow-up analysis (chosen after seeing the results)

Written by `scripts/phase3b/posthoc.py`. Descriptive only: none of this changes a verdict.

## Qwen3.5-4B

**H3: against copying line 1 of the belief text** (points)

- `belief` − line 1: +127.2 [+80.2, +173.8]
- line 1 − decoder: -92.1 [-138.3, -48.6]

**H6: how often the answer leaves the first guess by more than 750 km**

| Prompt | First guess wrong | First guess right |
|---|---|---|
| `top1` | 43.9% | 10.4% |
| `list` | 37.1% | 4.5% |
| `hyp` | 49.2% | 10.8% |

**H6: net effect over all confident starts** (1619 right, 1274 wrong)

| | Right at the end | Score |
|---|---|---|
| hyp | 58.7% | 2885 |
| list | 60.8% | 2951 |
| top1 | 55.2% | 2759 |
| first guess | 56.0% | 2729 |
| 4-view decoder | 65.8% | 3163 |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | -2.1 [-3.6, -0.6] | -66.8 [-115.3, -17.0] |
| list − first guess | +4.8 [+3.2, +6.5] | +222.7 [+156.0, +290.6] |
| list − 4-view decoder | -5.0 [-7.5, -2.6] | -211.9 [-297.9, -126.5] |
| hyp − 4-view decoder | -7.1 [-9.7, -4.5] | -278.8 [-367.0, -193.2] |

## Qwen3.5-9B

**H3: against copying line 1 of the belief text** (points)

- `belief` − line 1: +98.5 [+40.0, +156.3]
- line 1 − decoder: -115.7 [-178.0, -54.9]

**H6: how often the answer leaves the first guess by more than 750 km**

| Prompt | First guess wrong | First guess right |
|---|---|---|
| `top1` | 52.0% | 17.9% |
| `list` | 35.3% | 7.4% |
| `hyp` | 54.1% | 10.7% |

**H6: net effect over all confident starts** (520 right, 431 wrong)

| | Right at the end | Score |
|---|---|---|
| hyp | 57.7% | 2787 |
| list | 59.1% | 2834 |
| top1 | 52.6% | 2617 |
| first guess | 54.7% | 2646 |
| 4-view decoder | 63.6% | 3082 |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | -1.4 [-4.1, +1.2] | -47.3 [-138.6, +39.5] |
| list − first guess | +4.4 [+1.4, +7.3] | +188.1 [+80.4, +292.8] |
| list − 4-view decoder | -4.6 [-7.9, -1.3] | -248.3 [-367.2, -133.6] |
| hyp − 4-view decoder | -6.0 [-9.8, -2.2] | -295.6 [-431.0, -164.0] |
