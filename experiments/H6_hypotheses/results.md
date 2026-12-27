# H6 results: do competing hypotheses improve recovery?

## Qwen3.5-4B (primary)

25854 of 25854 jobs answered; 0.8% hit the token limit.

**By the rule: inconclusive: recovers more, but harms right starts.**

### Deceptive starts (first guess confident and wrong)

1274 cases (start × belief seed) at 368 locations.

| Arm | Right at the end | Score | Raw | Parsed | Tokens |
|---|---|---|---|---|---|
| `top1` | 12.7% | 1386 | 1384 | 99.8% | 314 |
| `list` | 16.9% | 1541 | 1541 | 99.9% | 350 |
| `hyp` | 21.5% | 1641 | 1622 | 97.3% | 458 |
| 4-view decoder, no VLM | 31.1% | 1969 | 1969 | — | — |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | +4.6 [+2.2, +7.0] | +100 [+22, +178] |
| list − top1 | +4.2 [+1.8, +6.6] | +155 [+76, +237] |
| hyp − top1 | +8.8 [+6.0, +11.6] | +255 [+169, +342] |

### Confident-right starts (harm check)

1274 cases (start × belief seed) at 342 locations.

| Arm | Right at the end | Score | Raw | Parsed | Tokens |
|---|---|---|---|---|---|
| `top1` | 88.7% | 3840 | 3836 | 99.9% | 323 |
| `list` | 95.4% | 4061 | 4055 | 99.8% | 346 |
| `hyp` | 88.0% | 3863 | 3706 | 96.3% | 492 |
| 4-view decoder, no VLM | 93.1% | 4103 | 4103 | — | — |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | -7.4 [-9.5, -5.4] | -198 [-263, -138] |
| list − top1 | +6.7 [+4.6, +8.9] | +221 [+147, +298] |
| hyp − top1 | -0.7 [-3.4, +1.8] | +23 [-59, +104] |


## Qwen3.5-9B (secondary)

8656 of 8656 jobs answered; 0.8% hit the token limit.

**By the rule: dead as a prompt.**

### Deceptive starts (first guess confident and wrong)

431 cases (start × belief seed) at 211 locations.

| Arm | Right at the end | Score | Raw | Parsed | Tokens |
|---|---|---|---|---|---|
| `top1` | 16.9% | 1357 | 1318 | 95.8% | 382 |
| `list` | 18.1% | 1443 | 1437 | 99.5% | 341 |
| `hyp` | 21.1% | 1557 | 1549 | 97.7% | 411 |
| 4-view decoder, no VLM | 27.6% | 1828 | 1828 | — | — |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | +3.0 [-0.7, +7.0] | +114 [-9, +241] |
| list − top1 | +1.2 [-3.8, +6.1] | +86 [-90, +262] |
| hyp − top1 | +4.2 [-0.9, +9.2] | +199 [+25, +372] |

### Confident-right starts (harm check)

431 cases (start × belief seed) at 218 locations.

| Arm | Right at the end | Score | Raw | Parsed | Tokens |
|---|---|---|---|---|---|
| `top1` | 82.1% | 3661 | 3516 | 96.5% | 386 |
| `list` | 93.0% | 3987 | 3948 | 99.1% | 334 |
| `hyp` | 87.9% | 3806 | 3729 | 98.1% | 406 |
| 4-view decoder, no VLM | 93.5% | 4122 | 4122 | — | — |

| Contrast | Right at the end (pp) | Points |
|---|---|---|
| hyp − list | -5.1 [-8.9, -1.7] | -181 [-308, -69] |
| list − top1 | +10.9 [+6.3, +15.7] | +326 [+189, +464] |
| hyp − top1 | +5.8 [+0.9, +10.6] | +145 [-10, +296] |
