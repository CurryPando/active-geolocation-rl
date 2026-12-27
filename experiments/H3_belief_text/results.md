# H3 results: does a VLM use the belief summary?

## Qwen3.5-4B (primary)

25854 of 25854 jobs answered; 0.8% hit the token limit.

**By the rule: promising (narrow): uses the belief, no better than committing to it.**

1821 episodes at 607 locations, 3 belief seeds.

| Arm | Score | Raw | Median km | Within 750 km | Parsed |
|---|---|---|---|---|---|
| `image` | 1945 | 1932 | 1494 | 33.0% | 99.1% |
| `belief` | 2517 | 2513 | 750 | 50.0% | 99.7% |
| `swap` | 1302 | 1284 | 4287 | 21.2% | 99.0% |
| `text` | 2377 | 2376 | 891 | 47.0% | 99.9% |
| decoder, no VLM | 2482 | 2482 | 774 | 49.4% | — |

| Contrast | Points | Role |
|---|---|---|
| belief − image | +572 [+492, +652] | rule 1 |
| belief − swap | +1215 [+1128, +1301] | rule 1 |
| belief − decoder | +35 [-23, +94] | rule 2 |
| belief − text | +140 [+94, +186] | secondary |
| image − decoder | -537 [-639, -432] | secondary |

Share of `swap` guesses within 750 km of the swapped-in belief's first point: 40.2%.

Share of `belief` guesses within 750 km of the shown belief's first point: 79.4%.

## Qwen3.5-9B (secondary)

8656 of 8656 jobs answered; 0.8% hit the token limit.

**By the rule: promising (narrow): uses the belief, no better than committing to it.**

607 episodes at 607 locations, 3 belief seeds.

| Arm | Score | Raw | Median km | Within 750 km | Parsed |
|---|---|---|---|---|---|
| `image` | 1796 | 1796 | 1883 | 31.3% | 99.7% |
| `belief` | 2455 | 2455 | 772 | 49.1% | 100.0% |
| `swap` | 1017 | 1006 | 7226 | 17.0% | 99.7% |
| `text` | 2324 | 2324 | 947 | 46.1% | 100.0% |
| decoder, no VLM | 2472 | 2472 | 772 | 49.5% | — |

| Contrast | Points | Role |
|---|---|---|
| belief − image | +659 [+532, +789] | rule 1 |
| belief − swap | +1439 [+1306, +1569] | rule 1 |
| belief − decoder | -17 [-98, +59] | rule 2 |
| belief − text | +131 [+73, +190] | secondary |
| image − decoder | -676 [-825, -530] | secondary |

Share of `swap` guesses within 750 km of the swapped-in belief's first point: 49.2%.

Share of `belief` guesses within 750 km of the shown belief's first point: 83.5%.
