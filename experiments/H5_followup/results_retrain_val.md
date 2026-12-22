# H5 follow-up: retrained policies on validation (written by `scripts/phase3/h5_followup.py train`)

Signal `terminal`, trained on 256 locations (train + used evaluation half). 40 validation locations. For picking a cost only, not a result.

| Cost | Score | Steps | Policy − best mix of extended baselines |
|---|---|---|---|
| 0 | 2691 | 14.6 | -49 [-117, +11] |
| 2 | 2737 | 8.0 | +7 [-52, +64] |
| 5 | 2697 | 8.4 | -33 [-114, +36] |
| 10 | 2699 | 6.8 | -29 [-105, +39] |
| 20 | 2705 | 3.6 | +8 [-53, +65] |

Picked cost: **20**.
