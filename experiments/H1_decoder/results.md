# H1 results (written by `scripts/phase1/eval_static.py`)

Expected-score minus argmax, mean GeoGuessr score per image, 95% cluster-bootstrap CI over sequences.

Multimodal = calibrated top-1 cell probability < 0.5.

| Seed | All images | Multimodal | Unimodal | Multimodal share | Decoders disagree |
|---|---|---|---|---|---|
| 0 | -38.9 [-41.5, -36.1] | -58.4 [-62.5, -54.2] | +0.0 [+0.0, +0.0] | 66.6% | 35.5% |
| 1 | -39.3 [-42.1, -36.7] | -59.2 [-63.3, -55.1] | +0.0 [+0.0, +0.0] | 66.4% | 35.4% |
| 2 | -39.6 [-42.3, -37.0] | -59.5 [-63.4, -55.6] | +0.0 [+0.0, +0.0] | 66.5% | 35.2% |
