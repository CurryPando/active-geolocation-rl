# B0: StreetCLIP 1-NN retrieval baseline on OSV-5M

- **Status:** done (2026-12-03)
- **Role:** reference baseline for Phase 1 (H1/H2 must be compared against it); not a hypothesis test
- **Milestone:** M1
- **Compute:** Kaggle 2× T4, one ~9.5 h session (embedding); kNN check is part of the same notebook

## Setup
- **Embeddings:** frozen `geolocal/StreetCLIP` (ViT-L/14-336, 768-d, L2-normalised, fp16). Produced by `notebooks/kaggle/embed_osv5m.ipynb`, generated from `src/georl/perception/embed.py` at commit `fc3274b`.
- **Queries:** 20,000 images sampled uniformly (seed 0) from the full OSV-5M test set (210,122 images, zips 00–04).
- **References:** 1,000,000 OSV-5M train images (zips 00–19, about 20% of train).
- **Method:** cosine 1-NN. The predicted location is the neighbour's lat/lon, and the predicted country is the neighbour's country. Neighbours from the query's own `sequence` are excluded; none were needed, since `queries_without_neighbour` is 0.
- **Throughput:** 61 img/s on a full zip (50k images in 819.6 s). There were no failed images.

## Results

| Metric | Value |
|---|---|
| Median error | 282.0 km |
| acc@1km | 0.005% (1 / 20,000) |
| acc@25km | 19.75% |
| acc@200km | 44.83% |
| acc@750km | 66.89% |
| acc@2500km | 84.78% |
| Country accuracy | 69.07% |
| Majority-country accuracy (train refs) | 24.91% |

Raw report: `sanity_knn.json` in the Kaggle output (`data/osv5m_streetclip/`, not committed).

## Notes / caveats
- **acc@1km ≈ 0 is likely by construction.** OSV-5M is believed to keep test images at least 1 km from any train image. Verify this in the OSV-5M paper before reporting; if confirmed, acc@1km is uninformative on this benchmark.
- **The reference set is partial.** Only 1M of the ~4.9M train images are used, so retrieval at street and city scale would likely improve with more references. State this when comparing against the OSV-5M paper's baselines.
- **CIs:** B0 was recomputed locally on the identical 20k queries by `scripts/phase1/eval_static.py`. Mean GeoGuessr score 3395, 95% cluster-bootstrap CI over sequences [3367, 3423]; median 280 km; country 69.1% (`../B1_cell_head/results.md`). With 20k queries, binomial CIs on the accuracies are about ±0.7 percentage points.
- **What this means for Phase 1:** the geocell head and decoder (H1) should beat 282 km and 69% country accuracy. Retrieval may stay competitive at 25 km and below, which argues for the PIGEON-style setup: classify the cell, then refine with retrieval inside it.
