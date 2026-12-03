# B1: StreetCLIP geocell head (static, single view)

- **Status:** done (2026-12-03)
- **Role:** the static baseline for Phase 1 and the perception module A for later phases; not a hypothesis test
- **Milestone:** M1
- **Compute:** laptop GPU (RTX A1000), a few minutes per seed on cached embeddings

## Setup
- **Embeddings:** the same cached StreetCLIP embeddings as B0 (`data/osv5m_streetclip/`).
- **Train / validation:** the 1M cached train images (zips 00–19), split **by sequence**: 5% of sequences, chosen by hash, go to validation (`georl.perception.osv5m.sequence_val_mask`).
- **Geocells** (`georl.perception.geocells`): semantic cells, country | region | sub-region. Groups with < 100 training images merge into their parent; groups with > 600 are split by spherical k-means. 3,201 cells. Each cell's point is the member nearest the members' spherical mean.
- **Head** (`georl.perception.cell_head`): LayerNorm → Linear(768, 1024) → GELU → Dropout(0.1) → Linear(1024, C). Trained with PIGEON haversine label smoothing (τ = 75 km), AdamW (lr 2e-3, wd 0.05), cosine schedule, batch 4096, 15 epochs. Single-view temperature fit on validation.
- **Seeds:** 0, 1, 2.
- **Scripts:** `scripts/phase1/train_cell_head.py`, then `scripts/phase1/eval_static.py`.

## Results
See `results.md` (written by `eval_static.py`). Compared with B0 on the identical 20k query subset.

## Summary (3 seeds; full numbers in `results.md`)

| On B0's 20k queries | Score [95% CI] | Median km | @25 km | @200 km | @750 km | Country |
|---|---|---|---|---|---|---|
| B0 1-NN retrieval (recomputed) | 3395 [3367, 3423] | 280 | **19.7%** | 44.9% | 67.0% | 69.1% |
| B1 cell head, argmax (seed 0) | **3606** [3581, 3632] | **237** | 7.6% | **46.2%** | **74.7%** | **73.0%** |

- **B1 beats B0 by about 210 points**, with a 17% lower median error and +4 pp country accuracy. Seeds agree to within ±3 points.
- **Retrieval still wins at street and city scale** (19.7% vs 7.6% @25 km), as B0's notes predicted. PIGEON-style refinement (classify the cell, then retrieve inside it) is the obvious next upgrade.
- **Training:** 13 s/epoch on the laptop GPU. Validation cell top-1 is 37.3%, but test is 29.8% (geographic shift, see H1). Single-view test ECE after validation temperature scaling is 0.13, overconfident.
- **Recomputed B0** matches the Kaggle run (282 km → 280 km median, 69.07% → 69.1% country). The small difference comes from fp16 GPU matmul vs the notebook's run.
