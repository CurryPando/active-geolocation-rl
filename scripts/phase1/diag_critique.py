"""Diagnostics behind the revised H1/H2 write-ups (docs/reviews/Phase0_1_critique.md), seed 0.

    uv run python scripts/phase1/diag_critique.py

Country mix of train vs test and of H2 episodes, the old anchor-sequence split leak,
where expected-score and argmax picks differ (cell density, self-predicted vs realised
score), and confidence by local cell density on val vs test. Prints only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from common import DATA, DEVICE, RUN, VAL_FRAC, labels_for, load_head
from georl.decoders import batch_decode, cell_score_matrix
from georl.geo import haversine_km, pairwise_haversine_km
from georl.perception.calibration import log_softmax
from georl.perception.cell_head import iter_logits
from georl.perception.geocells import GeoCells
from georl.perception.multiview import build_episodes
from georl.perception.osv5m import load_split, sequence_val_mask
from georl.rewards.score import geoguessr_score

cells = GeoCells.load(RUN / "cells.json")
S = cell_score_matrix(cells.centers)
model, ck = load_head(0, len(cells))
w = ck["temp_scale"]

te, tm = load_split(DATA, "test")
tr_meta = load_split(DATA, "train", ["id", "country", "sequence", "latitude", "longitude"])[1]
val = sequence_val_mask(tr_meta.sequence.values, VAL_FRAC)

def shares(c, k=8):
    v = c.value_counts(normalize=True).head(k)
    return ", ".join(f"{i} {100*x:.1f}%" for i, x in v.items())

print("== country shares")
print("train+val:", shares(tr_meta.country))
print("test     :", shares(tm.country))

print("== H2 episodes (same params as eval_fusion)")
kw = dict(n_views=8, radius_km=2.0, max_episodes=3000)
ep = {m: build_episodes(tm.latitude, tm.longitude, tm.sequence, mode=m, **kw) for m in ("same_sequence", "cross_sequence")}
for m, e in ep.items():
    print(m, len(e), "anchors:", shares(tm.country.iloc[e[:, 0]].reset_index(drop=True)))
    calib = sequence_val_mask(tm.sequence.to_numpy(dtype=object)[e[:, 0]], 0.5, salt="h2-calib")
    shared = np.intersect1d(np.unique(e[calib]), np.unique(e[~calib]))
    print(f"   calib {calib.sum()} / eval {(~calib).sum()}, shared image indices: {len(shared)}")

print("== H1 mechanism, full test set, seed 0, w =", round(w, 3))
y = labels_for(cells, tm)
true = tm[["latitude", "longitude"]].to_numpy()
# local cell density: number of cell centres within 750 km of each cell centre
dens = (pairwise_haversine_km(cells.centers, cells.centers) < 750).sum(1)
ia, ie, conf, pred_a, pred_e = [], [], [], [], []
for lg in iter_logits(model, te, device=DEVICE):
    p = np.exp(log_softmax(w * lg)).astype(np.float32)
    a, e = p.argmax(1), batch_decode(p, S)
    ia.append(a); ie.append(e); conf.append(p.max(1))
    es = p @ S.T  # belief's own expected score of every candidate cell
    pred_a.append(es[np.arange(len(a)), a]); pred_e.append(es[np.arange(len(e)), e])
ia, ie, conf, pred_a, pred_e = map(np.concatenate, (ia, ie, conf, pred_a, pred_e))
sa = geoguessr_score(haversine_km(cells.centers[ia, 0], cells.centers[ia, 1], true[:, 0], true[:, 1]))
se = geoguessr_score(haversine_km(cells.centers[ie, 0], cells.centers[ie, 1], true[:, 0], true[:, 1]))
dis = ia != ie
print(f"decoders disagree on {dis.mean():.1%}")
print(f"belief-predicted score: argmax {pred_a.mean():.0f}, ES {pred_e.mean():.0f} | realized: argmax {sa.mean():.0f}, ES {se.mean():.0f}")
print(f"where they disagree: predicted ES-argmax {np.mean(pred_e[dis]-pred_a[dis]):+.0f}, realized {np.mean(se[dis]-sa[dis]):+.0f}")
print(f"cell density (centres within 750 km) of pick, where they disagree: argmax {dens[ia[dis]].mean():.0f}, ES {dens[ie[dis]].mean():.0f}; "
      f"ES pick denser in {np.mean(dens[ie[dis]] > dens[ia[dis]]):.1%}")
d_move = haversine_km(cells.centers[ia[dis], 0], cells.centers[ia[dis], 1], cells.centers[ie[dis], 0], cells.centers[ie[dis], 1])
print(f"ES moves the guess by median {np.median(d_move):.0f} km where they disagree")
td = dens[y]
for lo, hi in ((0, 20), (20, 100), (100, 10**6)):
    m = (td >= lo) & (td < hi)
    print(f"true-cell density [{lo},{hi}): n={m.sum()}, conf {conf[m].mean():.3f}, cell acc {(ia[m]==y[m]).mean():.3f}, ES-argmax {np.mean(se[m]-sa[m]):+.1f}")
print("== confidence by density on val (same w)")
vemb, vmeta = load_split(DATA, "train")
vemb, vmeta = vemb[val], vmeta[val].reset_index(drop=True)
vy = labels_for(cells, vmeta)
vconf = np.concatenate([np.exp(log_softmax(w * lg)).max(1) for lg in iter_logits(model, vemb, device=DEVICE)])
vtd = dens[vy]
print(f"val overall conf {vconf.mean():.4f} vs test {conf.mean():.4f}")
for lo, hi in ((0, 20), (20, 100), (100, 10**6)):
    m = (vtd >= lo) & (vtd < hi)
    print(f"val density [{lo},{hi}): share {m.mean():.2f}, conf {vconf[m].mean():.3f} | test share {((td>=lo)&(td<hi)).mean():.2f}")
