# Photographer split: do the main results depend on familiar photographers?

- **Status:** done 2026-12-22
- **Verdict:** **no H0a or H5 conclusion changes.** B0 and B1 do score lower on unseen photographers (supported), and B1 is badly overconfident there.
- **Milestone:** M1 (check on existing results)
- **Compute:** laptop, saved scores only. Nothing is retrained or re-scored.

## Question
OSV-5M shares photographers between train and test ([arXiv 2611.38924](https://arxiv.org/abs/2611.38924); `docs/Literature_update_2026-12-22.md` §2). Do B0/B1, H0a and H5 hold for photographers who are absent from our 1M training images?

## Rules (written 2026-12-22, before any split result was computed)
- **Seen / unseen:** a photographer is *seen* if any of the 1M cached OSV-5M training images is theirs. On Mapillary, a location belongs to the photographer of most of its nodes.
- **CIs:** 95% bootstrap over photographers. Published CIs (over sequences or locations) are shown beside them.
- **Levels** (B0, B1, never move, frontier k = 39): unseen − seen, raw and adjusted.
  - OSV-5M: seen images are re-weighted to the unseen images' mix of country × distance to the nearest training image.
  - Mapillary: regression on log distance to the nearest training image, log number of training images within 100 km, and country.
  - A familiar-photographer effect is **supported** only if the adjusted CI excludes 0.
- **Contrasts** (H0a: movement and look-around gains; H5: policy against its published opponents): shown for each group, plus the difference between groups.
- **A conclusion changes** if (a) its CI over photographers crosses 0 where the published one did not, or the reverse; or (b) in the unseen group its CI excludes 0 with the opposite sign. If an unseen-group CI merely includes 0, that is reported as "not confirmed in this group", not as a change.
- **Exploratory:** post hoc, many looks, no correction. The H5 test split is re-read, not re-scored. It cannot confirm anything new.

## Limits known in advance
- This compares different photographers in different places. It is not the paper's experiment, which removes photographers from training, so the effects are not comparable in size.
- StreetCLIP's own pretraining images are unknown to us, so "unseen" means unseen by our head and by the retrieval index only.

## Results
Full tables: `results.md`. The published numbers reproduce exactly before splitting.

**1. OSV-5M scores depend on familiar photographers.**

| | Seen | Unseen (3.1% of images) | Gap, raw | Gap, matched on country and distance to training data |
|---|---|---|---|---|
| B1 score | 3635 | 2374 | −1261 | **−453 [−693, −182]** |
| B0 score | 3436 | 2012 | −1425 | **−558 [−861, −244]** |

- About two thirds of the raw gap is place, not photographer: unseen photographers are a median 41 km from the nearest training image, against 7 km. The matched gap is what the rules count as support.
- Separate code gives the same −453. Matching also on local training density gives −444 [−684, −191].
- B1 beats B0 in both groups (+207 seen, +405 unseen).

**2. B1's confidence does not notice.** Mean confidence is 41.8% in both groups, but its top cell is right 30.4% of the time for seen photographers and 8.9% for unseen ones. Matched on place, unseen photographers add +6.2 [+2.0, +9.7] points of overconfidence.

**3. H0a holds in both groups.** Frontier − look around: +365 [+247, +493] seen, +227 [+82, +384] unseen. Looking around and the oracle gap also stay above 0 in both.

**4. H5 stays negative in both groups.** Policy − best mix of rules: +1 [−45, +46] seen, +2 [−34, +40] unseen. Its lead over short fixed walks also holds in both.

**5. Clustering by photographer barely matters on Mapillary but matters on OSV-5M.** H0a and H5 intervals move by a few points. B1's grows from ±16 to ±77, so the published OSV-5M intervals are about five times too narrow.

**6. On Mapillary, a photographer effect on scores is not supported** (never move −79 [−343, +157], frontier −211 [−479, +52], adjusted). These intervals are wide, so an effect of a few hundred points is not ruled out. Familiarity does not explain why Mapillary scores are far below OSV-5M: even seen photographers get 2601 from a single view there, against 3635.

## Not to over-read
- Unseen − seen compares different places as well as different photographers. Matching removes only what country, distance and density capture.
- Three of the eleven group differences in `results.md` exclude 0, without correction. One is worth remembering, not claiming: the H5 policy loses less to the 39-step walk on unseen photographers (−16) than on seen ones (−153).
- Not covered: H2's fusion fits, H4, H7, H0b, and calibration of the fused belief on Mapillary.
