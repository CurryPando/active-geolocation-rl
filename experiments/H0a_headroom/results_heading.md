# H0a post-hoc diagnostic: single-view score by heading (written by `scripts/phase2/heading_diag.py`)

Eval half: 148 locations, 46328 views per head seed, head seeds [0, 1, 2]. Each view's argmax cell is scored against its own node. Differences are location-level means, paired within location and pooled over seeds; 95% cluster-bootstrap CIs over locations.

## Relative to the road axis (graph edge bearings)

0° = looking along a road at the node (either direction); 90° = perpendicular to every road at the node.

| Angle to road | Views per seed | Mean score | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| 0° | 14762 | 2636 | 2592 | 2686 | 2630 |
| 45° | 22616 | 2487 | 2446 | 2533 | 2481 |
| 90° | 8950 | 2268 | 2230 | 2307 | 2265 |

| Contrast | All | Single-road | Junction |
|---|---|---|---|
| 0° − 90° | +361 [+288, +440] | +376 [+276, +478] | +342 [+226, +461] |
| 0° − 45° | +150 [+113, +189] | +166 [+111, +220] | +129 [+79, +183] |
| 45° − 90° | +211 [+161, +264] | +210 [+145, +280] | +213 [+135, +293] |

## Relative to the pano's capture compass (`compass_deg`), for comparison

0° = the direction the pano's centre faces; 180° = behind it.

| Angle to compass | Views per seed | Mean score |
|---|---|---|
| 0° | 5791 | 2579 |
| 45° | 11582 | 2558 |
| 90° | 11582 | 2446 |
| 135° | 11582 | 2444 |
| 180° | 5791 | 2461 |

Compass axis (0°/180°) − compass side (90°): +56 [-37, +143].

If the compass contrast is much weaker than the road contrast, the capture compass is often not the travel direction (e.g. a camera mounted sideways or a non-vehicle capture), so the road axis must come from the graph.
