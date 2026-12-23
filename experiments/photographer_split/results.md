# Photographer split (written by `scripts/phase3/photographer_split.py report`)

Rules: `README.md`, written first. Exploratory. "Unseen" = none of our 1M training images is by that photographer. 95% CIs are bootstraps over photographers unless a column says otherwise.

## OSV-5M test: B0 and B1

210,122 images; 6,535 (3.1%) from 797 unseen photographers. B0 uses 20,000 queries, 583 of them unseen. Median distance to the nearest training image: 7 km seen, 41 km unseen. The adjusted gap re-weights seen images to the unseen mix of country × distance to the nearest training image.

| Metric | All, CI over sequences (published) | All, CI over photographers | Seen | Unseen | Unseen − seen, raw | Unseen − seen, adjusted |
|---|---|---|---|---|---|---|
| B1 score | 3596 [3580, 3612] | 3596 [3518, 3673] | 3635 [3556, 3715] | 2374 [2220, 2520] | -1261 [-1431, -1095] | -453 [-693, -182] |
| B1 country % | 72.9 [72.5, 73.4] | 72.9 [70.1, 75.6] | 73.8 [71.0, 76.8] | 45.5 [39.4, 51.7] | -28.3 [-34.9, -21.5] | -8.6 [-13.8, -2.2] |
| B1 mean confidence % | 41.8 [41.5, 42.0] | 41.8 [39.8, 43.8] | 41.8 [39.8, 43.9] | 41.8 [39.8, 43.9] | +0.0 [-2.9, +2.9] | -3.7 [-7.2, -0.9] |
| B1 top-1 cell correct % | 29.7 [29.3, 30.1] | 29.7 [27.6, 32.0] | 30.4 [28.2, 32.7] | 8.9 [6.7, 11.5] | -21.5 [-24.7, -18.0] | -9.9 [-14.4, -5.4] |
| B1 overconfidence, points | 12.0 [11.6, 12.4] | 12.0 [10.2, 13.9] | 11.4 [9.4, 13.3] | 32.9 [30.4, 35.3] | +21.5 [+18.2, +24.5] | +6.2 [+2.0, +9.7] |
| B0 score | 3395 [3367, 3423] | 3395 [3295, 3491] | 3436 [3337, 3529] | 2012 [1826, 2184] | -1425 [-1633, -1204] | -558 [-861, -244] |
| B0 country % | 69.1 [68.4, 69.9] | 69.1 [65.7, 72.3] | 70.0 [66.6, 73.2] | 40.7 [34.4, 47.2] | -29.3 [-36.7, -21.5] | -10.4 [-18.1, -1.7] |

By how many training images the test photographer has (B1; not adjusted for place):

| Training images by the photographer | Test images | Photographers | B1 score | Country % | Median km to nearest training image |
|---|---|---|---|---|---|
| 0 | 6,535 | 797 | 2374 [2220, 2520] | 45.5 | 41 |
| 1–10 | 17,687 | 1,282 | 2606 [2480, 2735] | 49.8 | 10 |
| 11–100 | 42,485 | 2,045 | 3243 [3079, 3397] | 62.6 | 8 |
| 101–1,000 | 75,469 | 1,050 | 3724 [3617, 3837] | 74.4 | 7 |
| > 1,000 | 67,946 | 145 | 4050 [3920, 4212] | 86.3 | 6 |

## Mapillary: score levels

All 755 locations. *Place* = log distance to the nearest training image and log training images within 100 km.

| Policy | Seen | Unseen | Unseen − seen, raw | Adjusted for place | Adjusted for place and country |
|---|---|---|---|---|---|
| `frontier_s1_k39` | 3348 [2987, 3684] | 3005 [2669, 3312] | -344 [-827, +100] | -261 [-647, +61] | -211 [-479, +52] |
| `never_move` | 2601 [2318, 2894] | 2444 [2161, 2711] | -157 [-573, +210] | -85 [-388, +152] | -79 [-343, +157] |

## Contrasts

H0a: 148 locations, 61 seen. H5: 459 locations, 176 seen.

| Contrast | Published CI | CI over photographers | Seen | Unseen | Unseen − seen |
|---|---|---|---|---|---|
| B1 − B0, same 20,000 queries | +212 [+192, +233] | +212 [+173, +254] | +207 [+167, +249] | +405 [+257, +557] | +198 [+45, +356] |
| H1: expected-score − argmax decoding | -39 [-41, -37] | -39 [-43, -35] | -40 [-44, -36] | -14 [-32, +5] | +26 [+8, +47] |
| H0a: look around − never move | +433 [+314, +552] | +433 [+313, +568] | +350 [+168, +546] | +492 [+327, +669] | +142 [-120, +407] |
| H0a: frontier − look around | +284 [+191, +380] | +284 [+185, +382] | +365 [+247, +493] | +227 [+82, +384] | -138 [-336, +54] |
| H0a: confidence stop − look around | +279 [+183, +375] | +279 [+179, +379] | +337 [+227, +463] | +237 [+90, +398] | -100 [-294, +92] |
| H0a: oracle E2 − oracle E1 | +436 [+339, +538] | +436 [+348, +533] | +489 [+337, +653] | +400 [+285, +519] | -89 [-292, +105] |
| H0a: oracle luck (surrogate truth) | +288 [+222, +354] | +288 [+227, +348] | +287 [+181, +393] | +288 [+213, +363] | +1 [-138, +130] |
| H5: policy − best rule | +10 [-15, +34] | +10 [-17, +38] | +9 [-36, +54] | +10 [-26, +51] | +1 [-57, +59] |
| H5: policy − best mix of rules | +2 [-22, +24] | +2 [-25, +29] | +1 [-45, +46] | +2 [-34, +40] | +0 [-56, +57] |
| H5: policy − mix of fixed walks | +91 [+55, +128] | +91 [+52, +135] | +80 [+26, +144] | +98 [+44, +156] | +19 [-64, +100] |
| H5: policy − frontier k = 39 | -69 [-116, -18] | -69 [-123, -13] | -153 [-242, -62] | -16 [-82, +53] | +137 [+26, +251] |

H5 with the opponent mix picked again inside each group (so steps match within the group):

| Group | Policy score | Steps | Policy − best mix of rules |
|---|---|---|---|
| seen | 3184 | 4.0 | -3 [-49, +42] |
| unseen | 2933 | 4.0 | +3 [-31, +41] |

Only locations with a single photographer, published mix: seen +8 [-27, +47], unseen +2 [-37, +41].
