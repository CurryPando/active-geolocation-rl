# H0b diagnostic (eval split, exploratory)

Not part of the pre-registered test. Asks how much of the clue gain is lost to OCR precision: the precision oracle keeps the pipeline's recall but discards every clue that excludes the true country, so it is an upper bound on what better precision alone could add.

| variant | G_sem(10) | G_sem(all) | start8 gain(10) | correcting given A wrong (10) | misleading (10) |
|---|---|---|---|---|---|
| frozen clues (pre-registered) | +23 [+3, +51] | +34 [+6, +73] | +26 [+1, +59] | 6.2% [2.4, 11.0] | 12.6% [7.2, 18.8] |
| script clues dropped | +10 [+0, +25] | +9 [-1, +28] | +11 [+0, +30] | 2.4% [0.0, 5.8] | 4.0% [1.4, 7.4] |
| only clues naming the true country (precision oracle) | +24 [+3, +52] | +36 [+7, +74] | +27 [+2, +61] | 6.2% [2.4, 11.0] | 0.0% [0.0, 0.0] |
