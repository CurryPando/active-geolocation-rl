# Experiments

One directory per hypothesis from PLAN.md §3, named `<H-id>_<slug>/` (e.g. `H1_decoder/`).

**Rules:**

1. Copy `_template/README.md` and fill in **Hypothesis** and **Kill criterion** *before* running anything.
2. Configs live next to the README. Outputs go to `runs/` (gitignored); only `results.md` and small plots get committed.
3. Use ≥ 3 seeds. Report bootstrap CIs (`georl.eval.bootstrap_ci` / `paired_bootstrap_diff`).
4. Report the forced-commit score as the headline and the raw (benchmark-rules) score alongside it.
5. When done, set the verdict and update `REGISTRY.md`.

The verdict is one of **promising**, **inconclusive** or **dead**.
