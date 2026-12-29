"""M2 GPU-hour estimate by phase, in A100-80GB hours. Sources and caveats: docs/M2_compute_estimate.md.

    uv run python scripts/m2/estimate_compute.py

After a pilot, replace the unit costs in UNIT with the measured ones and run it again.
"""

from __future__ import annotations

CASES = ("low", "plan", "high")
PRICE = 2.50  # $ per A100-80GB hour (Hugging Face Jobs, checked 2026-12-29)

# A100-hours for one run of the 4B model, (low, plan, high)
UNIT = {
    "sft": (2, 5, 10),
    "grpo_static": (15, 28, 80),
    "rl_multi": (20, 60, 110),
    "eval_static": (0.5, 1, 2),
    "eval_multi": (1, 4, 19),
    "eval_budget": (1, 3, 10),
}
OVERHEAD = (1.3, 1.85, 1.85)  # crashed, debugging and discarded training runs; not applied to evaluation
HISTORY = 1.5  # raw image history makes longer prompts than the belief text
BIG = 2.5  # 9B against 4B

# (phase, what, unit, runs, cost multiplier, in the core package)
RUNS = [
    ("4", "SFT, with / without belief (2 arms x 3 seeds)", "sft", 6, 1, False),
    ("4", "Static GRPO, with / without belief (2 x 3)", "grpo_static", 6, 1, False),
    ("4", "Evaluation", "eval_static", 12, 1, False),
    ("5", "Warm start on example episodes, belief agent (3 seeds)", "sft", 3, 1, True),
    ("5", "Warm start, raw-history agent (3 seeds)", "sft", 3, HISTORY, True),
    ("5", "Step-cost pilots (3 costs x 1 seed)", "rl_multi", 3, 1, True),
    ("5", "Main recipe (3 seeds)", "rl_multi", 3, 1, True),
    ("5", "Raw image history instead of belief (3)", "rl_multi", 3, HISTORY, True),
    ("5", "commit(lat, lon) instead of commit(D) (3)", "rl_multi", 3, 1, False),
    ("5", "No belief-update action (3)", "rl_multi", 3, 1, False),
    ("5", "Phi_true shaping (3)", "rl_multi", 3, 1, False),
    ("5", "Evaluation, core runs", "eval_multi", 9, 1, True),
    ("5", "Evaluation, other runs", "eval_multi", 9, 1, False),
    ("5", "Step-budget sweep (2 arms x 3 seeds x 3 budgets)", "eval_budget", 18, 1, True),
    ("6", "Competing hypotheses, trained (3)", "rl_multi", 3, 1, False),
    ("6", "9B warm start (3)", "sft", 3, BIG, False),
    ("6", "9B main recipe (3)", "rl_multi", 3, BIG, False),
    ("6", "OSM last-mile tool (3)", "rl_multi", 3, 1, False),
    ("6", "Evaluation, 4B runs", "eval_multi", 6, 1, False),
    ("6", "Evaluation, 9B runs", "eval_multi", 3, BIG, False),
    ("6", "GeoGuesser Bench (4B and 9B, 3 seeds each)", "eval_multi", 6, (1 + BIG) / 2, False),
]
PILOT = [("sft", 1), ("rl_multi", 1), ("eval_multi", 1)]


def hours(unit, n, mult=1.0):
    over = (1, 1, 1) if unit.startswith("eval") else OVERHEAD
    return [u * n * mult * o for u, o in zip(UNIT[unit], over)]


def total(rows):
    return [sum(c) for c in zip(*(hours(u, n, m) for _, _, u, n, m, _ in rows))]


def show(name, h):
    print(f"{name:62s}" + "".join(f"{x:9,.0f}" for x in h) + f"   ${h[1] * PRICE:,.0f}")


if __name__ == "__main__":
    print(f"{'':62s}" + "".join(f"{c:>9s}" for c in CASES) + "   plan cost")
    for ph in ("4", "5", "6"):
        rows = [r for r in RUNS if r[0] == ph]
        for r in rows:
            show(f"  {r[1]}", hours(*r[2:5]))
        show(f"Phase {ph}", total(rows))
    show("All of M2", total(RUNS))
    show("Core package", total([r for r in RUNS if r[5]]))
    show("Pilot", [sum(c) for c in zip(*(hours(u, n) for u, n in PILOT))])
    show("Phi_true arm alone", [a + b for a, b in zip(hours("rl_multi", 3), hours("eval_multi", 3))])
