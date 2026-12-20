"""Recompute the comparisons from saved validation summaries."""

import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SHAPES = ("Rapid peaks", "Mixed", "Sustained rise", "Prolonged rise")
DRIFT = "Gradual vs wave"


def read_table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fraction(value):
    x = float(value)
    if not 0 <= x <= 1:
        raise ValueError(f"Invalid fraction {value}")
    return x


def mean_order(rows):
    """Give each neuron one vote, regardless of its number of pairs."""
    return {
        key: np.mean([fraction(r[key]) for r in rows]) for key in ("area", "original", "v1")
    }


def bootstrap_gap(rows, seed=83359, draws=10_000):
    """Resample whole source groups while keeping each prediction fixed."""
    groups, index = np.unique([r["source_group"] for r in rows], return_inverse=True)
    gap = [fraction(r["v1"]) - fraction(r["original"]) for r in rows]
    totals = np.bincount(index, weights=gap)
    sizes = np.bincount(index)
    n = len(groups)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    estimates = (counts * totals).sum(axis=1) / (counts @ sizes)
    return np.quantile(estimates, [0.025, 0.975])


def signal_checks():
    """Pool the five draws separately for each signal comparison."""
    rows = read_table("signal_checks.csv")
    totals = {name: np.zeros(3, dtype=int) for name in (*SHAPES, DRIFT)}
    seen = set()
    for row in rows:
        name, seed = row["shape"], int(row["seed"])
        if (name, seed) in seen:
            raise ValueError(f"Repeated draw for {name}")
        seen.add((name, seed))
        n = int(row["comparisons"])
        old, new = int(row["original_higher"]), int(row["v1_higher"])
        if n <= 0 or not (0 <= old <= n and 0 <= new <= n):
            raise ValueError(f"Invalid counts for {name}")
        totals[name] += [n, old, new]
    seeds = {seed for _, seed in seen}
    if len(seeds) != 5 or len(seen) != len(seeds) * len(totals):
        raise ValueError("Expected five complete draws")
    return totals


def controls():
    rows = read_table("controls.csv")
    return {
        key: np.mean([fraction(r[key]) for r in rows]) for key in ("random", "shuffled", "v1")
    }


def selection():
    rows = read_table("selection.csv")
    old = np.mean([fraction(r["original"]) for r in rows])
    nested = np.mean([fraction(r["reselected"]) for r in rows])
    fallback = sum(int(r["fallback_folds"]) for r in rows)
    return old, nested, fallback, 5 * len(rows)


def main():
    rows = read_table("paired_order.csv")
    pairs = sum(int(r["pairs"]) for r in rows)
    groups = len({r["source_group"] for r in rows})
    print(f"Electrical ordering | {pairs:,} unequal pairs in {groups} source groups")
    print(f"{'Neuron type':<18}{'N':>5}{'Area':>11}{'Original R':>14}{'v1':>10}")
    for key in ("all", "pyramidal", "interneuron"):
        subset = [r for r in rows if key == "all" or r["cell_type"] == key]
        rates = mean_order(subset)
        print(
            f"{key:<18}{len(subset):5}{rates['area']:11.1%}"
            f"{rates['original']:14.1%}{rates['v1']:10.1%}"
        )

    overall = mean_order(rows)
    gap = 100 * (overall["v1"] - overall["original"])
    low, high = 100 * bootstrap_gap(rows)
    print(f"v1 minus R {gap:+.2f} percentage points | 95% interval [{low:+.2f}, {high:+.2f}]")
    old, nested, fallback, folds = selection()
    print(
        f"Repeated selection {nested:.1%} vs R {old:.1%} | fallback in {fallback}/{folds} folds"
    )

    rates = controls()
    print(
        f"Matched control runs | random {rates['random']:.1%} | "
        f"shuffled {rates['shuffled']:.1%} | v1 {rates['v1']:.1%}"
    )

    checks = signal_checks()
    print("\nHigher score after adding a signal to the same background")
    print(f"{'Addition':<18}{'Copies':>8}{'Original R':>14}{'v1':>10}")
    for name in SHAPES:
        n, old, new = checks[name]
        print(f"{name:<18}{n:8,}{old / n:14.1%}{new / n:10.1%}")
    n, _, new = checks[DRIFT]
    print(f"Separate test | gradual rise beat a wave in {new / n:.1%} of v1 comparisons")


if __name__ == "__main__":
    main()
