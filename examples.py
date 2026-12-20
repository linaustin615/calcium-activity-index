"""Make the example traces and check them against the saved v1 scores."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from features import measurements

RESULTS = Path(__file__).resolve().parent / "results"


def examples():
    """Return four raw fluorescence traces with exactly the same noise."""
    time = np.arange(240) / 2
    rng = np.random.default_rng(615)
    background = 100 + rng.normal(0, 1.4, time.size)
    lag = time[:, None] - np.array([6, 14, 18, 30, 32, 38, 49, 56, 66, 70, 82, 88, 92, 98, 111])
    events = np.where(lag >= 0, np.exp(-lag / 1.6), 0).sum(axis=1)
    plateau = 0.5 * (np.tanh((time - 24) / 1.6) - np.tanh((time - 90) / 1.6))
    peaks = 3 * events / events.mean()
    rise = 3 * plateau / plateau.mean()
    return {
        "Background": background,
        "Rapid peaks": background + peaks,
        "Mixed": background + (peaks + rise) / 2,
        "Sustained rise": background + rise,
    }


def fingerprint(raw):
    """Ignore tiny platform differences in trigonometric functions."""
    return sha256(np.rint(raw * 1e6).astype("<i8").tobytes()).hexdigest()


def scored_examples():
    """Pair the original demonstration inputs with their saved predictions."""
    with (RESULTS / "examples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    traces = examples()
    if [r["example"] for r in rows] != list(traces):
        raise ValueError("Example names or order changed")
    for row in rows:
        name = row["example"]
        raw = traces[name]
        if fingerprint(raw) != row["fingerprint"]:
            raise ValueError(f"Saved score does not match input for {name}")
        yield name, raw, float(row["v1_score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="local v1.0.0 model directory")
    args = parser.parse_args()
    index = None
    if args.weights:
        from score import ActivityIndex

        index = ActivityIndex(args.weights)
    mode = "local model replay" if index else "saved model predictions"
    print(f"Synthetic data at 2 Hz | {mode}")
    print(f"{'Example':<18}{'F0':>9}{'Peak sum/min':>16}{'v1 score':>12}")
    for name, raw, score in scored_examples():
        if index:
            replay = index(raw)
            if not np.isclose(replay, score, atol=1e-8, rtol=0):
                raise ValueError(f"Model prediction changed for {name}")
            score = replay
        values = measurements(raw)
        peak_sum = np.expm1(values["peak_sum"])
        print(f"{name:<18}{np.quantile(raw, 0.25):9.2f}{peak_sum:16.2f}{score:12.3f}")


if __name__ == "__main__":
    main()
