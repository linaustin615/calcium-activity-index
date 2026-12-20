"""Redraw the README figures using the example signals and saved results."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import SHAPES, signal_checks
from examples import scored_examples

OUTPUT = Path(__file__).resolve().parent / "figures"
INK = "#142F45"
TEAL = "#007969"
RUST = "#B45022"
MUTED = "#496177"
LINE = "#DAE5EB"


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(0.035, 1 - 0.37 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.035, 1 - 0.68 / height, subtitle, fontsize=11.5, color=MUTED)
    return fig


def save(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / name, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def traces():
    rows = list(scored_examples())
    fig = canvas(
        "Same added fluorescence, different timing",
        "The last three traces add the same total signal to one synthetic background.",
        5.45,
    )
    for x, label, align in [
        (0.035, "Pattern", "left"),
        (0.213, "Raw fluorescence", "left"),
        (0.821, "v1 score", "right"),
        (0.963, "Change", "right"),
    ]:
        fig.text(x, 0.785, label, ha=align, color=MUTED, fontsize=11)
    for i, (name, raw, score) in enumerate(rows):
        y = 0.679 - 0.163 * i
        color = MUTED if i == 0 else TEAL
        ax = fig.add_axes([0.213, y - 0.071, 0.486, 0.147])
        ax.set(xlim=(0, 120), ylim=(95, 118), yticks=[], xticks=np.arange(0, 121, 30))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelbottom=i == 3, colors=MUTED, labelsize=10)
        ax.grid(axis="x", color=LINE, linewidth=0.8)
        ax.axhline(100, color=LINE, linewidth=1)
        ax.plot(np.arange(len(raw)) / 2, raw, color=color, linewidth=1.35)
        fig.text(0.035, y, name, fontsize=12, va="center", color=INK, weight="medium")
        change = "—" if i == 0 else f"{score - rows[0][2]:+.3f}"
        for x, value, c in [(0.821, f"{score:.3f}", INK), (0.963, change, color)]:
            fig.text(
                x,
                y,
                value.replace("-", "−"),
                fontsize=13,
                ha="right",
                va="center",
                color=c,
                weight="bold",
            )
    fig.text(0.456, 0.029, "Time (seconds)", ha="center", fontsize=10.5, color=MUTED)
    fig.text(0.963, 0.029, "Change from background", ha="right", fontsize=10.5, color=MUTED)
    save(fig, "traces.png")


def additions():
    checks = signal_checks()
    fig = canvas(
        "How often did the score increase?",
        "Each comparison starts with the same noisy trace and adds a known signal.",
        4.6,
    )
    ax = fig.add_axes([0.225, 0.205, 0.494, 0.55])
    ax.set(xlim=(0, 1), ylim=(-0.5, 3.5), yticks=[])
    ax.set_xticks(np.arange(6) / 5, [f"{v}%" for v in range(0, 101, 20)])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.grid(axis="x", color=LINE)
    for x, label, color in [(0.855, "Original R", RUST), (0.963, "v1", TEAL)]:
        fig.text(x, 0.77, label, ha="right", fontsize=11.5, color=color, weight="bold")
    for row, name in enumerate(SHAPES):
        n, old, new = checks[name]
        y = 3 - row
        mid = 0.205 + 0.55 * (y + 0.5) / 4
        fig.text(0.035, mid, name, color=INK, fontsize=12, va="center")
        ax.plot([old / n, new / n], [y, y], color="#B7C9D3", linewidth=4, zorder=2)
        for x, rate, color, marker in [
            (0.855, old / n, RUST, "s"),
            (0.963, new / n, TEAL, "o"),
        ]:
            ax.scatter(rate, y, color=color, marker=marker, s=94, edgecolor="white", zorder=3)
            fig.text(
                x,
                mid,
                f"{rate:.1%}",
                ha="right",
                va="center",
                color=color,
                fontsize=13,
                weight="bold",
            )
    fig.text(
        0.035, 0.046, "264 backgrounds × 5 simulations per pattern", color=MUTED, fontsize=10.5
    )
    fig.text(
        0.963,
        0.046,
        "Sustained 40–70% of trace   ·   Prolonged 76–93%",
        ha="right",
        color=MUTED,
        fontsize=10.5,
    )
    save(fig, "signal_checks.png")


if __name__ == "__main__":
    traces()
    additions()
