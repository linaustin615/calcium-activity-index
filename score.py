"""Score raw 2 Hz fluorescence with a local copy of the v1 parameters."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog
from scipy.signal import find_peaks
from scipy.special import expit

from features import measurements, standardize

HISTORICAL = ("legacy_area", "legacy_amp", "legacy_duration", "legacy_events")


def slow_trend(x):
    """Fit a monotone quadratic and level shifts by penalized median regression."""
    y = gaussian_filter1d(x, 4)
    n = len(y)
    t = np.linspace(0, 1, n)
    basis = np.column_stack(((1 - t) ** 2, 2 * t * (1 - t), t**2))
    steps = (np.arange(n)[:, None] >= np.arange(6, n, 6)).astype(float)
    k = steps.shape[1]

    #split jumps and errors into positive and negative parts for absolute loss
    eye = sparse.eye(n)
    design = sparse.hstack([basis, steps, -steps, eye, -eye], format="csc")
    order = sparse.hstack([np.diff(np.eye(3), axis=0), sparse.csc_matrix((2, 2 * k + 2 * n))])
    best_loss, trend = np.inf, None
    for direction in (1, -1):
        span = direction * np.array([-0.015, 0, 0.015])
        cost = np.r_[span, np.full(2 * k, 0.075), np.full(2 * n, 0.5 / n)]
        result = linprog(
            cost,
            A_ub=-direction * order,
            b_ub=np.zeros(2),
            A_eq=design,
            b_eq=y,
            bounds=[(None, None)] * 3 + [(0, None)] * (2 * k + 2 * n),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(result.message)
        if result.fun < best_loss:
            best_loss = result.fun
            trend = np.einsum("ij,j->i", basis, result.x[:3])
    return trend - np.median(trend)


def _mode(y):
    """Estimate the lowest prominent mode of a smoothed density."""
    width = max(1.0, np.ptp(y) * 1e-5)
    grid = np.linspace(y.min() - width, np.quantile(y, 0.98) + width, 192)
    density = np.exp(-0.5 * ((grid[:, None] - y) / width) ** 2).mean(axis=1)
    peaks, _ = find_peaks(density, height=0.25 * density.max())
    i = peaks[0] if peaks.size else np.argmax(density)
    shift = 0
    if 0 < i < len(grid) - 1:
        left, middle, right = density[i - 1 : i + 2]
        curvature = left - 2 * middle + right
        if curvature < 0:
            shift = np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)
    return grid[i] + shift * (grid[1] - grid[0])


def _summaries(x):
    """Return 24 noise-scaled measurements and the original noise scale."""
    diff = np.diff(x)
    diff -= np.median(diff)
    sigma = max(np.median(abs(diff)) / 0.6744897501960817 / np.sqrt(2), 1e-10)
    limit = 4 * sigma * np.sqrt(2)
    d = np.clip(diff, -limit, limit)
    corr = np.dot(d[:-1], d[1:]) / max(np.dot(d, d), 1e-20)
    rho = np.clip(1 + 2 * corr, 0, 0.85)
    y = (x - np.median(x)) / sigma
    q = np.quantile(y, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    values = list(y.mean() - q[:4])
    values.extend([q[7] - q[1], y.std(), np.maximum(y, 0).mean(), 1 / np.sqrt(1 - rho)])
    smooth = [gaussian_filter1d(y, width) for width in (1, 3, 6)]
    for z in smooth:
        values.extend([z.mean() - np.quantile(z, q) for q in (0.05, 0.1)])
        values.append(z.std())
    t = np.linspace(-1, 1, len(y))
    slope = np.dot(t, y - y.mean()) / np.dot(t, t)
    residual = y - slope * t
    values.extend(
        [
            residual.mean() - np.quantile(residual, 0.05),
            abs(slope),
            max(0, y.mean() - _mode(y)),
            (q[7] + q[1] - 2 * q[4]) / max(q[7] - q[1], 1e-8),
            (q[8] - q[4]) / max(q[4] - q[0], 1e-8),
        ]
    )
    values.extend(z.mean() - np.quantile(z, 0.01) for z in smooth[1:])
    return values, sigma


def elevation_inputs(x):
    """Combine the original and trend-corrected views of a percent ΔF/F trace."""
    original, sigma = _summaries(x)
    corrected, adjusted_sigma = _summaries(x - slow_trend(x))
    return np.r_[original, corrected, adjusted_sigma / sigma], sigma


def _network(values, model):
    """Evaluate one of the three calcium elevation networks."""
    f = values[model["retained_indices"]]
    z = (np.arcsinh(f) - model["center"]) / model["spread"]
    raw = f / model["rms"]
    weights = model["weights"]

    def linear(x, name):
        return np.einsum("i,oi->o", x, weights[name + ".weight"]) + weights[name + ".bias"]

    for name in ("net.0", "net.2"):
        z = linear(z, name)
        z *= expit(z)
    skip = np.einsum("i,oi->o", raw, weights["skip.weight"])
    return np.logaddexp(0, linear(z, "net.4") + skip).item()


class ActivityIndex:
    """Load once from a local v1.0.0 model directory, then call on one trace."""

    def __init__(self, directory):
        folder = Path(directory)
        params = json.loads((folder / "coefficients.json").read_text(encoding="utf-8"))
        if params["version"] != "1.0.0":
            raise ValueError("Expected v1.0.0 parameters")
        self.names = params["features"]
        self.weights = np.asarray(params["coefficients"], dtype=float)
        self.center = np.asarray(params["med"], dtype=float)
        self.scale = np.asarray(params["spread"], dtype=float)
        if len(set(self.names)) != 30 or self.weights.shape != (30,):
            raise ValueError("Expected 30 distinct inputs and 30 coefficients")
        if self.center.shape != (4,) or self.scale.shape != (4,) or np.any(self.scale <= 0):
            raise ValueError("Invalid scaling for the historical measurements")
        self.models = []
        for seed in (11, 29, 47):
            path = folder / "model" / f"dual_seed{seed}.json"
            model = json.loads(path.read_text(encoding="utf-8"))
            if model["seed"] != seed or model["input_features"] != 49:
                raise ValueError(f"Unexpected model in {path.name}")
            self.models.append(model)

    def __call__(self, raw, *, fps=2):
        inputs = measurements(raw, fps=fps)
        features, sigma = elevation_inputs(standardize(raw, fps=fps))
        elevation = sigma * np.mean([_network(features, m) for m in self.models])
        inputs["log_v5"] = np.log1p(elevation)
        historical = np.array([inputs[k] for k in HISTORICAL])
        scaled = 6 * np.tanh((historical - self.center) / (6 * self.scale))
        inputs.update(zip(HISTORICAL, scaled))
        if set(inputs) != set(self.names):
            raise ValueError("Unexpected feature names")
        score = np.dot([inputs[k] for k in self.names], self.weights)
        if not np.isfinite(score):
            raise ValueError("Invalid activity score")
        return float(score)
