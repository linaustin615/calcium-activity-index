"""Measure the 29 direct inputs to the calcium activity index at 2 Hz.

The four historical measurements are returned before their fitted scaling.
The separate 30th input is computed in score.py using local parameters.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks


def standardize(raw, *, fps=2):
    """Convert one nonconstant raw fluorescence vector to percent ΔF/F."""
    values = np.asarray(raw)
    if fps != 2:
        raise ValueError("Expected fluorescence sampled at 2 Hz")
    if values.ndim != 1 or not 202 <= values.size <= 361:
        raise ValueError("Expected one trace of 202 to 361 frames, ideally 240")
    if values.dtype.kind not in "uif":
        raise ValueError("Expected real numeric measurements")
    values = values.astype(float, copy=True)
    if not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError("Each fluorescence trace must be finite and nonconstant")
    f0 = np.quantile(values, 0.25)
    if f0 <= 0:
        raise ValueError("The raw fluorescence 25th percentile must be positive")
    return 100 * (values - f0) / f0


def _positive(x):
    return np.maximum(x, 0)


def _noise(x):
    diffs = np.diff(x)
    mad = np.median(np.abs(diffs - np.median(diffs)))
    return max(1e-7, mad / (0.67448975 * np.sqrt(2)))


def _historical(x):
    """Measure event rate, amplitude, area and time above the noise floor."""
    windows = np.lib.stride_tricks.sliding_window_view(x, 61)
    cap = 0.5 * max(1e-8, np.median(np.abs(np.diff(x))) * 1.4826)

    def envelope(q):
        ref = np.pad(np.quantile(windows, q, axis=1), 30, mode="edge")
        ref = median_filter(ref, size=31, mode="nearest")
        for i in range(1, len(ref)):
            ref[i] = min(ref[i], ref[i - 1] + cap)
        return ref

    center = envelope(0.5)
    residual = x - center
    negative = -residual[residual <= 0]
    sd = max(
        1e-8,
        np.median(negative) * 1.4826 if negative.size else 0,
        np.median(np.abs(np.diff(residual))) * 1.4826 / np.sqrt(2),
    )
    z = (x - envelope(0.1)) / sd
    edges = np.diff(np.r_[0, (z > 3).astype(int), 0])
    runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    count = sum(stop - start >= 4 and (z[start:stop] - 3).sum() >= 2 for start, stop in runs)
    values = {
        "legacy_area": np.log1p(np.trapezoid(_positive(residual)) * 2 / len(x)),
        "legacy_amp": np.log1p(max(0, np.quantile(residual, 0.95))),
        "legacy_duration": np.mean(residual > sd),
        "legacy_events": np.log1p(count * 120 / len(x)),
    }
    return values, center


def _events(x, center, noise):
    """Summarize peaks and changes spanning 1, 4 and 12 seconds."""
    a = x - np.quantile(x, 0.25)
    smooth = gaussian_filter1d(a, 0.8)
    _, properties = find_peaks(smooth, prominence=2.5 * noise, distance=2, width=1)
    rise = np.diff(smooth)
    out = {
        "noise": np.log1p(noise),
        "peak_sum": np.log1p(properties["prominences"].sum() * 120 / len(x)),
        "fast_rise": np.log1p(_positive(rise).mean()),
        "rise_skew": np.tanh(rise / noise).mean(),
        "high_rises": np.log1p(max(0, np.quantile(rise, 0.975))),
        "local_occupancy": np.mean(smooth - center + np.quantile(x, 0.25) > noise),
    }
    for k in (2, 8, 24):
        change = np.abs(a[k:] - a[:-k])
        out[f"excursions{k}"] = np.log1p(_positive(change - 1.5 * noise).mean())
    out["mass8"] = np.log1p(_positive(smooth - gaussian_filter1d(smooth, 8)).mean())
    for k, name, floor in [(3, "prominence3", noise), (12, "curvature12", 0)]:
        bump = smooth[k:-k] - (smooth[: -2 * k] + smooth[2 * k :]) / 2
        out[name] = np.log1p(_positive(bump - floor).mean())
    return out


def _shape(x):
    """Measure the lower tail after removing a robust linear trend."""
    blocks = np.array([np.median(part) for part in np.array_split(x, 10)])
    i, j = np.triu_indices(10, 3)
    slope = np.median((blocks[j] - blocks[i]) / ((j - i) * 0.1))
    a = x - slope * np.linspace(-0.5, 0.5, len(x))
    a -= np.median(a)
    short = uniform_filter1d(a, 8)[4:-4]
    long = uniform_filter1d(a, 16)[8:-8]
    return {
        "bottom8": np.log1p(np.median(short) - np.quantile(short, 0.025)),
        "down8": np.log1p(max(0, np.max(short[:-8] - short[8:]))),
        "low16": np.log1p(np.median(long) - np.quantile(long, 0.075)),
    }


def _transitions(x):
    """Compare both sides of a change at several averaging widths."""
    a = x - np.median(x)
    cumulative = np.r_[0, a.cumsum()]
    out = {}
    for k in (4, 9):
        indices = np.arange(k, len(x) - k + 1)

        def flank(width):
            left = np.maximum(0, indices - width)
            right = np.minimum(len(a), indices + width)
            before = (cumulative[indices] - cumulative[left]) / (indices - left)
            after = (cumulative[right] - cumulative[indices]) / (right - indices)
            return after - before

        near, medium, far = flank(k), flank(4 * k), flank(9 * k)
        #require the same direction on short and long time scales
        stable = np.minimum(np.sign(near) * medium, np.sign(near) * far)
        step = _positive(np.minimum(stable, abs(near)) - 0.35 * abs(medium - near))
        if k == 4:
            out["step4"] = np.log1p(step.max())
        else:
            up = np.maximum.accumulate(np.where(near > 0, step, 0))
            down = np.maximum.accumulate(np.where(near < 0, step, 0)[::-1])[::-1]
            span = int(0.12 * len(a))
            out["both9"] = np.log1p(np.minimum(up[:-span], down[span:]).max())

    s = uniform_filter1d(a, 6, mode="nearest")
    edge = min(s[:12].mean(), s[-12:].mean())
    out["edge_low6"] = np.log1p(max(0, np.median(s[6:-6]) - edge))
    s = uniform_filter1d(a, 15, mode="nearest")
    edge = (s[:15].mean() + s[-15:].mean()) / 2
    out["edge_center15"] = np.log1p(max(0, np.median(s[15:-15]) - edge))
    return out


def _drift(x, noise):
    """Contrast slow variation with abrupt changes and short fluctuations."""
    fast, slow = gaussian_filter1d(x, 1.2), gaussian_filter1d(x, 13)
    span = np.ptp(np.quantile(slow, [0.05, 0.95]))
    cumulative = np.r_[0, x.cumsum()]

    def block_change(k):
        return (cumulative[2 * k :] + cumulative[: -2 * k] - 2 * cumulative[k:-k]) / k

    change = block_change(4)
    rise = max(0, change.max() - 1.7 * noise)
    fall = max(0, -change.min() - 1.7 * noise)
    edge = max(rise, fall)
    step = edge / (edge + span + noise)
    return {
        "slow_span": np.log1p(span),
        "soft_drift": np.log1p(span * (1 - step)),
        "abrupt": np.log1p(edge),
        "short_energy": np.log1p(np.sqrt(np.mean((fast - slow) ** 2))),
        "edge_balance": np.log1p(min(rise, fall)),
        "slope_sd": np.log1p(np.sqrt(np.mean(block_change(16) ** 2))),
    }


def measurements(raw, *, fps=2):
    """Return named trace measurements. No fitted parameters are required."""
    x = standardize(raw, fps=fps)
    noise = _noise(x)
    values, center = _historical(x)
    values.update(_events(x, center, noise))
    values.update(_shape(x))
    values.update(_transitions(x))
    values.update(_drift(x, noise))
    if not np.isfinite(list(values.values())).all():
        raise ValueError("The signal produced a nonfinite measurement")
    return {key: float(value) for key, value in values.items()}
