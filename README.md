# Calcium activity index

Which of two recordings from the same neuron had more electrical spikes?

I built this index to rank two-minute calcium traces recorded at 2 Hz. My original R index combined four measurements with weights I chose by hand. For v1, I used simultaneous calcium and electrical recordings to learn how much weight to give different features of a trace.

**The biggest change was how the index handled sustained activity.** Adding a sustained rise to a noisy recording increased the score in **85.5%** of tests with v1 and **21.9%** with the original index. On electrical spike ordering, the two methods performed similarly.

![Four synthetic traces with the same noise. Rapid peaks, a mixed pattern and a sustained rise all increase the saved v1 score.](figures/traces.png)

Each row uses the same vertical scale. In this example the peaks rank highest, even though all three additions have equal area in raw fluorescence. The scores have an arbitrary zero, so negative values are fine. A score difference has no direct conversion to spikes per second.

## How it works

1. **Normalize each recording separately.** I use the 25th percentile of its raw fluorescence as F₀ and calculate percent ΔF/F as `100 × (F − F₀) / F₀`.
2. **Measure the trace.** [features.py](features.py) computes 29 measurements, including peak prominence, time above noise, rises and falls, and changes over several time scales. A separate model estimates calcium elevation from the original and detrended signals. Its output supplies the 30th input.
3. **Learn the order.** During training, the model compares pairs of recordings and learns to give a higher score to the one with more measured spikes. I also added known signals, noise and drift to copies of recordings to reward sensitivity to added activity and discourage sensitivity to artifacts.

[score.py](score.py) scores one trace at a time. It uses no cell type, treatment or paired baseline. An active baseline can rank highly on its own.

## Check against electrical recordings

I compared 1,537 pairs of equal-length recordings from 132 neurons. Each percentage is the average, across neurons, of how often the method ranked the recording with more spikes higher.

| Neurons | N | Positive area | Original R | v1 |
|---|---:|---:|---:|---:|
| All | 132 | 81.5% | 81.4% | 82.8% |
| Pyramidal | 117 | 83.0% | 82.7% | 84.7% |
| Interneurons | 15 | 70.5% | 71.0% | 68.0% |

The estimated gain over R was **1.42 percentage points** with a 95% interval from **−1.59 to +4.87**. Repeating model selection inside the training folds gave 81.3% versus 81.4% for R. I use v1 alongside the original analysis, especially given the weaker result in the small interneuron sample.

<details>
<summary>Training data, controls and uncertainty</summary>

- I averaged raw fluorescence in half-second bins and counted spikes over the same 120 seconds. The primary pool contained 667 GENIE windows and 77 Allen windows. Only GENIE contributed repeated windows from the same neuron. An additional 401 windows from CASCADE datasets DS09 and DS24–27 used supplied ΔF/F.
- I compared 144 settings and averaged three fits with different weights on high-spike-count pairs. Each combined a 30-input model and a six-input model. The four original measurements were area, amplitude, time above noise and event rate. Their old fixed weights do not enter v1. The calcium elevation input comes from three networks trained on simulated signals and controlled additions to real traces.
- The [ordering table](results/paired_order.csv) has one row per neuron, averaged over 20 grouped five-fold splits (seeds 83201–83220). All windows from one source group stayed in the same fold. I excluded 11 pairs with equal spike counts and gave tied predictions half credit. Positive area is the mean of the positive part of percent ΔF/F.
- I resampled the 29 source groups 10,000 times with seed 83359, keeping predictions fixed. Group labels can represent recording sessions where animal identity was unavailable. The interval omits model selection uncertainty.
- In [16 matched runs](results/controls.csv), random weights gave 48.7%, shuffling spike labels while retaining the signal and noise constraints gave 73.9%, and v1 gave 82.7%. These runs used the first 16 of the 20 splits.
- In the [repeated selection check](results/selection.csv), I reran the search within each outer training set. Six of 25 folds used the previous fit because no setting met the selection criteria. I had explored these datasets during development, so independent validation is still needed.

</details>

## What happens when the signal lasts longer?

The original moving baseline can follow a long rise upward. That leaves little signal above the baseline, even when the added fluorescence is substantial. I tested this by adding four patterns to the same noisy backgrounds.

![The v1 score rises more often for all four patterns. The largest differences occur for sustained and prolonged rises.](figures/signal_checks.png)

I used 264 backgrounds from 22 groups held out of fitting and screening, with five simulations per background. Each pattern added a mean signal of twice the estimated noise. The [counts](results/signal_checks.csv) measure how often the score increased. The 1,320 comparisons per pattern reuse the same 264 backgrounds.

**Slow drift is still difficult.** In a separate test, a gradual rise produced a larger score change than a slow, changing-frequency wave from another group only 50.2% of the time. Slow changes need a closer look at the underlying recording.

## Run

Use Python 3.9–3.12. The public demo regenerates the four synthetic traces and verifies their fingerprints before displaying saved predictions. The other scripts recompute the benchmark summaries and redraw both figures.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples.py
python analyze.py
python make_figures.py
python -m unittest -v
```

To inspect the measurements on an example, try this in Python.

```python
from examples import examples
from features import measurements

trace = examples()["Rapid peaks"]
print(measurements(trace))
```

**With local weights** you can score a new raw trace or recalculate the examples. The v1.0.0 parameter folder contains `coefficients.json` and three files in `model/` named `dual_seed11.json`, `dual_seed29.json` and `dual_seed47.json`.

```bash
python examples.py --weights /path/to/model-directory
```

To score the example above with the local parameters, use the same directory in Python.

```python
from score import ActivityIndex

index = ActivityIndex("/path/to/model-directory")
print(index(trace))
```

The public scripts cover preprocessing, scoring and analysis of saved results. Training data and model fitting stay local. The electrical comparison used 240 frames per recording. Other accepted lengths (202–361 frames) are extrapolations.

## Data and credit

- [CASCADE ground-truth collection](https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth) for GENIE and supplemental paired recordings. See [Zhang et al.](https://doi.org/10.1038/s41586-023-05828-9) and [Rupprecht et al.](https://doi.org/10.1038/s41593-021-00895-5).
- [Allen Institute optical and electrical calibration data](https://brain-map.org/our-research/circuits-behavior/ophys-ephys-calibration-data) for the additional raw GCaMP6 recordings. See [Huang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8060029/).

Background recordings for the signal tests came from Dr. Joseph Cichon's lab. This repository shares aggregate test counts, synthetic examples and summaries of the public electrical benchmark. Raw lab recordings, animal identifiers, treatment results and trained weights remain private.
