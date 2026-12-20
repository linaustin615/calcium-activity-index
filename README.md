# Calcium activity index

**Which of two recordings from the same neuron had more electrical spikes?**

I built this index to rank two-minute calcium recordings at 2 Hz. My original R index used four measurements with weights I chose by hand. For v1, I learned the weights from recordings where researchers measured calcium fluorescence and electrical spikes at the same time.

![Three recordings of one jGCaMP8f neuron. Windows with 15, 25 and 124 measured spikes receive increasing held-out scores of −0.759, −0.541 and +0.589.](figures/paired_recordings.png)

The orange bars are spikes measured with an electrode. The model sees only the teal calcium trace. In this [GENIE example][ds30], the three scores follow the spike counts in all 20 held-out splits. Negative scores are valid because the scale has an arbitrary zero. A score difference has no direct conversion to spikes per second.

Averaged across neurons, **v1 ranked 82.8% of pairs correctly versus 81.4% for R**. The difference was uncertain. The clearest improvement came when I added sustained fluorescence to a trace. The score went up in **85.5%** of tests with v1 and **21.9%** with R.

[Training](#how-i-trained-the-index) · [Datasets](#electrical-training-data) · [Electrical benchmark](#check-against-electrical-recordings) · [Signal and noise tests](#signal-and-noise-tests) · [Run](#run)

## How I trained the index

![One joint fit combines three goals. Rank measured spike counts correctly, respond to added calcium signals and limit movement under added artifacts.](figures/training.png)

### 1. Align the calcium and electrical recordings

I averaged fluorescence in half-second bins and counted electrical spikes over the same 120 seconds. Each window supplied 240 calcium measurements and one total spike count. For the first and last windows above, the goal is to **rank the window with 124 spikes above the one with 15**. The model learns the order without having to predict individual spike times.

### 2. Describe the shape of each trace

For raw fluorescence, I use each recording’s own 25th percentile as F₀ and calculate percent ΔF/F as `100 × (F − F₀) / F₀`.

- [features.py](features.py) computes **29 measurements**. These include the original four (area, amplitude, duration and event rate), plus measurements of noise, peak prominence, abrupt changes, slow variation and whether a rise returns toward baseline.
- I trained three neural networks to estimate average calcium elevation using simulated signals and controlled changes to real recordings. Each network reads **49 measurements** from the original and detrended traces. I kept those networks fixed and used their combined, log-transformed estimate as **one more input**, bringing the total to **30**.

### 3. Fit the ranking and noise controls together

For each pair, I compared the two sets of features and fit a weighted sum that favors the recording with more spikes. The fit used repeated recordings from the same neuron and comparisons across neurons. I also made controlled changes to copies of real calcium recordings.

| Change to a recording | What the training objective rewards |
|---|---|
| Add brief peaks, mixed patterns or a sustained rise | A higher score than the original |
| Add noise, bleaching or slow drift | A score close to the original |
| Add signal on one background and noise alone on another | A larger change for the added signal |

The model learns these responses alongside electrical ordering in one fit. It doesn’t assign a “clean” or “noisy” label to a recording. Once trained, [score.py](score.py) scores one trace independently, without a paired baseline, electrical recording, treatment or cell-type label.

<details>
<summary>How I selected the final weights</summary>

I compared 144 settings across three grouped five-fold splits. The screen checked electrical ordering, including interneurons and pairs where peak count and time spent continuously above the noise threshold favored opposite recordings, plus responses to mixed and sustained additions. Six settings passed. I averaged the three that explicitly penalized changes caused by slow waves of varying frequency.

Each fit combined a full 30-input model and a compact six-input model in equal proportions. The compact model used the four original measurements, a noise estimate and the neural networks’ elevation estimate. The fits differed in how strongly they weighted pairs with high total spike counts. I scaled each combined fit by the interquartile range of its training scores before averaging. The final result is one set of coefficients. The fixed R weights never enter the score.

I used 360 background traces for fitting, 200 for screening and 264 from separate source groups for the signal tests. Earlier development had examined these data. A fully independent validation set is still needed.

</details>

## Electrical training data

I used **1,145 two-minute windows** with simultaneous calcium and electrical measurements. One neuron can contribute multiple windows. The table counts only recordings that entered the model.

| Source | Calcium recordings | Windows | Neuron IDs |
|---|---|---:|---:|
| GENIE via CASCADE [DS28][ds28] | XCaMP-Gf | 18 | 8 |
| GENIE via CASCADE [DS29][ds29] | jGCaMP7f | 65 | 22 |
| GENIE via CASCADE [DS30][ds30] | jGCaMP8f | 140 | 36 |
| GENIE via CASCADE [DS31][ds31] | jGCaMP8m | 191 | 42 |
| GENIE via CASCADE [DS32][ds32] | jGCaMP8s | 184 | 39 |
| GENIE via CASCADE [DS33][ds33] | Putative interneurons, multiple indicators | 69 | 17 |
| [Allen Institute, Dataset I][allen] | High zoom, GCaMP6f and GCaMP6s | 77 | 77 |
| **Primary pool** | **Raw fluorescence** | **744** | **241** |
| CASCADE [DS09][ds09] | GCaMP6f, mouse visual cortex | 33 | 7 |
| CASCADE [DS24][ds24] | GCaMP6f, PV in vitro | 89 | 13 |
| CASCADE [DS25][ds25] | GCaMP6f, SST in vitro | 155 | 17 |
| CASCADE [DS26][ds26] | GCaMP6f, VIP in vitro | 110 | 11 |
| CASCADE [DS27][ds27] | GCaMP6f, PV in vivo | 14 | 4 |
| **Supplemental pool** | **Supplied ΔF/F** | **401** | **52** |

The 667 GENIE windows and 77 Allen windows supplied raw fluorescence. I used the 401 supplemental windows separately, converting their supplied fractional ΔF/F to percent. Only GENIE contributed repeated recordings to the primary within-neuron benchmark.

## Check against electrical recordings

I compared **1,537 pairs from 132 neurons** with unequal spike counts. For each neuron, I calculated how often the recording with more spikes ranked higher. I then averaged those rates equally across neurons.

| Neurons | N | Positive area | Original R | v1 |
|---|---:|---:|---:|---:|
| All | 132 | 81.5% | 81.4% | 82.8% |
| Pyramidal | 117 | 83.0% | 82.7% | 84.7% |
| Interneurons | 15 | 70.5% | 71.0% | 68.0% |

The estimated gain over R was **1.42 percentage points** with a 95% interval from **−1.59 to +4.87**. Repeating the model search inside the training folds gave 81.3% versus 81.4% for R. I keep the original comparison visible, especially given the weaker result on interneurons.

![Two public GENIE recording pairs with similar positive area. In pair A only v1 correctly orders 34 and 44 spikes. In pair B only R correctly orders 255 and 378 spikes.](figures/disagreements.png)

In **pair A**, the tallest peak occurs in the recording with fewer spikes. In **pair B**, v1 gives a slightly higher score to the recording with 255 spikes, missing the one with 378. I selected one disagreement in each direction to show how similar overall fluorescence can accompany different spike counts. Compare scores within each method because their scales differ.

<details>
<summary>How I checked the rankings and selected the examples</summary>

- The [ordering table](results/paired_order.csv) has one row per neuron, averaged over 20 grouped five-fold splits (seeds 83201–83220). I kept each source group together, excluded 11 pairs with equal spike counts and gave tied predictions half credit. Positive area is the mean positive part of percent ΔF/F, with negative samples set to zero.
- I resampled 29 source groups 10,000 times with seed 83359, keeping predictions fixed. GENIE groups use subject or session prefixes. This interval omits model selection uncertainty.
- In [16 matched runs](results/controls.csv), random weights gave 48.7%, shuffling spike labels while keeping the signal and noise constraints gave 73.9%, and v1 gave 82.7%. These runs used the first 16 splits.
- In the [repeated selection check](results/selection.csv), I reran the search inside each outer training set. Six of 25 folds used the previous fit because no setting met the criteria.
- For the opening example, I sorted [DS30][ds30] neurons with at least three distinct spike counts by their spike-count range. I chose the 10th of 20. The [DS32][ds32] and [DS30][ds30] comparisons above show the closest positive-area match for each winner among consistent disagreements with opposing peak counts and durations and at least ten spikes separating the windows. The figures show mean held-out scores across the 20 splits.

</details>

## Signal and noise tests

The original moving baseline can follow a long rise upward, leaving little signal above the baseline. To test this, I added four patterns to 264 background recordings from 22 groups, with five simulations per recording. Each addition had a mean amplitude of twice the recording’s estimated noise.

![The score increased after a sustained addition in 85.5% of v1 tests versus 21.9% with R. Rapid peaks increased it in 93.3% versus 90.6%.](figures/signal_checks.png)

These [counts](results/signal_checks.csv) measure sensitivity to a known addition. Each pattern reuses the same 264 backgrounds. The 1,320 comparisons per pattern cannot tell us how often an artifact alone would raise the score.

### What did the training choices change?

I refit the model with one part of the training objective removed at a time.

| Training setup | Correct electrical order | Score rose with a sustained addition |
|---|---:|---:|
| Full v1 | 82.8% | 85.5% |
| Remove the reward for added signals | 83.9% | 37.0% |
| Remove the noise and drift penalties | 80.6% | 86.4% |

Without the signal reward, the model did slightly better on electrical ordering but missed most sustained additions. Keeping the artifact penalties reduced the typical score change from a simulated slow wave by **56%** compared with the fit without penalties. The full model was more sensitive to white noise in that same comparison.

![Six synthetic variations on one background. A sustained rise changes the score by +0.236 and a slow wave changes it by +0.169.](figures/artifacts.png)

The gray trace is identical in all six panels. In this example a slow wave raised the score by 0.169, compared with 0.236 for a sustained rise. Across the separate drift test, a simulated gradual rise beat a changing-frequency wave from another source group only **50.2%** of the time.

<details>
<summary>Supplementary traces and artifact measurements</summary>

![Four synthetic traces on a common scale. With equal amounts of added fluorescence, rapid peaks rank above the mixed pattern and the sustained rise in this example.](figures/traces.png)

The three additions have equal area in raw fluorescence and share the same synthetic noise. Their scores differ because the index also uses timing and shape. Each trace gets its own F₀.

For the artifact check I divided each absolute score change by that model’s interquartile range on the unmodified backgrounds. I took the median across backgrounds, then averaged the medians from three draws. Smaller values indicate less movement.

| Added artifact | Without artifact penalties | Full v1 |
|---|---:|---:|
| Slow wave | 0.145 | 0.063 |
| Slow hump | 0.222 | 0.086 |
| Correlated noise | 0.119 | 0.088 |
| White noise | 0.064 | 0.091 |

</details>

## Run

Use Python 3.9–3.12. The public demo regenerates the four synthetic traces and verifies their fingerprints before displaying saved predictions. The other scripts recompute the main benchmark summaries and redraw the equal-area demonstration and signal-addition chart. The paired recordings, training diagram, disagreements and artifact examples are static figures.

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

Background recordings for the signal tests came from Dr. Joseph Cichon's lab. The figures use public GENIE recordings and synthetic examples. Only aggregate results from lab recordings appear here. Raw lab recordings, animal identifiers, treatment results and trained weights remain private.

[ds28]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS28-XCaMPgf-m-V1
[ds29]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS29-GCaMP7f-m-V1
[ds30]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS30-GCaMP8f-m-V1
[ds31]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS31-GCaMP8m-m-V1
[ds32]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS32-GCaMP8s-m-V1
[ds33]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS33-Interneurons2023-m-V1
[ds09]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS09-GCaMP6f-m-V1
[ds24]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS24-GCaMP6f-m-PV-V1
[ds25]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS25-GCaMP6f-m-SST-V1
[ds26]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS26-GCaMP6f-m-VIP-V1
[ds27]: https://github.com/HelmchenLabSoftware/Cascade/tree/5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299/Ground_truth/DS27-GCaMP6f-m-PV-vivo-V1
[allen]: https://brain-map.org/our-research/circuits-behavior/ophys-ephys-calibration-data
