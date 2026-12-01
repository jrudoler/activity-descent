# Does a neuron's influence on the rewarded cell predict how much it changes?

In 22 public optical BCI sessions from five mice, pretraining influence supplied little information about a neuron's later cue response beyond its distance, initial cue response, and cofluctuation with the rewarded cell. Adding influence improved prediction in one of the four mice unseen during development. The directly stimulated cell showed a large optical response when it was tested. The main limitation was estimating small changes in the other cells. [Frozen prospective protocol](OPTICAL_CREDIT_PROTOCOL.md) · [Data catalog](https://allenswdb.github.io/physiology/ophys/BCI/BCI-metadata.html)

## What this says about weight learning

The tested hypothesis makes a directional prediction: a cell whose stimulation drives the rewarded cell more strongly will increase its own cue-evoked activity more. This would be natural in a circuit where each recorded activity is independently adjustable with the same susceptibility and receives credit in proportion to its measured causal impact. It is a stronger hypothesis than ordinary gradient descent on synapses.

A two-cell example shows exactly what is missing. Suppose the rewarded signal is the sum of twice cell A's activity plus cell B's activity. Increasing A or B directly by one unit has effects of 2 and 1. Their activities on a particular cue are their incoming weights times presynaptic drives of 0.1 and 1, respectively. Starting at zero with a target of one, an ordinary squared-error gradient step on both incoming weights changes A by 0.02 times the learning rate and B by 1 times the learning rate. The cell with half the measured downstream influence changes **50 times as much**. A finite-difference check of the two weight derivatives reproduces these numbers. Downstream influence measures one part of the gradient. The task also selects which upstream synapses can express that gradient as activity. Recurrence adds further ways for multiple cells to change together.

A weak across-cell correlation therefore disfavours using a single indirect pulse response to forecast individual cue responses in these recordings. It leaves positive credit allocation with heterogeneous presynaptic drive, changing inputs, and noisy measurements viable. Even complete success on this prediction would be shared by any upstream controller that preferentially recruits influential cells. The stronger biological test randomizes the teaching signal and forecasts the sign and size of responses to **other** cues recorded without reward feedback. A test of a particular gradient hypothesis needs a specified objective, a controlled readout, and a model of which inputs or synapses can change.

## Prospective results

Every catalogued session had a stable conditioned cell, at least ten indirect targets with ten or more usable pulses each, and six or more eligible task trials in each end third. Of 1,429 indirect cell-session observations, 1,412 had finite task responses and covariates. Cells can recur between sessions. The independent generalization unit was the mouse. All per-cell ranks were computed within session. Training and scoring gave equal weight to sessions within mice and to mice in training. The test predicts relative ordering within a new session. Absolute changes and the session mean would require a different predictor.

| Held-out mouse | Sessions | Complete cell-session observations | Baseline R² | With influence R² | Gain in R², percentage points |
| --- | ---: | ---: | ---: | ---: | ---: |
| 731015, development mouse | 4 | 237 | −0.0337 | −0.0276 | +0.60 |
| 740369 | 5 | 297 | 0.0166 | 0.0155 | −0.11 |
| 754303 | 5 | 295 | −0.0094 | −0.0021 | +0.73 |
| 766719 | 3 | 145 | 0.0253 | 0.0191 | −0.62 |
| 767715 | 5 | 438 | 0.0105 | 0.0070 | −0.35 |

Across the four mice unseen in development the mean change in held-out R² was **−0.087 percentage points**. Across all five it was +0.051 points. All five training folds gave influence a positive coefficient. A raw within-session rank correlation looked more encouraging (median +0.115), but that quantity ignores the baseline predictors and animal generalization.

Indirect influence had a median split-half rank correlation of **0.224**, with 7/22 sessions above the prespecified descriptive threshold of 0.3. The median was 0.213 after removing the closest quartile, 0.101 in the later response window and 0.005 for the pre-pulse placebo. Median direct stimulation response was +3.37 ΔF/F across the eight sessions with a direct hit, positive in all eight. Pulse durations were 62–92 ms, with the shortest observed interval between stimuli 566 ms. The primary read window started about 120 ms after pulse onset and ended about 420 ms after onset. The laser and task coordinates coincided for the direct targets in all eight sessions.

The cue-locked change itself had median split-half correlation **0.066**. Three sessions exceeded 0.3, and just **one of 22** exceeded 0.3 on both measurements. That session's raw influence/change correlation was −0.298. This single observation cannot establish an inverse learning rule. The threshold serves as a precision diagnostic. All 22 sessions contributed to the primary result.

There are two distinct calibration needs. Optical stimulation can evoke different activity increments in different targeted cells. Dividing the readout response by an independently measured, reliable target-cell response would estimate transfer per unit of evoked activity. That calibration still leaves the susceptibility of the target cell to *weight updates during the cue* unknown. Matching presynaptic drive across conditions, or measuring how training on one cue transfers to another, addresses that second question. More pretraining laser repeats alone cannot solve it.

## Does changing the time of measurement matter?

A secondary check motivated by the original study examined the final second before recorded reward. In trials 1–10 and 31–40, the same successful, sufficiently long trials were used for reward and cue measurements. Twenty-one sessions passed. One session from mouse 740369 had only 31 trials. The conditioned cell's median activity-change rank against the indirect cells rose from the **36th percentile after the cue to the 64th percentile before reward**. Reward alignment produced the higher rank in 13/21 sessions. Scaling each cell by its pooled within-block variability gave the 38th and 63rd percentiles. This is partial task engagement with substantial mouse and session variation. The released subset, measurements, and comparator cells differ from the authors' principal analysis. [Reward check protocol](OPTICAL_REWARD_CHECK.md) · [Daie et al., original preprint](https://doi.org/10.64898/2026.03.03.709199)

Reward timing is itself a function of neural activity. In a second control I held the complete fluorescence traces and the set of trials identical, and changed only the offline criterion for marking a virtual reward. Across 21 sessions the conditioned cell's apparent change had a median rank at the **21st percentile**, reaching the bottom quartile in 13 and the top quartile in three. The median session contributed 32 identical trial pairs. The cue-locked change is exactly zero under this replay. This particular increase in the virtual threshold shifted the median in the opposite direction to the real reward-aligned rank. It demonstrates sensitivity to the choice of stopping time. It does not explain the real increase or estimate the thresholds the animals experienced. The task uses dynamically adjustable online thresholds. [Allen task documentation](https://allenswdb.github.io/physiology/ophys/BCI/BCI-stimuli.html)

The NWB trial table contained 1,976 trials. Of these, 1,689 had a finite positive reward time within the trial, 287 had missing reward times, and 270 of the latter carried a positive hit label. The remaining 17 lacked a finite hit label. All finite hit labels were positive. This makes the recorded-reward fraction an event-availability measure and limits performance claims. The median difference between the two ten-trial blocks was −0.10 in recorded-reward fraction and +2.04 s in latency among timed rewards. Neither provides independent evidence for improved performance across this catalogued subset. Trial frames were chronological in every session. The greatest discrepancy between frame-derived and stored trial duration was 21.2 ms.

To test the impact on credit prediction I repeated the full cue analysis using only trials with a recorded reward after the entire measurement window. One session then had five eligible late trials, leaving 21 sessions and 1,364 complete indirect cell-session observations. Added influence changed held-out R² by +0.181, +0.002, +0.264, −0.072, and −0.325 percentage points in the mouse order above. The mean change across the four mice unseen in development was **−0.033 percentage points**. Thus requiring positive evidence that the cue window preceded reward also gave negligible transfer. Job 11442004 aggregated this sensitivity analysis.

## What coupling could this pipeline see?

A conditional injection used the observed distribution of task changes and the two chronological repeat halves of each optical predictor. For each session fit the three baseline rank features to the real ranked outcome; keep that fitted component and independently shuffle its residuals across cells. Add a known multiple of the standardized optical-influence rank and rerank the synthetic outcome. Always predict with the first optical half. Train on other animals as before. This tests the analysis conditional on these animals and these measurements. Cell shuffles need not preserve spatial dependence or variability of a future animal.

We calibrated a one-sided improvement statistic on 2,000 null replicates, and evaluated every reported frequency on a separate 2,000. The held-out false-alarm rate of this particular surrogate was **6.25%**. Planting one-quarter of an outcome rank SD per optical rank SD using the **identical measurement** gave 100% detection. Planting that same association through the **other repeat half** reduced recovery to **51.1%**. At strengths 0.5 and 1.0 the independent-half recovery was **94.6%** and **100%**. These are optimistic for a relationship the optogenetic assay misses altogether and model-dependent for biological effect sizes. The calculation locates a substantial penalty for measurement error even when the downstream analysis is capable of detecting a strong reproducible signal.

## Reproduction and scope

The [22 processed asset versions](../analysis/learning_rule_inference/optical_sessions.json) are fixed. Use their keys in sorted order in `data/generated/inference/optical-cohort/sessions.txt` and copy the manifest there as `versions.json`. The local analysis environment uses NumPy, SciPy 1.17.0 and numcodecs 0.17.1. The Slurm launcher reads numerical chunks of public NWB-Zarr data into an ignored cache. Run `cluster/optical_credit.sbatch` with modes `credit`, `reward`, `replay`, and `timed`; run the last three after the primary cell tables exist. Generate the held-out results with `python -m analysis.learning_rule_inference.optical_prediction data/generated/inference/optical-cohort`. The same module can aggregate the `timed-only` subdirectory. The figure can be regenerated with `python -m analysis.learning_rule_inference.optical_figure data/generated/inference/optical-cohort`.

Primary protocol SHA-256 at collection: `164f77138134fa53f39e3295904c925adef58803929774a7c7f0473cd9d2010c`. The primary, reward-aligned, replay, and timestamp-restriction arrays were 11441339, 11441608, 11441696, and 11441890. Job 11441796 repeated the first 12 replay tasks to ensure all percentiles excluded nonfinite comparator cells. Job 11441915 ran the expanded conditional injection. All used the student CPU account. Generated data, intermediate summary tables and the figure are under `data/generated/inference/optical-cohort/`. The protocol, derived notes and analysis are local research material.

## All primary sessions

The two split-correlation columns compare disjoint estimates across indirect cells. The association column describes the unconditional relationship in the same session. The primary inferential comparison is the held-out mouse table above.

| Mouse | Session date | Indirect cells | Optical split correlation | Activity-change split correlation | Influence/change association |
| --- | --- | ---: | ---: | ---: | ---: |
| 731015 | 2025-01-10 | 39 | 0.006 | 0.115 | 0.130 |
| 731015 | 2025-01-24 | 50 | 0.280 | 0.212 | -0.002 |
| 731015 | 2025-01-28 | 50 | 0.281 | -0.037 | 0.201 |
| 731015 | 2025-01-31 | 100 | -0.037 | -0.326 | 0.100 |
| 740369 | 2025-01-09 | 50 | -0.060 | 0.328 | 0.090 |
| 740369 | 2025-01-13 | 51 | 0.790 | -0.086 | 0.136 |
| 740369 | 2025-01-24 | 50 | 0.248 | 0.342 | 0.141 |
| 740369 | 2025-01-30 | 49 | 0.289 | 0.250 | -0.319 |
| 740369 | 2025-02-03 | 99 | -0.017 | 0.183 | 0.070 |
| 754303 | 2025-01-22 | 50 | 0.411 | 0.048 | 0.147 |
| 754303 | 2025-01-23 | 49 | -0.258 | -0.051 | 0.133 |
| 754303 | 2025-01-27 | 50 | 0.060 | -0.087 | 0.346 |
| 754303 | 2025-01-29 | 50 | 0.301 | 0.071 | 0.175 |
| 754303 | 2025-01-31 | 99 | 0.199 | 0.272 | -0.060 |
| 766719 | 2025-01-22 | 50 | 0.448 | 0.413 | -0.298 |
| 766719 | 2025-01-23 | 48 | 0.350 | 0.230 | 0.285 |
| 766719 | 2025-01-27 | 50 | 0.353 | -0.029 | 0.006 |
| 767715 | 2025-01-31 | 50 | 0.177 | 0.061 | -0.013 |
| 767715 | 2025-02-03 | 98 | 0.053 | -0.055 | 0.162 |
| 767715 | 2025-02-06 | 99 | 0.037 | 0.058 | -0.036 |
| 767715 | 2025-02-10 | 99 | 0.868 | 0.286 | -0.220 |
| 767715 | 2025-02-17 | 99 | 0.086 | -0.047 | 0.136 |
