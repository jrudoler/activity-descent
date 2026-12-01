# What a cerebellar intervention reveals about a motor cortical learning signal

Before a macaque reached, the motor cortical population responded differently to an upcoming force field depending on the state of the cerebellar pathway. In the released three-dimensional projection the field response turned **93.6°**. A scalar change of learning rate acting along a fixed cortical response direction cannot reproduce these two mean vectors. Ordinary gradient descent on one weight can reproduce both exactly if the pathway changes how that weight affects recorded activity. The two explanations make different predictions if the pathway state can be varied separately during learning and testing. [Study](https://doi.org/10.1038/s41467-025-57832-4) · [Source data](https://pmc-oa-opendata.s3.amazonaws.com/PMC11910607.1/41467_2025_57832_MOESM4_ESM.zip) · [Analysis specification](PATHWAY_TEST.md)

## A decoder that worked within a condition failed across conditions

Within each pathway condition I subtracted the average no-field activity from the average field activity. This removes any baseline shift shared by field and no-field trials. I estimated the direction on half the reconstructed trial slots and tested whether field trials ranked above no-field trials on the remaining slots. An area under the ROC curve (AUC) of 0.5 is chance. Cross-context AUC measures whether the *same direction* predicts a field in the other condition. [Source notebook and methods](https://github.com/kadmon-lab/cortico-cerebellar-pathway/tree/2e7c13c174525e605cbf13c9184a99ee3ec06dff)

| Time relative to Go | Field response size, intact / disrupted | Angle between responses | Within-context AUC, intact / disrupted | Cross-context AUC, intact→disrupted / reverse |
| --- | ---: | ---: | ---: | ---: |
| −600 to −300 ms | 6.58 / 5.61 | 105.4° | .920 / .905 | .305 / .325 |
| −450 to −150 ms | 8.20 / 8.54 | 102.3° | .970 / .955 | .320 / .330 |
| **−300 to 0 ms** | **9.44 / 11.41** | **93.6°** | **.970 / 1.000** | **.465 / .495** |
| +100 to +400 ms | 12.55 / 13.01 | 73.4° | 1.000 / 1.000 | .810 / .825 |

Sizes are in the published component units. Rows above use interleaved halves. At −300 to 0 ms a common positive direction, fitted jointly to both training contrasts, had a held-out squared error of 43.3% of the error from predicting zero field response. Allowing one direction per context reduced it to 4.7%. Splitting the first ten and last ten slots instead gave 79.0% and 22.7%. The earlier windows reduce possible contamination by smoothing across Go. Movement has its own coordinate basis. Angles within each epoch are meaningful. The behavioral error sensitivity reported in the source workbook fell from .258 to .201 with disruption (22% relative decrease). Both early-error and maximal-error learning indices at the fourth ten-trial bin were also smaller during disruption. A larger preparatory field contrast can accompany worse behavioral adaptation.

The experimental unit limits the circuit inference. The archived four-condition array supplies one set of coordinates per epoch. The authors recorded one to four neurons per session and assembled responses across sessions and reach targets. The projection used data from the same conditions. Holding out reconstructed rows tests the stability of a contrast inside that representation. It does not give independent replication across animals or an out-of-session prediction. The pathway intervention occurred in blocks with a fixed order and washouts. Acquisition, expression, and time within the experiment covary. The angles are between condition means and do not describe a trajectory of synaptic change.

## How much rotation was detectable?

I kept the residual three-dimensional vectors from each measured condition and added synthetic responses of known direction. I varied the second response size, the direction of rotation, and how neighboring reconstructed rows were sampled. A single threshold was fixed on separate aligned controls across all nine combinations of gain and resampling. The criterion was the advantage of two directions over the best positive common direction on held-out contiguous halves. There were 2,000 fresh datasets per table cell per resampling assumption. The ranges span independent rows, independently sampled blocks of four, and blocks sharing the same starts across conditions.

| Second response size / first | False alarms at 0° | 15° recovered | 30° recovered | 45° recovered | 60° recovered | 90° recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 1.7–4.7% | 6–9% | 27–29% | 55–62% | 78–83% | 88–91% |
| **1.21, as observed** | **0.05–1.2%** | **5–8%** | **56–61%** | **94–97%** | **>99%** | **100%** |
| 2.00 | 0% | <1% | 32–34% | 93–94% | >99% | ≥99.9% |

The measured advantage was .563 on a scale where 1 is the held-out energy of both contrasts. The worst-case control cutoff was .042. This calculation measures resolution conditional on the deposited signals, residuals, and projection. New animals, an independently fitted basis and variation across sessions could substantially change it. The calibration supports a coarse rotation assay. A failure to detect a 15° change here carries little information. [Reproduce the measurement and sensitivity figure](../analysis/learning_rule_inference/pathway_figure.py)

## Did the animal simply aim in a different direction?

The authors released separate target-plane reconstructions for monkeys P and S. I asked whether the preparatory shift tracks the sign of the force field and whether that shift grows with practice. For each common target I compared the tangential component of the neural angle for the two field directions. The score is half their difference, bounded by −1 and +1. A common rotation in the same direction for both fields contributes zero. The estimates below weight targets and eligible slots equally, using each animal's original preparation window and the correct radius for each condition. The six targets available for both animals and both signs were 2, 3, 4, 6, 7 and 8.

| Animal | All chronological slots, intact / disrupted | Disrupted, first → last 8 chronological slots | Disrupted, first → last 8 error-ranked slots |
| --- | ---: | ---: | ---: |
| P | .056 / .084 | .143 → .074 | −.050 → .127 |
| S | .012 / .184 | .183 → .198 | .278 → .195 |

Monkey S showed a larger signed response under disruption at all six targets. In P the change had opposite signs at different targets. Keeping weak-radius measurements gave intact/disrupted scores of .044/.066 for P and .006/.177 for S. A common window ending 150 ms before Go gave .051/.071 in P and .007/.195 in S with the radius filter. On the paper's two inter-joint targets, 4 and 8, the disrupted chronological contrast *rose* from −.029 to .153 in P and *fell* from .223 to .157 in S. Both target selection and ordering matter. The arrays ordered by maximum trajectory error support a relationship with performance. They cannot establish when a strategy appeared. Direction-specific preparation remains a plausible explanation, particularly in S. Neither these data nor the recorded preparatory axes measure the animal's intended aim independently.

I also checked the public angular plotting helper. While accumulating ordinary-field angles it uses earlier radii from the disrupted condition and appends the first time bin twice. In a common −500 to −150 ms window, using the correct radius changed inclusion for 2,169 of 10,605 entries present under either mask in P and 2,928 of 10,366 in S. With the same repeated first bin and entry weighting, the intact pooled signed score changed from .068 to .042 in P and from .020 to .007 in S. The animal table above averages within each slot and includes each time bin once. The mask observation concerns the released helper at the linked revision. It does not establish which revision produced a published panel. [Public plotting helper](https://github.com/kadmon-lab/cortico-cerebellar-pathway/blob/2e7c13c174525e605cbf13c9184a99ee3ec06dff/functions.py#L616-L684)

A separate eight-target no-field reconstruction tested whether a general change in excitability could predict the pathway effect on an unseen target. In the first three pre-Go components an offset learned on seven targets left 2.95% of the held-out shift energy unexplained. Adding a common gain left 0.65%. In ten components those errors were 51.0% and 32.5%. A target-angle harmonic left 1.29% and 44.5%, respectively. A simple offset and gain explain much of the no-field perturbation in the leading components. The field-by-pathway interaction above already subtracts these context baselines. The two releases use different representations.

## Two mechanisms that agree on everything measured in the primary contrast

In the first model a signed teaching pulse stores one of the observed cortical vectors, depending on the pathway during teaching. The same stored vector appears on a subsequent probe in either pathway state. In the second model a single weight changes by ordinary squared-error gradient descent. The pathway sets the sensitivity of the recorded activities to that weight. Both models reproduce the two measured vectors to numerical precision under the block design. This is an existence check, not a fit to individual trials or evidence that an animal uses either model.

To reproduce the calculation, let the fixed scalar output read the activity along the unit bisector `d` of the measured vectors `r₀, r₁`. Both improve that chosen output. In context `i` let the activity caused by a unit weight change be `jᵢ = rᵢ / sqrt(d · rᵢ)`. A unit-error gradient step changes the weight by `d · jᵢ`. On a subsequent context-`p` probe the activity change is `jₚ (d · jᵢ)`. In the same context this equals the observed `rᵢ` exactly. The readout was chosen after seeing the contrasts. It is a demonstration of ambiguity in the absence of an independently known objective.

| Pathway at teaching → pathway at probe | Stored-direction model | One-weight gradient model |
| --- | --- | --- |
| Intact → intact | Intact direction, size 9.44 | Same |
| Disrupted → disrupted | Disrupted direction, size 11.41 | Same |
| **Intact → disrupted** | **Intact direction, size 9.44** | **Disrupted direction, size 10.38** |
| **Disrupted → intact** | **Disrupted direction, size 11.41** | **Intact direction, size 10.38** |

The two unmeasured conditions give a **93.6° disagreement** about which neurons change together. This supplies an experimentally consequential prediction. The magnitudes in this table inherit the block contrasts. A single-trial effect could be much smaller and needs its own pilot.

**Decisive measurement for these two accounts.** Randomize signed teaching pulses at matched cues. Vary pathway state independently at teaching and at a later, feedback-free probe. Within each probe state, subtract a matched zero-error trial, estimate both signs, and monitor upstream input and baseline movement preparation. Freeze the two reference directions in independent sessions. Predict held-out signed changes in the crossed conditions for new sessions and animals. A probe-state rotation after identical teaching supports a contribution from expression. A retained teaching-state rotation at a common probe supports a contribution from the update or a persistent internal context. A mixture is identifiable as such only to the extent that the design can estimate both contributions. An independent check that the pathway state recovers between teaching and testing is essential. Establish the single-trial effect, its latency, and its detection limit before committing to a crossover.

Direct evidence that such a confound is biologically plausible also exists in cerebellar recordings. Junker and colleagues found that randomized errors in a preceding saccade were still represented in climbing-fiber activity before the subsequent movement. Medina and Lisberger found that a complex spike on a pursuit learning trial predicted a timed depression of the recorded Purkinje cell's simple-spike response on the next trial. These published findings make measuring both incoming teaching activity and subsequent neural response a practical comparison. Event-conditioned associations can still reflect shared input. [Junker et al.](https://doi.org/10.1371/journal.pbio.2004344) · [Medina and Lisberger](https://doi.org/10.1038/nn.2197)

A [reanalysis of the saccade source data](CEREBELLAR_HISTORY.md) measures the signed carry-over in both spike types and the ability to read it from a single trial. It also checks whether the two files can support a trial-matched test of the link between them.

## Reproduction

Download the linked publisher archive to `data/generated/inference/cortical-input/source-data.zip`. SHA-256 is `f0c8c646a6da0548be7532047900cee2e37ef83ae496cd62a4006427f5c77411`. Run from the analysis repository with NumPy and Matplotlib installed.

```sh
dest=data/generated/inference/cortical-input
python -m analysis.learning_rule_inference.pathway_contrast "$dest/source-data.zip" "$dest/comparison.json"
python -m analysis.learning_rule_inference.pathway_aim "$dest/source-data.zip" "$dest/aim.json"
OPENBLAS_NUM_THREADS=1 python -m analysis.learning_rule_inference.pathway_resolution "$dest/source-data.zip" "$dest/resolution.json"
python -m analysis.learning_rule_inference.pathway_crossover "$dest/source-data.zip" "$dest/crossover.json"
python -m analysis.learning_rule_inference.pathway_figure "$dest"
```

The one-axis fit was independently checked against direct singular-vector fitting on 500 random examples, offset and rotation invariance, aligned and orthogonal noiseless controls, and the contiguous-fold statistic computed by the descriptive analysis. The archive exposes individual targets, slots and animals for the aiming summary. All these results used CPU only.
