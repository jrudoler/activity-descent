# What did six Pearson flags mean?

The original evaluation asked whether a network's across-neuron alignment was unusually weak for ordinary or fixed-preconditioned gradient descent. It used 200 calibration and 200 evaluation networks, the full 64-unit last hidden layer, 32 output-error probes and the lower median Pearson coefficient across probes. The low-tail decision and its calibration were frozen in the [original protocol](CONFIRMATORY_PROTOCOL.md). The following diagnostic was designed after looking at the published scores and their paired distributions.

## Diagnostic and fresh simulation design

Recompute the archived coefficients from the stored gradients and activity changes. Inspect both the all-unit correlation and the correlation restricted to ReLU units active *before* the update. Compare the six weakly aligned GD networks to the other 194 on the number of active units, active-only alignment, and agreement with the exact first-order GD response. Inspect gate changes or directional errors before attributing weak correlations to finite learning rates. Compare the same measurements for mildly biased and completely random feedback. The randomized feedback matrices were fixed at initialization. Even a zero-random-component fixed feedback matrix may become stale as the forward weights train.

Use two distinct tests. For the presence of alignment, average the Pearson coefficients for the positive and negative versions of each of the eight basis probes, then perform an exact one-sided sign randomization across the eight axes, jointly flipping each pair. The null is invariance of the pair orientations to sign, conditional on their magnitudes. This is a designed orientation control, not a claim of independent neurons. For rule discrimination, keep the original calibration cohorts and one-sided 5% rule. Compare all-unit Pearson, active-only Pearson and a directed comparison when an independent candidate feedback matrix is available. For the latter, use only the 16 reserved mixture probes. On initially active units subtract the Pearson correlation with the true activity gradient from the correlation with the candidate gradient, averaging paired differences over probes. The candidate is fixed at the specified 10% feedback matrix of that network, including for GD and preconditioned controls. A control candidate uses a different random matrix of the same scale. The simulator reveals the actual rival for this comparison. Any biological application would have to specify it independently of the observed response.

Before computing the new scores, set aside 200 fresh networks with seeds 1700000–1700199, the same architecture, task generator and GD training schedule as the primary campaign. Test the fixed thresholds on this fresh cohort. Also vary the simulated fixed-feedback mixture from 0 through .10, .25, .50, .75 and 1 to diagnose where the generic Pearson screen loses power. No new cutoffs will be learned on these simulations. Counts across rules are paired by network. All results condition on this noise-free benchmark.

## A rival gradient available to the experimenter

After the eight-output comparison, specify a follow-up with a two-dimensional cursor. Train on the old decoder, then rotate its implemented output axes by +6° or −6° at the same checkpoint. Both the old and new activity gradients are known from the decoder and the assigned error. Both are available to the experimenter. Use 16 random unit output errors per rotation. Take the mean old-minus-new Pearson difference on the units active before teaching, averaging the two rotation signs per network. Compare against all-unit and active-only new-gradient correlation screens on the same probes. Test current-decoder GD, positive preconditioning, stale readout feedback with correct lower-layer feedback, and correct readout feedback with independently biased lower-layer feedback. For each condition add independent Gaussian activity-change noise at zero, one or three times the RMS of the full GD activity-change bank, paired across rules and independent across rotation signs. Recalibrate on 200 GD and preconditioned controls per noise level (seeds 1720000–1720199) and freeze the thresholds before evaluation on 200 new networks (1730000–1730199). The two rotations and all probes are restored-state interventions in simulation. Repeated probes within a network are not independent biological replicates.

## What the six flags actually measured

All 200 evaluation GD networks had positive network-level Pearson correlations. The minimum was .425, the median .636 and the maximum .765. The cutoff of .536 was the lower of two calibration cutoffs (.541 for ordinary GD, .536 for positive preconditioning). Six genuine GD networks fell below it. A 3% false-alarm rate is consistent with the nominal 5% procedure (Wilson 95% interval 1.4–6.4%). Flagging 6/200 is the expected kind of outcome when testing *departures* from GD. A test for the *presence* of alignment gave a different answer. All eight signed-axis pairs aligned in the downhill orientation in each of the 200 GD networks, so all 200 passed the one-sided axis-sign randomization test (p = 1/256 each). All 200 mild-feedback networks passed as well. With completely random feedback the corresponding number was 12/200.

I independently recomputed the scalar Pearson scores from each gradient and activity-change vector in the 20 primary CPU archive shards. The signs and the scores for all four audited rules matched the archive to within 2 × 10⁻¹². On a held-out mixture probe in 20 networks I also differentiated the squared output loss with PyTorch autograd, applied the resulting weight update and measured the new activities. The maximum absolute discrepancies were 8.4 × 10⁻¹⁷ for the activity gradient and 8.9 × 10⁻¹⁶ for the activity step. This check uses the network forward equations directly.

### Why the six genuine GD networks were low

The primary inference benchmark correlated over all 64 units in the last hidden layer. The manuscript's main sweep pooled active hidden units across layers and the two outputs. These populations, tasks and test statistics are different. An inactive ReLU can have a nonzero derivative of the loss with respect to its *activation* because changing that activation externally would affect the readout. Its incoming weights, however, cannot change its activation to first order while the gate is closed. In this regime a rough prediction is the negative gradient on open units and zero elsewhere. Even perfect alignment on every open unit can then give a moderate all-unit correlation.

| Quantity, median across networks | Six flagged GD networks | Remaining 194 |
| --- | ---: | ---: |
| Active units out of 64 | 19.5 | 28 |
| Fraction of squared gradient on active units | .265 | .424 |
| Pearson, all 64 units | .516 | .639 |
| Pearson, initially active units | **.988** | **.981** |
| Relative error of the full first-order GD prediction | 0.0000084 | 0.0000098 |

Across the 200 runs, the Pearson coefficient predicted by zeroing the gradient on closed units and keeping it exactly on open units correlated **.992** with the actual all-unit coefficient. Median absolute discrepancy was .011. None of the six flagged networks had a ReLU switch across the probe bank. The true first-order prediction had relative error below .000013 in all six. Seven *other* networks had a gate switch, with first-order error as high as .148 in one network. Finite steps can matter, but they do not explain the six here. The population size of 64 and this fixed cue matter for these numbers.

### Why mildly biased feedback passed the same test

The same six network seeds were flagged under 10% biased feedback. The median response moved only 7.24° away from the true GD activity update, using ordinary uncentered angles over all units. Bias lowered the scalar r in 163/200 matched networks, by a median .00375 (paired network-bootstrap 95% interval .00300–.00412 for the reduction). In contrast, the central half of GD coefficients spanned .601–.667. The GD and biased coefficients tracked each other across seeds with correlation .997. A threshold on r therefore mostly selected networks whose cue activated fewer units. Across independent networks, lower r ranked mild bias above GD with ROC area .520. Raising the threshold to the GD-only cutoff flagged 9 biased networks and 8 GD controls. Threshold choice alone offers little separation.

The mild rule used a norm-matched random feedback component mixed with transposed **initial** forward weights. The internal feedback stayed fixed during training. At zero mixture the new cohort already showed a 3.30° median change relative to current-weight GD because the internal forward weights had moved. At .10 mixture the new cohort's median angle was 7.26°. A 7° rotation of a vector initially pointing along the gradient changes its cosine by only about .008. This illustrates why a strong positive correlation can coexist with consequential directional error. It does not convert the uncentered bank angle into an exact Pearson decrement.

### Which fixes worked on fresh networks?

A global association and discrimination between two plausible gradients deserve separate scores. The table gives weak-alignment rejections out of 200 fresh networks per rule, with thresholds frozen on the archived calibration networks. The active cutoff was recalibrated for its new observation model. Active units were selected using only the pre-update response.

| Rule used for the probe step | All-unit median r | Active-unit median r | Weak alignment, all | Weak alignment, active |
| --- | ---: | ---: | ---: | ---: |
| Current GD | .636 | .983 | 5 | 5 |
| Fixed positive preconditioning | .630 | .973 | 8 | 9 |
| Fixed feedback, 0% random | .636 | .983 | 5 | 6 |
| 10% random | .633 | .979 | 5 | 6 |
| 25% random | .604 | .937 | 20 | **193** |
| 50% random | .452 | .700 | 193 | 200 |
| 75% random | .198 | .306 | 200 | 200 |
| 100% random | −.003 | −.011 | 200 | 200 |

When an independent 10%-mixture candidate was supplied, the mean paired difference in Pearson correlations on the 16 mixture probes distinguished all 200 fresh biased networks, with 5/200 GD and 9/200 preconditioned false alarms. Even using zero as the cutoff, all 200 fresh biased networks preferred the candidate and all 200 GD networks preferred the true gradient. The median advantage was +.00625 and −.00595, respectively. Replacing the supplied candidate with an independently drawn decoy reduced detection to 10/200 with 6/200 GD controls. Knowing *which direction* the rival predicts supplies important information. This benchmark grants access to the planted readout-feedback mapping and its clean restored-state responses. Its demonstrated specificity is limited to the specified rival.

### A two-dimensional test with two known gradients

With a known decoder and assigned squared-error loss, the gradient across recorded units is the transposed decoder applied to the error. Rotating the decoder makes two predictions for the same measured change. A learner up to date with the task should favor the new gradient. A learner still using the old readout for credit should favor the old gradient, provided that the activity response transmits enough of the discrepancy. The test used paired correlations per probe. Each network contributed one score using 16 error directions under each sign of the rotation.

| Noise SD relative to GD step RMS | Stale feedback flagged by weak all-unit r | Stale feedback flagged by old-minus-new r | Current GD falsely flagged by old-minus-new r | Preconditioned GD falsely flagged | Bias confined to a lower layer flagged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5/200 | **200/200** | 8/200 | 12/200 | 5/200 |
| 1 | 2/200 | **200/200** | 9/200 | 16/200 | 9/200 |
| 3 | 0/200 | **79/200** | 12/200 | 13/200 | 12/200 |

The calibrated cutoff for old-minus-new r can be negative because GD ordinarily favors the new readout. As a sensitivity check, require the old gradient actually to win as well as crossing the calibrated cutoff. With no noise that detected 200/200 stale cases and falsely labeled 0/200 for each control. At noise SD equal to the typical GD step RMS it detected **197/200** stale cases, with **4/200** GD, **9/200** preconditioned GD and **5/200** lower-layer-only controls. At three times that noise, the cutoff was already positive and the result stayed at 79/200. This extra zero floor was examined after the calibrated analysis. It has a direct interpretation for a future prospective test.

The comparison identifies one specified credit-direction error. It was largely insensitive to bias confined to an earlier layer. Response noise was independent Gaussian noise added to the *change*, and each intervention started from the same restored checkpoint. Neural recordings can have shared noise, drift, evolving weights and a partly learned decoder. The pre-update activation mask was exact in the simulations. In a recording, estimate cue responsiveness on independent baseline trials, retain the full-population analysis and check reliability across sessions. Selecting units by their observed change after teaching could create an apparent effect.

### Practical reporting changes

1. Report the distribution of raw Pearson r, the signed-error orientation control and the sampled unit population for the basic alignment claim. The 6/200 rejection count alone answers a different question.
2. Use a threshold calibrated for each population definition and assay. A larger r after removing closed gates is expected under this ReLU model. Quote power against a specified angular discrepancy alongside false alarms.
3. To distinguish close rules, predict two directions in advance and score both against the same held-out responses. In a decoder experiment compare old versus new gradients following both signs of a remap on matched cues, with independent baseline selection and delayed, feedback-free readout. Measure recording noise relative to the retained change. An alignment result concerns the specified objective and does not uniquely identify the synaptic algorithm.

### Reproduction

The original scores come from `data/generated/inference/confirmatory-v1/primary-{calibration,evaluation}-s*.{pt,json}`. The archive analysis verifies each tensor file against its saved SHA-256. The following commands use the project environment with one BLAS thread.

```sh
out=data/generated/inference/pearson-diagnosis
mkdir -p "$out"
python -m analysis.learning_rule_inference.pearson_diagnosis archive "$out/archive.csv"
python -m analysis.learning_rule_inference.pearson_diagnosis fresh "$out/fresh.csv"
python -m analysis.learning_rule_inference.pearson_summary "$out"
python -m analysis.learning_rule_inference.pearson_remap "$out/remap.csv"
```

The summary contains the rule-specific calibration cutoffs, ROC areas, paired bootstrap interval and all fresh-cohort decisions. The remap table includes the sign-floor sensitivity. The two full student CPU jobs (11470213 and 11470771) completed in 25 and 30 seconds, respectively. For the gate-only sensitivity, project each archived gradient onto the open coordinates by setting the closed coordinates to zero, then recompute the original all-unit coefficient. For the autograd cross-check, one forward pass on the saved checkpoint gives the squared error for output mixture 21 (zero-based index). Differentiating it with respect to the last hidden activities and all trainable weights independently recovers the archived gradient and step.
