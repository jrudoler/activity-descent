"""Leave one mouse out when predicting changes in task-evoked activity."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def rank_scale(values):
    ranks = rankdata(values, axis=0)
    sd = ranks.std(axis=0)
    return (ranks - ranks.mean(axis=0)) / np.where(sd > 0, sd, 1)


def read_cohort(root):
    manifest = json.loads(Path(__file__).with_name('optical_sessions.json').read_text())
    measures, summaries = [], {}
    for name in manifest:
        directory = root / name
        summary = json.loads((directory / 'summary.json').read_text())
        summaries[name] = summary
        if summary['reason'] != 'ok':
            continue
        with (directory / 'cells.csv').open() as source:
            rows = list(csv.DictReader(source))
        keys = ('distance', 'early_tuning', 'coactivity', 'influence', 'a', 'b', 'change')
        array = np.array([[float(row[key]) for key in keys] for row in rows])
        array = array[np.isfinite(array).all(axis=1)]
        summary['complete_cells'] = len(array)
        if len(array) < 10 or np.ptp(array[:, -1]) == 0:
            summary['prediction_exclusion'] = 'fewer than ten complete cells or constant endpoint'
            continue
        measures.append((name.split('_')[1], name, rank_scale(array)))
    return measures, summaries


def design(measures):
    animals = np.array([m for m, _, x in measures for _ in x])
    session_names = np.array([s for _, s, x in measures for _ in x])
    ranks = np.vstack([x for _, _, x in measures])
    weights = np.empty(len(ranks))
    sessions = []
    for mouse, name, group in measures:
        take = np.flatnonzero(session_names == name)
        sessions.append(take)
        session_count = len(set(session_names[animals == mouse]))
        weights[take] = 1 / (session_count * len(group))
    return animals, sessions, ranks, weights


def leave_mouse_out(design_matrix, outcomes, animals, weights):
    """Give each session equal weight within animal, each training mouse equal total weight."""
    estimates = []
    for mouse in sorted(set(animals)):
        test = animals == mouse
        train = ~test
        xtrain, xtest = design_matrix[train], design_matrix[test]
        wt = np.sqrt(weights[train, None])
        coefficients = np.linalg.pinv(wt * xtrain) @ (wt * outcomes[train])
        errors = outcomes[test] - xtest @ coefficients
        variance = weights[test] @ (outcomes[test] ** 2)
        score = 1 - (weights[test] @ (errors ** 2)) / variance
        estimates.append((mouse, score, coefficients[-1]))
    return estimates


def models(features, influence, outcomes, animals, weights):
    baseline = leave_mouse_out(features, outcomes, animals, weights)
    augmented = leave_mouse_out(np.column_stack([features, influence]), outcomes, animals, weights)
    return [(m, base, aug, aug - base, beta)
            for (m, base, _), (_, aug, beta) in zip(baseline, augmented, strict=True)]


def injection(measures, repetitions, seed):
    """Condition on these mice and their measured ranks, with randomized within-session residuals."""
    animals, sessions, ranks, weights = design(measures)
    features, first, second, y = ranks[:, :3], ranks[:, 4], ranks[:, 5], ranks[:, -1]
    rng = np.random.default_rng(seed)
    surrogate = np.empty((len(y), repetitions))
    for take in sessions:
        x = features[take]
        fitted = x @ np.linalg.lstsq(x, y[take], rcond=None)[0]
        residuals = y[take] - fitted
        shuffles = np.argsort(rng.random((len(take), repetitions)), axis=0)
        surrogate[take] = fitted[:, None] + residuals[shuffles]

    def evaluate(strength, source):
        outcome = surrogate + strength * source[:, None]
        for take in sessions:
            outcome[take] = rank_scale(outcome[take])
        estimates = models(features, first, outcome, animals, weights)
        # The positive-slope constrained model equals the baseline when the slope is negative.
        return np.mean([np.where(beta > 0, gain, 0)
                        for m, _, _, gain, beta in estimates if m != '731015'], axis=0)
    scores = {}
    # Separate columns for the null threshold and for every reported recovery rate.
    midpoint = repetitions // 2
    null = evaluate(0, second)
    threshold = np.quantile(null[:midpoint], .95)
    scores['null_cutoff'] = float(threshold)
    scores['replicates_per_rate'] = repetitions - midpoint
    scores['specific_null_false_alarm'] = float(np.mean(null[midpoint:] > threshold))
    for label, source in [('identical_measurement', first), ('independent_repeat_half', second)]:
        scores[label] = {str(beta): float(np.mean(evaluate(beta, source)[midpoint:] > threshold))
                         for beta in (.25, .5, 1.)}
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--replicates', type=int, default=4000)
    args = parser.parse_args()
    measures, summaries = read_cohort(args.root)
    animals, _, ranks, weights = design(measures)
    fits = models(ranks[:, :3], ranks[:, 3], ranks[:, -1:], animals, weights)
    results = []
    for mouse, base, aug, gain, beta in fits:
        results.append(dict(mouse=mouse, sessions=sum(m == mouse for m, _, _ in measures),
                            cells=int((animals == mouse).sum()), baseline_r2=float(base[0]),
                            augmented_r2=float(aug[0]), incremental_r2=float(gain[0]),
                            trained_influence_slope=float(beta[0])))
    output = dict(held_out=results, sessions=summaries, injection=injection(measures, args.replicates, 591172))
    target = args.root / 'cohort-results.json'
    target.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({key: output[key] for key in ('held_out', 'injection')}, indent=2))


if __name__ == '__main__':
    main()
