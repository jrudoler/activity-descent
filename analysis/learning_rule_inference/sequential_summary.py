"""Calibrate the two sequential-probe readouts on independent simulated sessions."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import ceil, sqrt
from pathlib import Path
from statistics import median

from .sequential_probes import SCENARIOS, TRIALS

RULES = ('gd', 'preconditioned', 'rot3', 'rot15', 'cursor_replay', 'state15')


def load(path, seeds):
    rows = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (int(r['trials']), r['scenario'], r['rule'])
            seed = int(r['seed'])
            if seed in rows[key]:
                raise ValueError(f'Duplicate seed in {key}')
            rows[key][seed] = {k: float(r[k]) for k in ('swap','signed_gap','neural_gain')}
    assert set(rows) == set(product(TRIALS, SCENARIOS, RULES))
    assert all(set(group) == set(seeds) for group in rows.values())
    for trials, scenario in product(TRIALS, SCENARIOS):
        for seed in seeds:
            a, b = (rows[trials, scenario, rule][seed] for rule in ('gd','cursor_replay'))
            assert abs(a['signed_gap']-b['signed_gap']) < 1e-11
    return rows


def wilson(k, n):
    z = 1.96
    rate = k/n
    center = rate + z*z/(2*n)
    delta = z*sqrt(rate*(1-rate)/n + z*z/(4*n*n))
    return [(center+v)/(1+z*z/n) for v in (-delta, delta)]


def summary(root):
    cal = load(root/'calibration.csv', range(840000,840160))
    test = load(root/'evaluation.csv', range(850000,850200))
    for trials, scenario in product(TRIALS, SCENARIOS):
        for metric, nulls in [('swap', ('gd','preconditioned')), ('neural_gain', ('cursor_replay',))]:
            cutoffs = []
            for rule in nulls:
                values = sorted(v[metric] for v in cal[trials, scenario, rule].values())
                cutoffs.append(values[ceil(.95*(len(values)+1))-1])
            cutoff = max(cutoffs)
            if metric == 'neural_gain':
                cutoff = max(cutoff, 1e-12)
            for rule in RULES:
                values = [v[metric] for v in test[trials, scenario, rule].values()]
                hits = sum(v > cutoff for v in values)
                lo, hi = wilson(hits, len(values))
                yield dict(trials=trials, scenario=scenario, metric=metric, rule=rule, median=median(values),
                           cutoff=cutoff, rejections=hits, n=len(values), ci_low=lo, ci_high=hi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    records = list(summary(args.directory))
    with (args.directory/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
