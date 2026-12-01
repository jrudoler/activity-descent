"""Exploratory four-axis-pulse reanalysis of the archived two-output profile."""
from collections import defaultdict
from math import ceil
from pathlib import Path
import torch

def main():
    torch.set_num_threads(1)
    root = Path('data/generated/inference/confirmatory-v1')
    rules = ('gd', 'preconditioned', 'feedback-0.1', 'node-shared-1', 'node-1')
    scores = defaultdict(list)
    uncertainty_scores = defaultdict(list)
    seed_sets = {}
    for split in ('calibration', 'evaluation'):
        seeds = []
        paths = sorted(root.glob(f'rank-two-{split}-s*.pt'))
        assert len(paths) == 10
        for path in paths:
            bank = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
            seeds.extend(bank['initial']['seeds'])
            c = bank['initial']['decoder']
            errors = bank['probe_errors'][:, :4]
            eye = torch.eye(2).to(errors)
            assert torch.equal(errors, torch.cat([eye, -eye]).expand_as(errors))
            for row in bank['observations']:
                if row['checkpoint_step'] != 1000 or row['rule'] not in rules:
                    continue
                # First index after batch indexes the pulse; last indexes the readout.
                y = row['v'][:, :4] @ c.transpose(1, 2)
                gain = (y[:, :2] - y[:, 2:4]) / 2
                scale = gain.diagonal(dim1=1, dim2=2).abs().mean(1)
                assert (scale > 0).all()
                score = (gain[:, 0, 1] - gain[:, 1, 0]).abs() / scale
                assert score.isfinite().all()
                scores[split, row['response_noise'], row['rule']].extend(score.tolist())
                if row['response_noise'] == .01:
                    # A disjoint bank of 16 mixtures estimates readout noise for this network.
                    e = bank['probe_errors'][:, 4:]
                    design = torch.cat([e, torch.ones_like(e[:, :, :1])], dim=2)
                    readout = row['v'][:, 4:] @ c.transpose(1, 2)
                    fit = torch.linalg.lstsq(design, readout).solution
                    residual = readout - design @ fit
                    dof = design.shape[1] - design.shape[2]
                    se = (residual.square().sum(dim=(1, 2)) / (2 * dof)).sqrt()
                    z = (gain[:, 0, 1] - gain[:, 1, 0]).abs() / se
                    assert z.isfinite().all()
                    uncertainty_scores[split, .01, row['rule']].extend(z.tolist())
        assert len(seeds) == len(set(seeds)) == 200
        seed_sets[split] = set(seeds)
    assert seed_sets['calibration'].isdisjoint(seed_sets['evaluation'])
    for bank_scores, noise in ((scores, 0.), (scores, .01), (uncertainty_scores, .01)):
        for nulls in (rules[:2], ('gd', 'preconditioned', 'node-shared-1')):
            def cutoff(rule):
                values = sorted(bank_scores['calibration', noise, rule])
                assert len(values) == 200
                return values[ceil(.95 * (len(values) + 1)) - 1]
            limit = max(map(cutoff, nulls))
            print('noise', noise, 'nulls', nulls, 'cutoff', limit)
            for rule in rules:
                values = bank_scores['evaluation', noise, rule]
                assert len(values) == 200
                print(rule, 'median (raw score units)', torch.tensor(values, dtype=torch.float64).quantile(.5).item(), 'rejections', sum(s > limit for s in values))


if __name__ == "__main__":
    main()
