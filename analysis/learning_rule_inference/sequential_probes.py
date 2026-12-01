"""Sequential two-axis credit assignment experiment. See docs/BRAIN_HYPOTHESES.md."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import core


TRIALS = (80, 240, 720)
ETA = .002
SCENARIOS = {'clean': (0., 0.), 'noise': (.5, 0.), 'noise_drift': (.5, 2.),
             'high_noise_drift': (2., 4.)}


def rotation(degrees):
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def learning_trajectory(state, x, errors, rule, degrees):
    """Present one exogenous error after each readout of the identical cue."""
    activity = [core.forward(state, x)[1][-1].numpy()]
    credit = torch.from_numpy(errors @ rotation(degrees).T)
    for e in credit.transpose(0, 1):
        update = core.directions(state, x, e, rule)
        state = replace(state, weights=core.apply_step(state, update, ETA))
        activity.append(core.forward(state, x)[1][-1].numpy())
    return np.stack(activity, axis=1)


def score(activity, decoder, error):
    # Increments on successive trials share a measurement. The empirical null uses
    # whole independent sessions; contiguous blocks estimate within-session uncertainty.
    y = -np.diff(activity, axis=0)
    design = np.column_stack((error, np.ones(len(error))))
    dual = np.linalg.pinv(design)
    decoded = y @ decoder.T
    gains = dual @ decoded
    gap = gains[0, 1] - gains[1, 0]
    res = decoded - design @ gains
    influence = dual[0] * res[:, 1] - dual[1] * res[:, 0]
    block_sums = influence.reshape(-1, 8).sum(1)
    se = np.linalg.norm(block_sums) * np.sqrt(len(block_sums)/(len(block_sums)-1))
    # Predict blind second-half increments in the decoder null space. Skip one
    # boundary increment to avoid sharing a measured sample between fit and test.
    mid = len(y) // 2
    hidden = y - decoded @ decoder
    weights = np.linalg.lstsq(design[:mid], hidden[:mid], rcond=None)[0]
    blind = slice(mid+1, None)
    base = hidden[blind] - weights[2]
    pred = error[blind] @ weights[:2]
    improvement = (2*(base*pred).sum() - (pred**2).sum()) / max((y[blind]**2).sum(), 1e-30)
    return gap, abs(gap)/max(se, 1e-15), improvement


def simulate(seeds, trial_counts=TRIALS):
    n = max(trial_counts)
    initial = core.initialize(seeds, width=32, depth=2, outputs=2)
    inputs, targets = core.bar_data(seeds, outputs=2)
    # Train each network independently so trajectories are invariant to shard size.
    # Shared step indices are fixed design; inputs, teacher and parameters vary by seed.
    state, _ = core.train(initial, inputs, targets, 200, .005, seed=893)
    x = inputs[:, 0]; c = state.decoder.numpy()
    directions = np.array([[1.,0.], [-1.,0.], [0.,1.], [0.,-1.], [0.,0.]])
    pulse, white, drift = [], [], []
    for seed in seeds:
        rng = np.random.default_rng([seed, 891])
        pulse.append(directions[rng.integers(5, size=n)])
        white.append(rng.normal(size=(n+1,32)))
        draws = rng.normal(size=(n+1,32))
        for t in range(1,n+1):
            draws[t] = .97*draws[t-1] + np.sqrt(1-.97**2)*draws[t]
        drift.append(draws)
    pulse, white, drift = map(np.array, (pulse, white, drift))
    # Start-of-session oracle sets simulation units only. Both tests use measured data.
    k = core.kernels(state, x)[-1].numpy()
    gain = ETA * c @ k @ c.transpose(0,2,1)
    scale = np.trace(gain, axis1=1, axis2=2)[:,None,None]/2
    assert (scale > 0).all()
    gd = learning_trajectory(state, x, pulse, 'gd', 0)
    offset = gd[:, :1]
    cursor_delta = (gd-offset) @ c.transpose(0,2,1)
    replay = offset + cursor_delta @ c
    assert np.allclose((gd-replay) @ c.transpose(0,2,1), 0, atol=1e-12)
    for name, degrees in [('gd',0), ('preconditioned',0), ('rot3',3), ('rot15',15),
                          ('cursor_replay',0), ('state15',15)]:
        if name == 'gd':
            a = gd
        elif name == 'cursor_replay':
            a = replay
        elif name == 'state15':
            # A leaky two-dimensional aiming state, read through fixed weights.
            change = pulse @ rotation(degrees).T @ gain.transpose(0,2,1)
            latent = np.zeros((len(seeds),n+1,2))
            for t in range(n):
                latent[:,t+1] = .995*latent[:,t] - change[:,t]
            a = offset + latent @ c
        else:
            a = learning_trajectory(state, x, pulse, 'preconditioned' if name=='preconditioned' else 'gd', degrees)
        for scenario, (w,d) in SCENARIOS.items():
            observed = a + scale*(w*white + d*drift)
            for i, seed in enumerate(seeds):
                for count in trial_counts:
                    gap, swap, neural = score(observed[i,:count+1], c[i], pulse[i,:count])
                    yield dict(seed=seed, rule=name, scenario=scenario, trials=count,
                               swap=swap, signed_gap=gap, neural_gain=neural)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--networks', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['seed','rule','scenario','trials','swap','signed_gap','neural_gain'])
        writer.writeheader()
        for start in range(args.first, args.first+args.networks, 16):
            seeds = list(range(start, min(start+16,args.first+args.networks)))
            for row in simulate(seeds, (80,) if args.smoke else TRIALS):
                assert np.isfinite([row[k] for k in ('swap','signed_gap','neural_gain')]).all()
                writer.writerow(row)
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
