"""Held-out movement tuning beyond a rank-two linear neural repertoire in DANDI 000404."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def trials(path):
    with h5py.File(path) as f:
        b = f['processing/behavior']; counts = b['spike_counts/data'][:]
        cursor = b['cursor/data'][:]; entry = b['te_num/data'][:]
        sr = float(b['spike_counts/starting_time'].attrs['rate'])
        assert b['cursor/starting_time'].attrs['rate'] == sr
        start = np.rint(f['intervals/trials/start_time'][:]*sr).astype(int)
        end = np.rint(f['intervals/trials/stop_time'][:]*sr).astype(int)
    width = round(.4*sr); margin = round(.1*sr)
    for a,z in zip(start,end):
        left = np.arange(a+margin,z-margin-width)
        if not len(left) or entry[a] != entry[z-1]:
            continue
        diff = cursor[left+width] - cursor[left]
        if not np.isfinite(diff).all():
            continue
        idx = np.argmax(np.linalg.norm(diff,axis=1)); dx = diff[idx]
        if np.linalg.norm(dx) < 1e-8:
            continue
        loc = left[idx]; label = int(np.rint(np.arctan2(dx[1],dx[0])/(np.pi/4))) % 8
        yield entry[a], label, counts[loc:loc+width].sum(0)


def evaluate(path):
    data = list(trials(path))
    for entry in sorted({r[0] for r in data}):
        grp = [r for r in data if r[0]==entry]; labels = np.array([r[1] for r in grp]); x = np.stack([r[2] for r in grp])
        # Keep chronological halves intact to test tuning stability within each task entry.
        half = np.arange(len(x)) < len(x)//2
        for fold in (0,1):
            tr = half if fold==0 else ~half
            groups = [g for g in range(8) if np.sum(tr & (labels==g))>=2 and np.sum(~tr & (labels==g))>=2]
            if len(groups)<4:
                continue
            mask = np.isin(labels,groups); train = tr & mask; test = ~tr & mask
            sd = x[train].std(0); active = sd>0
            xn = (x[:,active] - x[train][:,active].mean(0))/sd[active]
            means = np.stack([xn[train & (labels==g)].mean(0) for g in groups]); center=means.mean(0)
            _,_,vt = np.linalg.svd(means-center,full_matrices=False)
            projected = center + (means-center) @ vt[:2].T @ vt[:2]
            # Treat all retained direction bins equally in training and scoring.
            def mse(pred):
                return np.mean([np.mean((xn[test & (labels==g)] - p)**2) for g,p in zip(groups,pred)])
            baseline = mse(np.broadcast_to(center,means.shape))
            s2, sfull = mse(projected),mse(means)
            yield dict(entry=entry,fold=fold,directions=len(groups),train=train.sum(),test=test.sum(),units=active.sum(),
                       rank2_r2=1-s2/baseline,full_r2=1-sfull/baseline,additional_r2=(s2-sfull)/baseline)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('root',type=Path); args=parser.parse_args()
    rows = [dict(subject=m,**row) for m in ('g','j') for row in evaluate(args.root/f'monk-{m}0.nwb')]
    with (args.root/'repertoire.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
