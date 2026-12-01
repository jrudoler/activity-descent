"""Randomized injection/recovery on Willett et al.'s public T8 cursor-control sample."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SHA = 'dd85a7b3be29b0bb092b3189f7e1f192218988d6abdfdb4aa8b840ac7e7ef8f5'


def trial_residuals(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    d = loadmat(path, squeeze_me=True)
    start, stop = d['trialEpochs'].T.astype(int) - 1
    block = d['conditionNumber'][start]
    target = d['targetPos'][start]
    heading = target - d['cursorPos'][start]
    heading /= np.linalg.norm(heading, axis=1)[:, None]
    direction = np.rint(np.arctan2(heading[:,1], heading[:,0]) / (np.pi/4)).astype(int) % 8
    control = np.array([np.mean(d['decodedControlVector'][t+20:t+30], axis=0) for t in start])
    valid = (stop >= start+29) & np.isfinite(control).all(1)
    residual = np.full_like(control, np.nan)
    for b in np.unique(block):
        in_block = valid & (block == b)
        typical = np.median((control[in_block]*heading[in_block]).sum(1))
        assert typical > 0
        # Keep inbound movements distinct from outward ones with the same heading.
        _, targets = np.unique(target[in_block].round(1), axis=0, return_inverse=True)
        ids = np.flatnonzero(in_block)
        strata = np.column_stack([targets, direction[ids]])
        for group in np.unique(strata, axis=0):
            selected = ids[(strata == group).all(axis=1)]
            if len(selected) < 3:
                continue
            a = control[selected]/typical
            residual[selected] = (a - a.mean(0))*len(a)/(len(a)-1)
    gain = np.rint(d['beta']).astype(int)[block.astype(int)-1]
    return residual, block, gain


def trial_increments(path):
    residual, block, gain = trial_residuals(path)
    dy = np.diff(residual, axis=0)
    good = np.isfinite(dy).all(1) & (block[:-1] == block[1:])
    # Beta varies slightly even within nominal gain; match the four gain groups.
    return dy[good], block[:-1][good], gain[:-1][good]


def assigned_gaps(y, block, rng, repeats=2000):
    pulses = np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]], dtype=float)
    gaps = []
    for _ in range(repeats//100):
        e = pulses[rng.integers(5, size=(100,len(y)))]
        z = y.copy()
        for b in np.unique(block):
            mask = block == b
            e[:, mask] -= e[:,mask].mean(1, keepdims=True)
            z[mask] -= z[mask].mean(0)
        et = e.transpose(0,2,1)
        fit = np.linalg.solve(et@e, et@z)
        gaps.extend(fit[:,0,1] - fit[:,1,0])
    return np.array(gaps)


def run(path):
    dy, block, gain = trial_increments(path)
    for g in np.unique(gain):
        for n in (80,240):
            select = np.flatnonzero(gain == g)[:n]
            assert len(select) == n
            y, b = dy[select], block[select]
            rng = np.random.default_rng([4193,int(g),n])
            cal = assigned_gaps(y,b,rng)
            test = assigned_gaps(y,b,rng)
            cutoff = np.quantile(abs(cal),.95,method='higher')
            # Adding +/- half the gap as off-axis slopes shifts the fitted signed
            # contrast exactly by the injected gap for every design of full rank.
            grid = np.arange(0, 3.001, .001)
            power = (abs(test[:,None]+grid)>cutoff).mean(axis=0)
            delta = grid[np.flatnonzero(power>=.80)[0]]
            yield dict(gain=g,trials=n,eligible_total=int((gain==g).sum()),blocks=len(np.unique(b)),
                       false_alarm=(abs(test)>cutoff).mean(),gap80=delta,
                       onaxis15=delta/(2*np.tan(np.deg2rad(15))),onaxis3=delta/(2*np.tan(np.deg2rad(3))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mat', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(run(args.mat))
    with args.output.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
