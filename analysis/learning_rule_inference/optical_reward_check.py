"""Measure the designated cell's rank on the same reward- and cue-aligned trials."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .optical_cohort import DFF, Session


def summarize(session, directory):
    source = json.loads((directory / 'summary.json').read_text())
    if source['reason'] != 'ok':
        return {'reason': source['reason']}
    trial = lambda key: session.column('Trials', key)
    start, end = trial('start_frame'), trial('stop_frame')
    if len(start) < 40:
        return {'reason': 'fewer than 40 trials'}
    go, reward = trial('go_cue'), trial('reward_time')
    rate = session.rate
    hit = np.isfinite(reward) & (reward > 0) & (reward <= (end-start)/rate)
    blocks = [np.arange(10), np.arange(30, 40)]
    stats = dict(hit_fraction=[float(hit[b].mean()) for b in blocks],
                 reward_time=[float(np.median(reward[b][hit[b]])) if hit[b].any() else None for b in blocks])
    eligible = hit & np.isfinite(go) & (go >= 0) & (reward-go >= 1)
    blocks = [b[eligible[b]] for b in blocks]
    stats['n'] = list(map(len, blocks))
    if min(stats['n']) < 3:
        return {**stats, 'reason': 'fewer than three eligible hits in a block'}
    with (directory / 'cells.csv').open() as f:
        cells = [int(r['roi']) for r in csv.DictReader(f)]
    lookup = {roi: i for i, roi in enumerate(session.column(None, DFF+'/rois'))}
    columns = [lookup[roi] for roi in cells + [source['conditioned_cell']]]
    trials = np.concatenate(blocks)
    frames = lambda sec: np.rint(sec*rate).astype(int)
    cue_frame = start[trials] + frames(go[trials])
    reward_frame = start[trials] + frames(reward[trials])
    base = start[trials, None] + np.arange(frames(.15))
    cue = cue_frame[:, None] + np.arange(frames(.15), frames(.65))
    late = reward_frame[:, None] + np.arange(-frames(1), 0)
    indices = np.concatenate([base, cue, late], axis=1)
    times, inverse = np.unique(indices, return_inverse=True)
    trace = session.dff(times, columns)[inverse.reshape(indices.shape)]
    baseline, cue_trace, late_trace = np.split(trace, [base.shape[1], base.shape[1]+cue.shape[1]], axis=1)
    for window, traces in [('cue', cue_trace), ('reward', late_trace)]:
        values = traces.mean(axis=1) - baseline.mean(axis=1)
        first, last = np.split(values, [len(blocks[0])])
        slope = last.mean(axis=0) - first.mean(axis=0)
        residuals = np.vstack([first-first.mean(0), last-last.mean(0)])
        sd = np.sqrt((residuals**2).sum(0)/(len(trials)-2))
        scaled = np.divide(slope, sd, out=np.full_like(slope, np.nan), where=sd>0)

        def percentile(v):
            others = v[:-1][np.isfinite(v[:-1])]
            if not np.isfinite(v[-1]) or len(others) == 0:
                return None
            return float(np.mean((others < v[-1]).astype(float) + .5*(others == v[-1])))
        stats[window] = dict(cn_change=float(slope[-1]), raw_percentile=percentile(slope),
                             standardized_percentile=percentile(scaled))
    return {**stats, 'reason':'ok'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--session', required=True)
    args = parser.parse_args()
    directory = args.root / args.session
    version, = json.loads(Path(__file__).with_name('optical_sessions.json').read_text())[args.session]
    result = summarize(Session(args.root, args.session, version), directory)
    (directory / 'reward-check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(args.session, result)


if __name__ == '__main__':
    main()
