"""Replay identical fluorescence under two virtual reward criteria."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .optical_cohort import DFF, Session


def replay(session, directory):
    summary = json.loads((directory/'summary.json').read_text())
    if summary['reason'] != 'ok':
        return {'reason':summary['reason']}
    col = lambda k: session.column('Trials', k)[:40]
    start, stop, go, reward = [col(k) for k in ('start_frame','stop_frame','go_cue','reward_time')]
    if len(start) < 40:
        return {'reason':'fewer than 40 trials'}
    rate = session.rate
    frames = lambda s: np.rint(s*rate).astype(int)
    one = frames(1)
    trials = []
    intervals = []
    for i, begin in enumerate(start):
        if not np.isfinite(go[i]) or go[i] < 0:
            continue
        cue = begin + frames(go[i])
        end = min(stop[i]+1, cue+frames(5))
        if np.isfinite(reward[i]) and reward[i] > 0:
            end = min(end, begin+frames(reward[i]))
        if end <= cue+one+1:
            continue
        trials.append((begin, cue+one, end))
        intervals.append(np.arange(begin, end))
    if not trials:
        return {'reason':'no valid pre-reward intervals'}
    with (directory/'cells.csv').open() as f:
        rois = [int(r['roi']) for r in csv.DictReader(f)] + [summary['conditioned_cell']]
    lookup = {v:i for i,v in enumerate(session.column(None,DFF+'/rois'))}
    timeline = np.unique(np.concatenate(intervals))
    trace = session.dff(timeline, [lookup[r] for r in rois])
    series = []
    for begin, risk, end in trials:
        offset = np.searchsorted(timeline, begin)
        full = trace[offset:offset+end-begin]
        assert timeline[offset+end-begin-1] == end-1
        series.append((full-full[:frames(.15)].mean(0), risk-begin))
    thresholds = np.quantile(np.concatenate([x[k:, -1] for x,k in series]), [.6,.85])
    diffs = []
    gaps = []
    for x, k in series:
        times = []
        for threshold in thresholds:
            up = (x[k-1:-1,-1] < threshold) & (x[k:,-1] >= threshold)
            if up.any():
                times.append(k+np.flatnonzero(up)[0])
        if len(times) != 2:
            continue
        low, high = times
        diffs.append(x[high-one:high].mean(0)-x[low-one:low].mean(0))
        gaps.append((high-low)/rate)
    if len(diffs)<3:
        return {'reason':'fewer than three trials cross both thresholds', 'pairs':len(diffs)}
    means = np.mean(diffs,axis=0)
    comparison = means[:-1][np.isfinite(means[:-1])]
    if not np.isfinite(means[-1]) or not len(comparison):
        return {'reason':'nonfinite conditioned-cell response or no finite comparator', 'pairs':len(diffs)}
    percentile = np.mean((comparison<means[-1]).astype(float) + .5*(comparison==means[-1]))
    return dict(reason='ok', pairs=len(diffs), thresholds=thresholds.tolist(),
                cn_change=float(means[-1]), cn_rank=float(percentile), mean_gap_seconds=float(np.mean(gaps)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--session', required=True)
    args = parser.parse_args()
    directory = args.root/args.session
    version, = json.loads(Path(__file__).with_name('optical_sessions.json').read_text())[args.session]
    result = replay(Session(args.root,args.session,version),directory)
    (directory/'reward-replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(args.session,result)


if __name__=='__main__':
    main()
