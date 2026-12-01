"""Reliability of a single conditioned neuron's target-specific optical responses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numcodecs import Blosc
from scipy.stats import spearmanr


def run(root):
    metadata = json.loads((root/'optical-zmetadata.json').read_text())['metadata']
    def col(table, name):
        dtype = metadata[f'stimulus/presentation/{table}/{name}/.zarray']['dtype']
        return np.frombuffer(Blosc().decode((root/'optical-meta'/f'{table}_{name}').read_bytes()),dtype=dtype)
    target, = np.unique(col('Trials','closest_roi'))
    start, stop = col('Trials','start_frame').min(), col('Trials','stop_frame').max()
    pulse = col('PhotostimTrials','start_frame'); group = col('PhotostimTrials','closest_roi')
    loc = np.column_stack([col('PhotostimTrials',k) for k in ('laser_x','laser_y')])
    dist = np.linalg.norm(loc - np.median(loc[group==target],axis=0),axis=1)
    trace = np.load(root/'optical-first-76.npy',mmap_mode='r')[:,target]
    def window(left,right):
        return trace[pulse[:,None]+np.arange(left,right)].mean(1)
    for phase, select in [('pre',pulse<start),('post',pulse>stop)]:
        select = select & (np.roll(group,1)!=target)
        for interval, delta in [('response',window(7,25)-window(-12,0)),
                                ('delayed',window(12,30)-window(-12,0)),
                                ('pre_pulse_placebo',window(-12,0)-window(-24,-12))]:
            pos = np.median(delta[select & (group==target)])
            first, last, distance, sizes = [],[],[],[]
            for g in sorted(set(group)-{target}):
                mask = select & (group==g); v = delta[mask]; n = len(v)
                if n<10:
                    continue
                first.append(v[:n//2].mean()); last.append(v[-(n//2):].mean())
                distance.append(np.median(dist[mask])); sizes.append(n)
            first,last,distance=map(np.array,(first,last,distance))
            for scope, keep in [('all',np.ones(len(first),dtype=bool)),('farther_75pct',distance>=np.quantile(distance,.25))]:
                yield dict(phase=phase,window=interval,scope=scope,groups=keep.sum(),
                           spearman=spearmanr(first[keep],last[keep]).statistic,
                           min_repeats=min(np.array(sizes)[keep]),positive_control_dff=pos)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args()
    result=list(run(args.root))
    with (args.root/'optical-reliability.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
