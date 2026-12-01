"""How far must an injected trajectory move at a detected BCI threshold?"""
import argparse
import csv
from pathlib import Path

import numpy as np
from .bci_recording_floor import trial_residuals
from .transfer_bci_floor import schedule


def sampler(block,kernel,bounded,rng,repetitions):
    peaks=[]
    for _ in range(repetitions):
        design,sign=schedule(block,rng,bounded)
        outer=0.
        for group in np.unique(block):
            ix=block==group
            count=(np.eye(3)[design[ix]//3]*sign[ix,None]).cumsum(axis=0)
            if bounded:
                assert abs(count).max()<=1
            outer=max(outer,np.max(abs(count@kernel)))
        peaks.append(outer)
    return np.quantile(peaks,[.25,.5,.75])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mat',type=Path)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    trace,block,gains=trial_residuals(args.mat)
    rows=[]
    kernel=np.array([[1.,.4,.25],[.4,1.,.35],[.25,.35,1.]])
    for bounded in (False,True):
        file='bci-levels-bounded.csv' if bounded else 'bci-levels.csv'
        with (args.root/file).open() as f:
            thresholds=list(csv.DictReader(f))
        for row in thresholds:
            if row['observations']!='432' or not row['threshold80']:
                continue
            g=int(row['gain'])
            bias=float(row['bias'])
            response=np.array([.5,1.,2.])[:,None]*((1-bias)*kernel+bias*np.roll(kernel,-1,axis=0))
            ix=np.flatnonzero((gains==g)&np.isfinite(trace).all(1))[:432]
            rng=np.random.default_rng([77739,g,int(100*bias),int(bounded)])
            q=float(row['threshold80'])*sampler(block[ix],response,bounded,rng,1000)
            rows.append(dict(gain=g,bounded=bounded,bias=bias,threshold=row['threshold80'],
                             peak_q25=q[0],peak_median=q[1],peak_q75=q[2]))
    with (args.root/'excursions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
