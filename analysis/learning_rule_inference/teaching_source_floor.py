"""Measurement floor for one error signal or two matched error sources on a real BCI trace."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .bci_recording_floor import trial_residuals


def residualize(values):
    # Trial index is shared; values can have arbitrary remaining axes.
    times=np.arange(len(values),dtype=float)
    times-=times.mean()
    flat=values.reshape(len(values),-1)
    centered=flat-flat.mean(0)
    if len(times)>1:
        centered-=np.outer(times,times@centered/(times@times))
    return centered.reshape(values.shape)


def estimates(trace,blocks,sources,repeats,rng):
    columns=np.eye(sources).repeat(2,axis=0)*np.tile([-1.,1.],sources)[:,None]
    gram=np.zeros((repeats,sources,sources))
    xy=np.zeros((repeats,sources))
    for block in np.unique(blocks):
        y=-residualize(trace[blocks==block])
        n=len(y)
        size=2*sources
        order=np.argsort(rng.random((repeats,(n+size-1)//size,size)),axis=2).reshape(repeats,-1)
        exposure=columns[order[:,:n]].cumsum(axis=1)
        assert np.max(abs(exposure))<=1
        x=residualize(exposure.transpose(1,0,2)).transpose(1,0,2)
        gram+=x.transpose(0,2,1)@x
        xy+=(x.transpose(0,2,1)@y)
    slopes=np.linalg.solve(gram,xy[:,:,None])[:,:,0]
    return slopes[:,0] if sources==1 else slopes[:,0]-slopes[:,1]


def run(path,repeats):
    trace,block,gain=trial_residuals(path)
    for g in np.unique(gain):
        available=np.flatnonzero((gain==g)&np.isfinite(trace).all(1))
        for n in (216,432):
            if len(available)<n:
                continue
            ix=available[:n]
            for sources in (1,2):
                rng=np.random.default_rng([87313,int(g),n,sources])
                cal=estimates(trace[ix,0],block[ix],sources,repeats,rng)
                test=estimates(trace[ix,0],block[ix],sources,repeats,rng)
                transform=np.abs if sources==2 else np.asarray
                threshold=np.quantile(transform(cal),.95,method='higher')
                grid=np.arange(0.,2.001,.005)
                power=(transform(test[:,None]+grid)>threshold).mean(0)
                passed=np.flatnonzero(power>=.8)
                yield dict(gain=int(g),n=n,sources=sources,threshold80=float(grid[passed[0]]) if len(passed) else None,
                           false_alarm=float(power[0]),power_at_0p10=float(power[20]),power_at_0p25=float(power[50]),
                           repeats=repeats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mat',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repeats',type=int,default=2000)
    args=p.parse_args()
    rows=list(run(args.mat,args.repeats))
    with args.output.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
