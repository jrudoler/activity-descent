"""Conditional recovery of three-cue structure against recorded human BCI noise."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .bci_recording_floor import trial_residuals
from .transfer_cycle import fit_history, fit_levels


def schedule(block,rng,bounded):
    n=len(block)
    if not bounded:
        design=np.concatenate([rng.permutation(9) for _ in range((n+8)//9)])[:n]
        return design,rng.choice([-1.,1.],size=n)
    design=np.empty(n,dtype=int)
    sign=np.empty(n)
    for label in np.unique(block):
        positions=np.flatnonzero(block==label)
        for start in range(0,len(positions),6):
            take=positions[start:start+6]
            pulses=rng.permutation(6)[:len(take)]
            probe=rng.permutation([0,0,1,1,2,2])[:len(take)]
            design[take]=3*(pulses//2)+probe
            sign[take]=2*(pulses%2)-1
    return design,sign


def noise_fits(trace, block, repeats, rng,bounded,levels):
    estimates, uncertainties = [], []
    for _ in range(repeats):
        n=len(trace)
        design,sign=schedule(block,rng,bounded)
        if levels:
            fit=fit_levels(sign,design,trace,block)
        else:
            previous=np.full(3,np.nan)
            differences=np.empty(n)
            for t,cue in enumerate(design%3):
                if t and block[t]!=block[t-1]:
                    previous[:]=np.nan
                differences[t]=previous[cue]-trace[t]
                previous[cue]=trace[t]
            fit=fit_history(sign,design,differences,block)
        if fit is None:
            continue
        gain,se=fit
        estimates.append(gain)
        uncertainties.append(se)
    return np.array(estimates),np.array(uncertainties)


def scores(estimate,se):
    i=np.arange(3)
    j=(i+1)%3
    f, r=estimate[:,i,j],estimate[:,j,i]
    vf,vr=se[:,i,j]**2,se[:,j,i]**2

    def product_var(x,v):
        return np.prod(x*x+v,axis=1)-np.prod(x*x,axis=1)

    sd=np.sqrt(np.maximum(product_var(f,vf)+product_var(r,vr),1e-24))
    cycle=abs(np.prod(f,axis=1)-np.prod(r,axis=1))/sd
    signs=np.where(f*r<0,np.minimum(abs(f)/np.sqrt(vf),abs(r)/np.sqrt(vr)),0)
    return np.maximum(cycle,np.max(signs,axis=1))


def recover(trace, block, repeats, seed,bounded=False,levels=False):
    rng=np.random.default_rng(seed)
    cal,cse=noise_fits(trace,block,repeats,rng,bounded,levels)
    test,tse=noise_fits(trace,block,repeats,rng,bounded,levels)
    if len(cal)!=repeats or len(test)!=repeats:
        raise RuntimeError('rank-deficient history design')
    kernel=np.array([[1.,.4,.25],[.4,1.,.35],[.25,.35,1.]])
    gains=np.array([.5,1.,2.])[:,None]
    grid=np.arange(0.,2.001,.01)
    cutoff=max(np.quantile(scores(cal+scale*response,cse),.95,method='higher')
               for response in (kernel,gains*kernel) for scale in grid)
    alarms=[(scores(test+scale*response,tse)>cutoff).mean()
            for response in (kernel,gains*kernel) for scale in grid]
    for bias in (.35,1.):
        response=gains*((1-bias)*kernel+bias*np.roll(kernel,-1,axis=0))
        power=np.array([(scores(test+scale*response,tse)>cutoff).mean() for scale in grid])
        crosses=np.flatnonzero(power>=.8)
        yield dict(bias=bias,threshold80=float(grid[crosses[0]]) if len(crosses) else None,
                   power_at_0p05=float(power[5]),power_at_0p10=float(power[10]),
                   power_at_0p25=float(power[25]),null_range_low=min(alarms),
                   null_range_high=max(alarms),cutoff=cutoff,repeats=repeats)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mat',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repeats',type=int,default=1000)
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--levels',action='store_true')
    args=p.parse_args()
    trace,block,gains=trial_residuals(args.mat)
    rows=[]
    for g in np.unique(gains):
        eligible=np.flatnonzero((gains==g)&np.isfinite(trace).all(axis=1))
        for n in (216,432):
            if n>len(eligible):
                continue
            ix=eligible[:n]
            seed=[78222+int(args.bounded)+2*int(args.levels),int(g),n]
            for row in recover(trace[ix,0],block[ix],args.repeats,seed,args.bounded,args.levels):
                rows.append(dict(gain=int(g),observations=n,eligible=len(eligible),
                                 blocks=len(np.unique(block[ix])),**row))
    with args.output.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
