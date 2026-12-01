"""Three-cue randomized signed teaching, with cue-specific gains and continuous learning."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from . import core


def statistics(matrix, se):
    i = np.arange(3)
    j = (i+1)%3
    f, r = matrix[i,j], matrix[j,i]
    vf, vr = se[i,j]**2, se[j,i]**2
    # Plug-in product variance for independently measured edges. Calibration below
    # also faces weak edges, changing weights and correlated measurements.
    def product_var(x,v):
        return np.prod(x*x+v)-np.prod(x*x)
    sd = np.sqrt(max(product_var(f,vf)+product_var(r,vr), 1e-24))
    cycle = abs(np.prod(f)-np.prod(r))/sd
    wrong_sign = np.where(f*r<0,np.minimum(abs(f)/np.sqrt(vf),abs(r)/np.sqrt(vr)),0)
    swap = max(abs(f-r)/np.sqrt(vf+vr))
    return max(cycle,max(wrong_sign)), swap


def estimate(sign, design, y):
    matrix, se = np.empty(9), np.empty(9)
    for cell in range(9):
        pos = y[(design==cell)&(sign>0)]
        neg = y[(design==cell)&(sign<0)]
        if min(len(pos),len(neg))<2:
            return None
        matrix[cell] = (pos.mean()-neg.mean())/2
        se[cell] = max(.5*np.sqrt(pos.var(ddof=1)/len(pos)+neg.var(ddof=1)/len(neg)),1e-9)
    return matrix.reshape(3,3),se.reshape(3,3)


def fit_history(sign, design, observed_change, blocks=None):
    signed=np.eye(3)[design//3]*sign[:,None]
    cumulative=np.vstack([np.zeros((1,3)),signed.cumsum(axis=0)])
    gain=np.empty((3,3))
    error=np.empty((3,3))
    for j in range(3):
        observed=np.flatnonzero(design%3==j)
        end=observed+1
        start=np.r_[0,end[:-1]]
        if blocks is not None:
            keep=(start>0) & (blocks[np.maximum(start-1,0)]==blocks[observed])
            start,end,observed=start[keep],end[keep],observed[keep]
        exposure=cumulative[end]-cumulative[start]
        x=np.column_stack([exposure, end-start, np.ones(len(end))])
        if len(end)<=x.shape[1] or np.linalg.matrix_rank(x)<x.shape[1]:
            return None
        y=observed_change[observed]
        inverse=np.linalg.pinv(x.T@x)
        coefficients=inverse@x.T@y
        scores=x*(y-x@coefficients)[:,None]
        linked=np.ones(len(scores)-1,dtype=bool) if blocks is None else np.diff(blocks[observed])==0
        lag=scores[1:][linked].T@scores[:-1][linked]
        covariance=inverse@(scores.T@scores+.5*(lag+lag.T))@inverse
        covariance*=len(end)/(len(end)-x.shape[1])
        gain[:,j]=coefficients[:3]
        error[:,j]=np.sqrt(np.maximum(np.diag(covariance)[:3],1e-18))
    return gain,error


def fit_levels(sign, design, readout, blocks):
    """Estimate an unconstrained transfer matrix from integrated pulses and measured levels."""
    signed=np.eye(3)[design//3]*sign[:,None]
    cumulative=np.empty_like(signed)
    for label in np.unique(blocks):
        ix=blocks==label
        cumulative[ix]=signed[ix].cumsum(axis=0)
    gain=np.empty((3,3))
    uncertainty=np.empty((3,3))
    for cue in range(3):
        observed=np.flatnonzero(design%3==cue)
        groups=blocks[observed]
        # Positive output corresponds to motion in the negative teaching direction.
        xy=np.column_stack([cumulative[observed],-readout[observed]])
        nuisance_rank=0
        for group in np.unique(groups):
            ix=groups==group
            times=observed[ix].astype(float)
            nuisance=np.column_stack([np.ones(len(times)),times-times.mean()])
            coef,_,rank,_=np.linalg.lstsq(nuisance,xy[ix],rcond=None)
            xy[ix]-=nuisance@coef
            nuisance_rank+=rank
        x,y=xy[:,:3],xy[:,3]
        dof=len(y)-nuisance_rank-3
        if dof<=0 or np.linalg.matrix_rank(x)<3:
            return None
        inverse=np.linalg.inv(x.T@x)
        gain[:,cue]=inverse@x.T@y
        scores=x*(y-x@gain[:,cue])[:,None]
        linked=groups[1:]==groups[:-1]
        lag=scores[1:][linked].T@scores[:-1][linked]
        covariance=inverse@(scores.T@scores+.5*(lag+lag.T))@inverse*(len(y)/dof)
        uncertainty[:,cue]=np.sqrt(np.maximum(np.diag(covariance),1e-18))
    return gain,uncertainty


def history_rows(seed, rule, normalizer, before, after, initial, design, sign,
                 noise, initial_noise, lengths):
    rng=np.random.default_rng([seed,519])
    steps=len(sign)
    j=design%3
    pre_noise=rng.normal(size=steps)
    drift=rng.normal(size=(steps,3)).cumsum(axis=0)
    previous_drift=np.vstack([np.zeros((1,3)),drift[:-1]])
    for scale in (0.,.25):
        post=after/normalizer+.5*noise+scale*drift[np.arange(steps),j]
        paired=before/normalizer+.5*pre_noise+scale*previous_drift[np.arange(steps),j]-post
        last=initial.copy()/normalizer+.5*initial_noise
        differences=np.empty(steps)
        for t,cue in enumerate(j):
            differences[t]=last[cue]-post[t]
            last[cue]=post[t]
        for length in lengths:
            args=(sign[:length],design[:length])
            fits={'history':fit_history(*args,differences[:length]),
                  'sequential':estimate(*args,differences[:length]),
                  'bracketed':estimate(*args,paired[:length])}
            for assay,fit in fits.items():
                scores=statistics(*fit) if fit is not None else (np.nan,np.nan)
                yield dict(seed=seed,rule=rule,noise=.5,drift=scale,trials=length,assay=assay,
                           valid=int(fit is not None),cycle_score=scores[0],swap_score=scores[1])


def experiment(seeds, lengths, history=False):
    state=core.initialize(seeds,width=32,depth=2,outputs=2)
    inputs, targets=core.bar_data(seeds,outputs=2)
    state,_=core.train(state,inputs,targets,200,.005,seed=893)
    cues=inputs[:,:3]
    n=len(seeds)
    times=max(lengths)
    rngs=[np.random.default_rng([s,518]) for s in seeds]
    design=np.array([np.concatenate([rng.permutation(9) for _ in range(times//9)]) for rng in rngs])
    sign=np.array([rng.choice([-1.,1.],size=times) for rng in rngs])
    noise=np.array([rng.normal(size=times) for rng in rngs])
    initial_noise=np.array([rng.normal(size=3) for rng in rngs])
    idx=torch.arange(n)
    step=.001
    decoder=state.decoder[:,0]
    initial=(core.forward(state,cues)[0][:,:,0]).numpy()
    diagonal=torch.einsum('bi,bcij,bj->bc',decoder,core.kernels(state,cues)[-1],decoder).numpy()
    normalizer=step*diagonal.mean(axis=1)
    assert np.all(normalizer>0)
    gain=np.array([.5,1.,2.])
    for rule in ('gd','gain_gd','gain_psd','credit_mix','credit_next'):
        current=state
        before=np.empty((n,times))
        after=np.empty((n,times))
        for t in range(times):
            train, probe=design[:,t]//3, design[:,t]%3
            read=cues[idx,probe]
            before[:,t]=core.forward(current,read)[0][:,0].numpy()
            error=torch.zeros((n,2),dtype=read.dtype)
            error[:,0]=torch.from_numpy(sign[:,t]*(1. if rule=='gd' else gain[train]))
            update=core.directions(current,cues[idx,train],error,'preconditioned' if rule=='gain_psd' else 'gd')
            if rule in ('credit_mix','credit_next'):
                wrong=core.directions(current,cues[idx,(train+1)%3],error,'gd')
                fraction=.35 if rule=='credit_mix' else 1.
                update=[(1-fraction)*a+fraction*b for a,b in zip(update,wrong)]
            current=replace(current,weights=core.apply_step(current,update,step))
            after[:,t]=core.forward(current,read)[0][:,0].numpy()
        for b,seed in enumerate(seeds):
            if history:
                yield from history_rows(seed,rule,normalizer[b],before[b],after[b],initial[b],
                                        design[b],sign[b],noise[b],initial_noise[b],lengths)
                continue
            probe=design[b]%3
            for sigma in (.1,.5,1.):
                observed=after[b]/normalizer[b]+sigma*noise[b]
                last=initial[b].copy()/normalizer[b]+sigma*initial_noise[b]
                sparse=np.empty(times)
                for t,j in enumerate(probe):
                    sparse[t]=last[j]-observed[t]
                    last[j]=observed[t]
                paired=(before[b]-after[b])/normalizer[b]-sigma*noise[b]
                for length in lengths:
                    for assay,y in [('sequential',sparse),('paired_reference',paired)]:
                        fit=estimate(sign[b,:length],design[b,:length],y[:length])
                        valid=fit is not None
                        scores=statistics(*fit) if valid else (np.nan,np.nan)
                        yield dict(seed=seed,rule=rule,noise=sigma,trials=length,assay=assay,
                                   valid=int(valid),cycle_score=scores[0],swap_score=scores[1])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--first',type=int,required=True)
    p.add_argument('--count',type=int,required=True)
    p.add_argument('--trials',type=int,nargs='+',default=[216,648])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--history',action='store_true')
    args=p.parse_args()
    if any(n%9 for n in args.trials):
        p.error('Trial counts must include complete nine-pair blocks')
    torch.set_num_threads(1)
    temp=args.output.with_suffix('.tmp')
    with temp.open('w') as f:
        writer=None
        for i in range(args.first,args.first+args.count,24):
            seeds=list(range(i,min(i+24,args.first+args.count)))
            for row in experiment(seeds,args.trials,args.history):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
    temp.replace(args.output)
