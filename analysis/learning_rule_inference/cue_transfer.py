"""Blind reverse-direction prediction under one continuously adapting network."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import core


def run(seeds, trials):
    state = core.initialize(seeds, width=32, depth=2, outputs=2)
    inputs, targets = core.bar_data(seeds, outputs=2)
    state, _ = core.train(state, inputs, targets, 200, .005, seed=893)
    cues = inputs[:, :2]  # First horizontal and first vertical bar, as generated in core.bar_data.
    rows = torch.arange(len(seeds))
    rngs = [np.random.default_rng([s, 215]) for s in seeds]
    train, probe, sign = [np.stack([r.integers(2, size=trials) for r in rngs]) for _ in range(3)]
    sign = 2.*sign-1.; noise = np.stack([r.normal(size=trials) for r in rngs])
    c = state.decoder[:,0]
    k = core.kernels(state,cues)[-1]
    self_gain = .002 * torch.einsum('bi,bcij,bj->bc', c,k,c).numpy().mean(axis=1)
    assert (self_gain>0).all()
    for rule in ['gd','preconditioned','cue_gain']:
        curr = state
        effects = np.empty_like(sign)
        for t in range(trials):
            train_x = cues[rows, train[:,t]]; test_x = cues[rows,probe[:,t]]
            before = core.forward(curr,test_x)[0][:,0]
            e = torch.zeros((len(seeds),2),dtype=before.dtype)
            e[:,0] = torch.from_numpy(sign[:,t] * (1 + (train[:,t] if rule=='cue_gain' else 0)))
            update = core.directions(curr,train_x,e,'preconditioned' if rule=='preconditioned' else 'gd')
            curr = replace(curr,weights=core.apply_step(curr,update,.002))
            after = core.forward(curr,test_x)[0][:,0]
            effects[:,t] = (before-after).numpy()/self_gain
        for i, seed in enumerate(seeds):
            same = train[i] == probe[i]
            # Yoked lookup policy reproduces the on-cue learning increments exactly.
            candidates = {rule: effects[i]}
            if rule == 'gd':
                candidates['cue_lookup'] = np.where(same,effects[i],0.)
            for name, response in candidates.items():
                for sigma in (0., .5, 2.):
                    y = response + sigma*noise[i]
                    def gain(learn, read, early):
                        ix = ((np.arange(trials) < trials//2) == early) & (train[i]==learn) & (probe[i]==read)
                        pos = y[ix & (sign[i]>0)]; neg = y[ix & (sign[i]<0)]
                        assert min(len(pos),len(neg)) > 0
                        return (pos.mean()-neg.mean())/2
                    ab, ba = gain(0,1,True),gain(1,0,False)
                    aa, bb = gain(0,0,True),gain(1,1,True)
                    yield dict(seed=seed,rule=name,noise=sigma,ab=ab,ba=ba,
                               own=(aa+bb)/2, prediction_error=abs(ba-ab),
                               zero_prediction_error=abs(ba), prediction_wins=int(abs(ba-ab)<abs(ba)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--first',type=int,required=True); parser.add_argument('--networks',type=int,required=True)
    parser.add_argument('--trials',type=int,default=240); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); torch.set_num_threads(1)
    temp=args.output.with_suffix('.tmp')
    with temp.open('w') as f:
        writer=None
        for start in range(args.first,args.first+args.networks,16):
            for row in run(list(range(start,min(start+16,args.first+args.networks))),args.trials):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                writer.writerow(row)
    temp.replace(args.output)
