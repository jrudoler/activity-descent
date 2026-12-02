"""Compare two experimentally specified gradients after a two-output decoder rotation."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from . import campaign, core
from .evaluate import conformal_cutoff
from .pearson_diagnosis import pearson


def batch(first, offset, n):
    seeds = list(range(first+offset, first+offset+n))
    initial = core.initialize(seeds, 64, 2, 2).to("cpu")
    data, targets = core.bar_data(seeds, 2)
    state = initial
    previous = 0
    for stop in (200,1000):
        state, _ = core.train(state, data, targets, stop-previous, .005,
                              seed=first+offset//20*100+stop+700)
        previous = stop
    errors, fit_count = core.probe_errors(seeds,2,16)
    errors = errors[:,fit_count:]
    norms = campaign.magnitude_errors(seeds,2)
    x = data[:,:1].expand(-1,errors.shape[1],-1)
    active = (core.forward(state,x[:,:1])[-1][-1][:,0] > 0).numpy()
    old_grad = (errors @ state.decoder).numpy()
    lower_weights = [w[...,:-1].transpose(-1,-2) for w in state.weights]
    biased_lower = campaign.align_feedback(initial,.1).feedback
    measurements = {}
    for sign in (-1,1):
        angle = np.radians(6*sign)
        rotation = torch.tensor([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        current = replace(state, decoder=rotation @ state.decoder)
        current_grad = (errors @ current.decoder).numpy()
        stale = replace(current, feedback=lower_weights, readout_feedback=state.decoder.transpose(-1,-2))
        lower = replace(current, feedback=biased_lower, readout_feedback=current.decoder.transpose(-1,-2))
        rules = [("gd","gd",current),("preconditioned","preconditioned",current),
                 ("stale","feedback",stale),("biased_lower","feedback",lower)]
        rng = np.random.default_rng([first,offset,sign+1,47])
        noise = rng.normal(size=current_grad.shape)
        for name, rule, model in rules:
            _, step, _ = campaign.matched_observation(model,x,errors,norms,rule,1e-4)
            v = step.numpy()
            if name == "gd":
                scale = np.sqrt(np.mean(v*v,axis=(1,2),keepdims=True))
            for level in (0.,1.,3.):
                observed = v + level*scale*noise
                all_r = pearson(current_grad,observed).mean(-1)
                for i,seed in enumerate(seeds):
                    mask = active[i]
                    a = observed[i][:,mask]
                    new_r = pearson(current_grad[i][:,mask],a).mean()
                    old_r = pearson(old_grad[i][:,mask],a).mean()
                    measurements.setdefault((seed,name,level),[]).append([1-all_r[i],1-new_r,old_r-new_r])
    rows = []
    for (seed,name,level),pair in measurements.items():
        weak_all, weak_active, old_preference = np.mean(pair,axis=0)
        rows.append(dict(seed=seed,rule=name,noise=level,weak_all=weak_all,
                         weak_active=weak_active,old_preference=old_preference))
    return rows


def run(count, smoke):
    first_seeds = (1710100,1710200) if smoke else (1720000,1730000)
    rows = []
    for split,first in zip(("calibration","evaluation"),first_seeds):
        for offset in range(0,count,20):
            rows.extend(dict(split=split,**r) for r in batch(first,offset,min(20,count-offset)))
    return rows


def evaluate(rows):
    results = []
    for noise in (0.,1.,3.):
        group = [r for r in rows if r["noise"] == noise]
        for metric in ("weak_all","weak_active","old_preference"):
            cut = max(conformal_cutoff([r[metric] for r in group if r["rule"] == rule and r["split"] == "calibration"])
                      for rule in ("gd","preconditioned"))
            for rule in ("gd","preconditioned","stale","biased_lower"):
                scores = [r[metric] for r in group if r["rule"] == rule and r["split"] == "evaluation"]
                scores = np.asarray(scores)
                if len(scores) != 200 or not np.isfinite(scores).all():
                    raise ValueError("Expected 200 finite evaluation scores")
                result = dict(noise=noise,metric=metric,cutoff=cut,rule=rule,count=len(scores),
                              median=float(np.median(scores)),flagged=int(np.sum(scores>cut)))
                if metric == "old_preference":
                    result["flagged_and_prefers_old"] = int((scores>max(0.,cut)).sum())
                results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = run(2 if args.smoke else 200,args.smoke)
    with args.output.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.smoke:
        args.output.with_suffix(".json").write_text(json.dumps(evaluate(rows),indent=2,allow_nan=False)+"\n")
