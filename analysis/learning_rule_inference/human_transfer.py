"""Reverse-transfer prediction on the Rezazadeh & Berniker public archive."""
import argparse
from io import BytesIO
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linprog
from scipy.stats import t as student_t

REVISION = "8e23dbfc2e1080e5a33cef58304e16428ae6a52e"
SIZE = 8
PAIRS = list(itertools.combinations(range(SIZE), 2))
OFF = ~np.eye(SIZE, dtype=bool)


def read_archive(path):
    git = ["git", "-C", str(path)]
    names = subprocess.check_output(git + ["ls-tree", "-rz", "--name-only", REVISION]).decode().split("\0")

    def load(filename, field):
        name, = [name for name in names if name.endswith("/" + filename)]
        raw = subprocess.check_output(git + ["show", REVISION + ":" + name])
        return loadmat(BytesIO(raw), simplify_cells=True)[field]

    within = load("IntraGeneralization.mat", "GenIndivBC")
    between = load("InterGeneralization.mat", "GenIndivAC")
    pooled = load("IntraGeneralization-Averages.mat", "gen")["ave"]
    x = within["Mean"]
    assert x.shape == (10,9,9)
    assert np.all(x[:,:,0] == 0) and np.array_equal(x[:,0],x[:,-1])
    degrees = within["Target_degree"]
    assert np.array_equal(degrees, -between["Target_degree"])
    data = np.empty((SIZE,10,SIZE))
    for row, angle in enumerate(degrees[:-1]):
        offset = int(angle // 45)
        for training in range(SIZE):
            test = (training + offset) % SIZE
            data[training,:,test] = x[:,row,training+1]
            assert np.array_equal(data[training,:,test], between["Mean"][:,row,test+1])
    assert np.isfinite(data).all()
    return data, float(np.max(np.abs(x.mean(0)-pooled)))


def distances():
    delta = np.abs(np.arange(SIZE)[:,None] - np.arange(SIZE))
    return np.minimum(delta, SIZE-delta)


def predictions(means):
    # Accept an optional leading bootstrap dimension.
    d = distances()
    base = np.zeros_like(means)
    for i,j in np.argwhere(OFF):
        other = (d == d[i,j])
        other[[i,j]] = False
        base[...,i,j] = means[...,other].mean(-1)
    return base, means.swapaxes(-1,-2)


def score_people(x):
    group = x.mean(axis=1)
    base, reverse = predictions(group)
    own = (x.shape[1]*group[:,None,:]-x)/(x.shape[1]-1)
    scores = {}
    for name, prediction in [("zero", 0.), ("distance", base[:,None,:]),
                             ("reverse",reverse[:,None,:]), ("own",own)]:
        risk = ((x-prediction)**2).mean(axis=1)
        scores[name] = [float(risk[mask].mean()) for mask in (OFF, distances()==1)]
    return scores


def feasible_gain_range(low, high):
    # Normalize the smallest inverse row gain to one. Minimize the largest gain.
    rows = []
    for i,j in np.argwhere(OFF):
        constraint = np.zeros(SIZE+1)
        constraint[i], constraint[j] = low[i,j], -high[j,i]
        rows.append(constraint)
    for i in range(SIZE):
        constraint = np.zeros(SIZE+1)
        constraint[i], constraint[-1] = 1., -1.
        rows.append(constraint)
    optimum = linprog([0.]*SIZE+[1.], A_ub=rows, b_ub=np.zeros(len(rows)),
                      bounds=[(1.,None)]*(SIZE+1), method="highs")
    return float(optimum.fun) if optimum.success else None


def gain_sensitivity(x, means, sem):
    """Conservative equal/unequal-gain Welch tests, adjusted over all 28 pairs."""
    n = x.shape[1]
    result = {}
    for bound in (1., 1.25, 1.5, 2., 4.):
        ratios = np.array([1/bound, bound])
        tests = []
        for i,j in PAIRS:
            residual = means[i,j] - ratios*means[j,i]
            va, vb = sem[i,j]**2, (ratios*sem[j,i])**2
            df = (va+vb)**2 / ((va**2+vb**2)/(n-1))
            # If the zero is interior, this pair admits an exact fitted ratio.
            # Else |t| has its minimum at an endpoint. Welch df is unimodal
            # in the variance ratio and also has its minimum at an endpoint.
            min_t = 0. if np.prod(residual)<=0 else np.min(abs(residual)/np.sqrt(va+vb))
            p = min(1., 2*len(PAIRS)*student_t.sf(min_t,df.min()))
            tests.append((float(p),i,j))
        p,i,j = min(tests)
        result[str(bound)] = dict(adjusted_p_bound=p, pair=[i,j], forward=float(means[i,j]),
                                  reverse=float(means[j,i]))
    # Two equally sized independent groups. Enumerate all label permutations
    # for the largest selected equal-gain discrepancy, then Bonferroni adjust.
    i,j = result["1.0"]["pair"]
    observed = abs(means[i,j]-means[j,i])
    pooled = np.r_[x[i,:,j],x[j,:,i]]
    assignments = np.array(list(itertools.combinations(range(2*n),n)))
    diffs = (2*pooled[assignments].sum(axis=1)-pooled.sum())/n
    result["selected_adjusted_exchangeability_p"] = min(1.,len(PAIRS)*np.mean(abs(diffs)>=observed-1e-12))
    result["selected_group_medians"] = [float(np.median(x[i,:,j])),float(np.median(x[j,:,i]))]
    return result


def analyze(x, resamples=10000, seed=45592):
    means = x.mean(1)
    n = x.shape[1]
    sem = x.std(1,ddof=1)/np.sqrt(n)
    gap = means-means.T
    gap_se = np.sqrt(sem**2+sem.T**2)
    rows = np.arange(SIZE)[None,:,None]
    rng = np.random.default_rng(seed)
    indices = rng.integers(n,size=(resamples,SIZE,n))
    boot = x[rows,indices].mean(2)
    # The empirical distribution's variance divides by n. Restore the unbiased row variance.
    errors = (boot-means)*np.sqrt(n/(n-1))
    standardized = (errors/sem)[:,OFF]
    q = float(np.quantile(np.max(np.abs(standardized),axis=1),.95))
    low, high = means-q*sem, means+q*sem
    err_gap = errors-errors.swapaxes(-1,-2)
    max_gap = np.abs((err_gap/gap_se)[:,OFF]).max(axis=1)
    q_gap = float(np.quantile(max_gap,.95))
    signed = (low>0)|(high<0)
    certified = signed & signed.T
    triangles = list(itertools.combinations(range(SIZE),3))
    gains = []
    base,rev = predictions(boot)
    true_base,true_rev = predictions(means)
    for mask in [OFF,distances()==1]:
        diff = ((boot-base)**2 - (boot-rev)**2)[...,mask].mean(-1)
        center = float((((means-true_base)**2 - (means-true_rev)**2)[mask]).mean())
        # Centered bootstrap uncertainty of the descriptive difference in predictive MSE.
        ci = center + np.quantile(diff-diff.mean(),[.025,.975])
        gains.append({"distance_mse_minus_reverse_mse":center,"bootstrap_interval":ci.tolist()})
    # The global swap gap can be estimated without squaring sampling noise.
    rms2 = np.mean((gap**2-gap_se**2)[OFF])
    # Detection for one chosen neighboring pair against the max-gap cutoff. A random
    # sign is chosen per replicate, retaining coherent subject-vector noise.
    neighbors = [(i,(i+1)%SIZE) for i in range(SIZE)]
    sensitivities = []
    for i,j in neighbors:
        null_errors = err_gap[:,i,j]
        signs = rng.choice([-1.,1.],len(null_errors))
        limit = q_gap*gap_se[i,j]
        # At which added gap will a true departure be found on this very pair 80% of the time?
        grid = np.arange(0.,2.001,.005)
        hit = [np.mean(np.abs(null_errors+signs*strength)>limit) for strength in grid]
        sensitivities.append(float(grid[np.flatnonzero(np.array(hit)>=.8)[0]]))
    return dict(risks=score_people(x), gains=gains, means=means.tolist(), sem=sem.tolist(),
                gain_sensitivity=gain_sensitivity(x,means,sem),
                direct_mean=float(np.diag(means).mean()), neighborhood_mean=float(means[distances()==1].mean()),
                raw_swap_rms=float(np.sqrt(np.mean(gap[OFF]**2))), noise_corrected_swap_ms=float(rms2),
                max_observed_studentized_gap=float(np.max(np.abs((gap/gap_se)[OFF]))),
                simultaneous_swap_cutoff=q_gap, simultaneous_edge_cutoff=q,
                bootstrap_global_swap_p=float((1+np.count_nonzero(max_gap>=np.max(np.abs((gap/gap_se)[OFF]))))/(1+resamples)),
                gain_ratio_lower_bound=feasible_gain_range(low,high),
                opposite_certified=int(sum(low[i,j]>0 and high[j,i]<0 or high[i,j]<0 and low[j,i]>0 for i,j in PAIRS)),
                pairs_with_two_resolved_signs=int(sum(certified[i,j] for i,j in PAIRS)),
                triangles_with_six_resolved_signs=sum(all(certified[i,j] for i,j in itertools.combinations(t,2)) for t in triangles),
                adjacent_80pct_thresholds=sensitivities)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    data, mismatch=read_archive(args.archive)
    out=analyze(data)
    out["max_mean_discrepancy"]=mismatch
    args.output.write_text(json.dumps(out,indent=2,default=lambda v:v.item())+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in ("means","sem")},indent=2,default=lambda v:v.item()))
