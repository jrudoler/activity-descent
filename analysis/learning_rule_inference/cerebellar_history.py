"""Quantify the previous signed error in published next-trial spike-density matrices."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata


SOURCES = {
    "ComplexSpikes": ("Fig4D.mat", "14ced21cdc616f6b5c69081fbe478f48"),
    "SimpleSpikes": ("S12Fig.mat", "79f99ffc4ca3d2fee357b380150448d3"),
}
WINDOWS = {"baseline": (-500, -350), "early": (-300, -200), "late": (-100, 0),
           "buffered": (-140, -40)}


def auc(outward, inward):
    # The same smoothed spike pattern can differ at floating-point precision
    # across memory layouts. Give numerically identical firing rates tied ranks.
    ranks = rankdata(np.round(np.r_[outward, inward], 10))
    n = len(outward)
    return float((ranks[:n].sum() - n*(n+1)/2) / (n*len(inward)))


def analyze(directory):
    summaries = {}
    for kind, (name, digest) in SOURCES.items():
        path = directory / name
        if hashlib.md5(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected publisher file: {name}")
        source = loadmat(path, squeeze_me=True)
        origin = int(source["PrimarySaccadeStart"]) - 1
        if origin != 999 or int(source["TargetJump"]) != 700:
            raise ValueError("Unrecognized MATLAB event indices")
        preference = {}
        for sign in ("Positive", "Negative"):
            means = {}
            counts = {}
            scores = {}
            for error in ("OutwardError", "InwardError", "Control"):
                x = source[f"{kind}SDF{error}{sign}Correlation"]
                if x.ndim != 2 or x.shape[1] != 2400:
                    raise ValueError("Unexpected time dimension")
                # Keep identical row support for all windows in a given condition.
                windows = {w:x[:, origin+lo:origin+hi] for w,(lo,hi) in WINDOWS.items()}
                keep = np.logical_and.reduce([np.isfinite(arr).all(axis=1) for arr in windows.values()])
                by_row = {w:arr[keep].mean(axis=1) for w,arr in windows.items()}
                means[error] = {w:float(values.mean()) for w,values in by_row.items()}
                scores[error] = {w:values-by_row["baseline"] for w,values in by_row.items()}
                counts[error] = [int(keep.sum()), len(keep)]
            contrasts = {}
            for w in WINDOWS:
                raw = {e:m[w] for e,m in means.items()}
                centered = {e:m[w]-m["baseline"] for e,m in means.items()}
                outward, inward, zero = (centered[e] for e in ("OutwardError","InwardError","Control"))
                area = auc(scores["OutwardError"][w], scores["InwardError"][w])
                contrasts[w] = dict(raw_gap=raw["OutwardError"]-raw["InwardError"], gap=outward-inward,
                                    outward_auc=area,
                                    outward_minus_control=outward-zero, inward_minus_control=inward-zero,
                                    zero_between=bool(min(outward,inward) <= zero <= max(outward,inward)))
            preference[sign] = dict(means=means, counts=counts, contrasts=contrasts)
        pooled = {}
        for w in WINDOWS:
            pos, neg = (preference[s]["contrasts"][w]["gap"] for s in ("Positive","Negative"))
            pooled[w] = dict(aligned=(pos-neg)/2, unaligned=(pos+neg)/2)
        summaries[kind] = dict(groups=preference, pooled=pooled)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = analyze(args.directory)
    (args.directory / "signed-history.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
