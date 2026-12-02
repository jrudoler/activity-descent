"""Summarize alignment, paired shifts, and sensitivity at fixed calibration cutoffs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluate import conformal_cutoff


METRICS = {"all": ("r", -1), "active": ("active_r", -1),
           "specified_rival": ("rival_preference", 1), "decoy": ("sham_preference", 1)}


def read(directory):
    groups = {}
    for name in ("archive", "fresh"):
        with (directory / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                key = (r.pop("split"), r.pop("rule"))
                seed = int(r.pop("seed"))
                by_seed = groups.setdefault(key, {})
                if seed in by_seed:
                    raise ValueError(f"Duplicate seed in {key}")
                by_seed[seed] = {k:float(v) for k,v in r.items()}
    seed_sets = [set(groups[s,"gd"]) for s in ("calibration","evaluation","fresh")]
    assert all(len(v) == 200 for v in seed_sets) and len(set.union(*seed_sets)) == 600
    for (split, _), data in groups.items():
        assert set(data) == set(groups[split,"gd"])
    return {key:{k:np.array([group[i][k] for i in sorted(group)]) for k in next(iter(group.values()))}
            for key,group in groups.items()}


def analyze(groups):
    cut = {}
    for metric,(field,sign) in METRICS.items():
        cut[metric] = {rule:conformal_cutoff(sign*groups["calibration",rule][field])
                       for rule in ("gd","preconditioned")}
    rows = []
    for (split, rule), v in groups.items():
        if split == "calibration":
            continue
        ref = groups[split,"gd"]
        row = dict(split=split, rule=rule, r_median=float(np.median(v["r"])),
                   r_range=[float(v["r"].min()),float(v["r"].max())],
                   active_median=float(np.median(v["active_r"])),
                   sign_detected=int((v["basis_sign_p"] <= .05).sum()),
                   angle_from_gd=float(np.median(v["angle_from_gd"])))
        for metric,(field,sign) in METRICS.items():
            score = sign*v[field]
            null = sign*ref[field]
            gaps = score[:,None] - null
            row[metric] = dict(flagged=int((score>max(cut[metric].values())).sum()),
                               gd_only_cutoff_count=int((score>cut[metric]["gd"]).sum()),
                               auc=float(np.mean((gaps>0)+.5*(gaps==0))))
        rows.append(row)
    gd, fb = (groups["evaluation",r] for r in ("gd","feedback-0.1"))
    delta = fb["r"]-gd["r"]
    rng = np.random.default_rng(18495)
    med = np.median(delta[rng.integers(200,size=(10000,200))],axis=1)
    flagged = -gd["r"] > max(cut["all"].values())
    diag = dict(paired_median=float(np.median(delta)), paired_bootstrap_interval=np.quantile(med,[.025,.975]).tolist(),
                smaller_in=int((delta<0).sum()), paired_r=float(np.corrcoef(gd["r"],fb["r"])[0,1]),
                gd_iqr=np.quantile(gd["r"],[.25,.75]).tolist(),
                common_flags=int((flagged & (-fb["r"]>max(cut["all"].values()))).sum()),
                flagged_vs_other={k:[float(np.median(gd[k][m])) for m in (flagged,~flagged)]
                                  for k in ("active","gradient_energy_active","r","active_r","gd_first_order_error")},
                max_gd_first_order_error=float(gd["gd_first_order_error"].max()),
                r_with_active_count=float(np.corrcoef(gd["r"],gd["active"])[0,1]))
    return dict(cutoffs=cut, evaluation=rows, diagnostic=diag)


def plot(groups, report, path):
    import matplotlib.pyplot as plt

    fig, (pair, dose) = plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    gd, fb = (groups["evaluation",r]["r"] for r in ("gd","feedback-0.1"))
    cutoff = -max(report["cutoffs"]["all"].values())
    pair.plot([.4,.8],[.4,.8],color=".65",lw=1)
    pair.scatter(gd,fb,s=16,color="#23668a",alpha=.7)
    pair.axvline(cutoff,ls=":",color="#933807")
    pair.axhline(cutoff,ls=":",color="#933807")
    pair.set(xlim=(.4,.8),ylim=(.4,.8),aspect="equal",xlabel="Pearson r under ordinary GD",
             ylabel="Pearson r under 10% biased feedback",title="Same 200 checkpoints")
    rows = sorted([r for r in report["evaluation"] if r["split"]=="fresh" and r["rule"].startswith("feedback-")],
                  key=lambda r:float(r["rule"].split("-")[1]))
    x = [100*float(r["rule"].split("-")[1]) for r in rows]
    for metric, label, color in (("all","All neurons","#23668a"),("active","Active neurons","#aa4a1f")):
        dose.plot(x,[r[metric]["flagged"]/200 for r in rows],marker="o",label=label,color=color)
    dose.axhline(.05,ls=":",color=".45")
    dose.set(xlabel="Random component in fixed feedback (%)",ylabel="Fraction flagged for weak alignment",
             title="200 fresh networks",ylim=(-.035,1.06))
    dose.legend(frameon=False)
    for ax in (pair,dose):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(path,dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    directory = parser.parse_args().directory
    groups = read(directory)
    report = analyze(groups)
    (directory/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(groups,report,directory/"pearson-diagnosis.png")
