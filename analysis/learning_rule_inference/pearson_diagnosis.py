"""Reproduce the Pearson flags and test a direction-specific correlation on fresh networks."""

import argparse
import csv
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from . import campaign, core
from .provenance import digest


PRIMARY = ("gd", "preconditioned", "feedback-0.1", "feedback-1")
MIXTURES = (0, .1, .25, .5, .75, 1)
SIGNS = np.array(list(product((-1, 1), repeat=8)))


def unit_vectors(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pearson(x, y):
    x = unit_vectors(x - x.mean(axis=-1, keepdims=True))
    y = unit_vectors(y - y.mean(axis=-1, keepdims=True))
    return (x*y).sum(axis=-1)


def lower_median(x):
    k = (len(x)-1)//2
    return float(np.partition(x, k)[k])


def describe(initial, state, x, errors, observations, split):
    _, _, pre = core.forward(state, x)
    active = (pre[-1][:, 0] > 0).numpy()
    kernel = core.kernels(state, x)[-1][:, 0].numpy()
    gradient = (errors @ state.decoder).numpy()
    candidate = campaign.align_feedback(initial, .1).readout_feedback
    rival = (errors @ candidate.transpose(-1, -2)).numpy()
    sham_matrix = []
    for seed, decoder in zip(state.seeds, state.decoder.numpy(), strict=True):
        rng = np.random.default_rng([seed, 70345])
        random = rng.normal(size=decoder.shape)
        sham_matrix.append(.9*decoder + .1*random*np.linalg.norm(decoder)/np.linalg.norm(random))
    sham = errors.numpy() @ np.stack(sham_matrix)
    gd_response = observations["gd"]
    rows = []
    for rule, response in observations.items():
        for i, seed in enumerate(state.seeds):
            mask = active[i]
            g, v = gradient[i], response[i]
            gm, vm = g[:, mask], v[:, mask]
            r = pearson(g, v)
            masked = pearson(gm, vm)
            np.testing.assert_allclose(errors[i, :8], np.eye(8))
            np.testing.assert_allclose(errors[i, 8:16], -np.eye(8))
            pair = (r[:8]+r[8:16])/2
            p = np.mean(SIGNS @ pair >= pair.sum()-1e-12)
            target = g @ kernel[i].T
            truth = gd_response[i]
            directional_cos = (unit_vectors(v)*unit_vectors(truth)).sum(-1)
            angle = np.degrees(np.arccos(np.clip(directional_cos, -1., 1.)))
            held = slice(16, None)
            def preference(candidate_gradient):
                candidate_r = pearson(candidate_gradient[i, held][:, mask], vm[held])
                return float((candidate_r-masked[held]).mean())
            rows.append(dict(split=split, seed=seed, rule=rule, active=int(mask.sum()),
                             r=lower_median(r), active_r=lower_median(masked),
                             basis_sign_p=float(p), rival_preference=preference(rival),
                             sham_preference=preference(sham),
                             angle_from_gd=float(np.median(angle)),
                             gd_first_order_error=float(np.linalg.norm(truth-target)/np.linalg.norm(truth)),
                             gradient_energy_active=float((gm*gm).sum()/(g*g).sum())))
    return rows


def archived(directory):
    rows = []
    for split in ("calibration", "evaluation"):
        paths = sorted(directory.glob(f"primary-{split}-s*.json"))
        if len(paths) != 10:
            raise ValueError("Expected ten primary shards per split")
        for path in paths:
            report = json.loads(path.read_text())
            arrays = path.with_suffix(".pt")
            if digest(arrays) != report["arrays_sha256"]:
                raise ValueError(f"Archive checksum mismatch for {path}")
            b = torch.load(arrays, mmap=True, map_location="cpu", weights_only=True)
            state = core.State(**next(c["state"] for c in b["checkpoints"] if c["step"] == 1000))
            initial = core.State(**b["initial"])
            def chosen(row):
                return row["rule"] in PRIMARY and row["response_noise"] == 0 and row["checkpoint_step"] == 1000
            obs = {r["rule"]:r for r in b["observations"] if chosen(r)}
            g = b["probe_errors"] @ state.decoder
            for item in obs.values():
                torch.testing.assert_close(item["g"], g)
            batch = describe(initial, state, b["inputs"], b["probe_errors"],
                             {k:item["v"].numpy() for k,item in obs.items()}, split)
            assert report["seeds"] == state.seeds
            for result in filter(chosen, report["results"]):
                values = [r["r"] for r in batch if r["rule"] == result["rule"]]
                np.testing.assert_allclose(values, 1-np.array(result["scores"]["pearson"]), atol=2e-12, rtol=0)
            rows.extend(batch)
    return rows


def fresh(first, count):
    rows = []
    for start in range(first, first+count, 20):
        seeds = list(range(start, min(start+20, first+count)))
        initial = core.initialize(seeds, 64, 2, 8).to("cpu")
        data, targets = core.bar_data(seeds, 8)
        state = initial
        previous = 0
        for stop in (200, 1000):
            state, _ = core.train(state, data, targets, stop-previous, .005,
                                  seed=first+(start-first)//20*100+stop+700)
            previous = stop
        errors, _ = core.probe_errors(seeds, 8, 16)
        norms = campaign.magnitude_errors(seeds, 8)
        x = data[:, :1]
        probes = x.expand(-1, errors.shape[1], -1)
        options = [("gd", "gd", state), ("preconditioned", "preconditioned", state)]
        for mix in MIXTURES:
            feedback = campaign.align_feedback(initial, mix)
            model = replace(state, feedback=feedback.feedback, readout_feedback=feedback.readout_feedback)
            options.append((f"feedback-{mix:g}", "feedback", model))
        observations = {}
        for label, rule, model in options:
            _, v, _ = campaign.matched_observation(model, probes, errors, norms, rule, 1e-4)
            observations[label] = v.numpy()
        rows.extend(describe(initial, state, x, errors, observations, "fresh"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("archive", "fresh"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("data/generated/inference/confirmatory-v1"))
    parser.add_argument("--first", type=int, default=1700000)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = archived(args.directory) if args.mode == "archive" else fresh(args.first, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
