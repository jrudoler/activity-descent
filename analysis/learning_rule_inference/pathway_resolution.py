"""Estimate detectable field-response rotations in a fixed published projection."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .pathway_contrast import ARCHIVE_SHA, data_array


def rank_one(vectors):
    """Project two contrasts onto their optimal common axis with nonnegative gains."""
    gram = vectors @ vectors.swapaxes(-1, -2)
    _, basis = np.linalg.eigh(gram)
    weights = basis[..., -1]
    # Opposite-signed coefficients violate the gain restriction. The optimal
    # solution is then on the boundary and retains the larger contrast alone.
    boundary = gram[..., 0, 1] <= 0
    keep = gram[..., 0, 0] >= gram[..., 1, 1]
    weights[boundary, 0] = keep[boundary]
    weights[boundary, 1] = ~keep[boundary]
    fitted_axis = (vectors * weights[..., None]).sum(axis=1)
    return fitted_axis[:, None, :] * weights[..., None]


def score(vectors):
    half = vectors.shape[2] // 2
    discrepancy = vectors[:, 2:] - vectors[:, :2]
    first = discrepancy[:, :, :half].mean(axis=2)
    second = discrepancy[:, :, half:].mean(axis=2)
    error = np.zeros(len(first))
    for train, test in ((first, second), (second, first)):
        error += ((rank_one(train) - test) ** 2 - (train - test) ** 2).sum(axis=(1, 2))
    energy = (first**2 + second**2).sum(axis=(1, 2))
    return error / energy


def draw_scores(rng, residuals, control, gain, degrees, scheme, count):
    slots = residuals.shape[1]
    block_size = 1 if scheme == "independent_rows" else 4
    groups = 1 if scheme == "paired_blocks" else 4
    starts = rng.integers(slots, size=(count, groups, slots // block_size, 1))
    indices = ((starts + np.arange(block_size)) % slots).reshape(count, groups, slots)
    rows = residuals[np.arange(4)[None, :, None], indices]
    unit = control / np.linalg.norm(control)
    transverse = rng.standard_normal((count, len(unit)))
    transverse -= (transverse @ unit)[:, None] * unit
    transverse /= np.linalg.norm(transverse, axis=1, keepdims=True)
    angle = np.radians(degrees)
    direction = np.cos(angle) * unit + np.sin(angle) * transverse
    rows[:, 2] += control
    rows[:, 3] += (gain * np.linalg.norm(control) * direction)[:, None]
    return score(rows)


def analyze(path, count=2000):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Source data checksum mismatch")
    with ZipFile(path) as archive:
        projected = data_array(archive, 4, "neur_states_4cond_preparation.npy")
    x = projected[:, 2700:3000].mean(axis=1).reshape(4, 20, 3)
    means = x.mean(axis=1)
    delta = means[2:] - means[:2]
    residuals = x - means[:, None, :]
    gains = [0.5, np.linalg.norm(delta[1]) / np.linalg.norm(delta[0]), 2.0]
    schemes = ["independent_rows", "independent_blocks", "paired_blocks"]
    calibration = np.random.default_rng(304910)
    evaluation = np.random.default_rng(304911)
    cutoffs = []
    for scheme in schemes:
        for gain in gains:
            scores = draw_scores(calibration, residuals, delta[0], gain, 0, scheme, count)
            index = int(np.ceil((count + 1) * 0.95)) - 1
            cutoffs.append(dict(scheme=scheme, gain=gain, cutoff=float(np.sort(scores)[index])))
    cutoff = max(r["cutoff"] for r in cutoffs)
    rows = []
    for scheme in schemes:
        for gain in gains:
            for angle in (0, 15, 30, 45, 60, 90):
                scores = draw_scores(evaluation, residuals, delta[0], gain, angle, scheme, count)
                rows.append(dict(scheme=scheme, gain=gain, angle=angle, detected=int((scores > cutoff).sum())))
    return dict(count=count, observed=float(score(x[None])[0]), cutoff=cutoff, calibration=cutoffs, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.archive)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
