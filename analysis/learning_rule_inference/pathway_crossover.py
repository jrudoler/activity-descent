"""Construct a one-weight GD model and a storage model for the two observed contrasts."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .pathway_contrast import ARCHIVE_SHA, data_array


def predictions(contrast):
    norms = np.linalg.norm(contrast, axis=1, keepdims=True)
    bisector = (contrast / norms).sum(axis=0)
    decoder = bisector / np.linalg.norm(bisector)
    sensitivity = contrast @ decoder
    if not np.all(sensitivity > 0):
        raise ValueError("Both observed vectors must advance the chosen output.")
    # z is one synaptic weight. With signed unit output error and eta=1,
    # d(output)/dz is the weight increment for a squared-error GD step.
    jacobian = contrast / np.sqrt(sensitivity[:, None])
    weight_update = jacobian @ decoder
    gd = weight_update[:, None, None] * jacobian[None, :, :]
    storage = np.broadcast_to(contrast[:, None, :], gd.shape).copy()
    np.testing.assert_allclose(gd[[0, 1], [0, 1]], contrast)
    np.testing.assert_allclose(storage[[0, 1], [0, 1]], contrast)
    angle = np.rad2deg(np.arccos(np.clip((gd * storage).sum(axis=2)
        / (np.linalg.norm(gd, axis=2) * np.linalg.norm(storage, axis=2)), -1, 1)))
    return dict(decoder=decoder.tolist(), jacobian=jacobian.tolist(),
                weight_update=weight_update.tolist(), gd=gd.tolist(), storage=storage.tolist(),
                gd_norm=np.linalg.norm(gd, axis=2).tolist(), storage_norm=np.linalg.norm(storage, axis=2).tolist(),
                angle_between_models=angle.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Source data checksum mismatch")
    with ZipFile(args.archive) as archive:
        x = data_array(archive, 4, "neur_states_4cond_preparation.npy")
    means = x[:, 2700:3000].mean(axis=1).reshape(4, 20, 3).mean(axis=1)
    result = predictions(means[2:] - means[:2])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
