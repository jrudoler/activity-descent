"""Plot measured neural responses and conditional resolution of the rotation assay."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    data = read("comparison.json")["field_contrasts"]["preparation_-300_0"]
    resolution = read("resolution.json")
    fig, (axes, transfer, power) = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#236997", "#a74222"]
    angle = np.radians(data["angle"])
    for length, direction, color in zip(data["norm"], [0, angle], colors):
        end = length * np.array([np.cos(direction), np.sin(direction)])
        axes.annotate("", xy=end, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=3))
    axes.text(4.4, .9, "Pathway intact", color=colors[0])
    axes.text(.3, 10.8, "Disrupted", color=colors[1])
    axes.text(1, 3.3, f'{data["angle"]:.1f}°', fontweight="bold")
    axes.set(xlim=(-2, 11.2), ylim=(-1.4, 12.8), aspect="equal", xlabel="Along intact response",
             ylabel="Perpendicular component")
    axes.set_title("A   Field-induced activity", loc="left", fontweight="bold")
    matrix = np.asarray(data["interleaved"]["auc_axis_by_context"])
    transfer.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    for (i, j), value in np.ndenumerate(matrix):
        transfer.text(j, i, f"{value:.3f}", ha="center", va="center",
                      color="white" if value > .75 else "black", fontweight="bold")
    transfer.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Intact", "Disrupted"],
                 yticklabels=["Intact", "Disrupted"], xlabel="Test context", ylabel="Training context")
    transfer.set_title("B   Field detection (AUC)", loc="left", fontweight="bold")
    for scheme, style, label in [("independent_rows", "-", "Independent rows"),
                                  ("independent_blocks", "--", "Separate blocks"),
                                  ("paired_blocks", ":", "Paired blocks")]:
        rows = [r for r in resolution["rows"] if r["scheme"] == scheme and 1 < r["gain"] < 2]
        power.plot([r["angle"] for r in rows], [r["detected"] / resolution["count"] for r in rows],
                   linestyle=style, marker=".", label=label)
    power.axhline(.8, c="0.55", lw=1, zorder=-1)
    power.set(xlim=(-2, 93), ylim=(-.04, 1.04), xticks=[0, 15, 30, 45, 60, 90],
              yticks=[0,.25,.5,.75,1], xlabel="Imposed rotation (degrees)", ylabel="Fraction detected")
    power.legend(frameon=False, fontsize=8, loc="lower right")
    power.set_title("C   Recovery in simulation", loc="left", fontweight="bold")
    for ax in (axes, power):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "cortical-field-response.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
