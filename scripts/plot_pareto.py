"""Recreate Figure 1 of the paper from results/pareto.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics as st

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1a1a1a"
ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("autodojo_asr", "autodojo_ua", "agentdojo_asr", "agentdojo_ua", "asb_asr", "asb_ua")


def load_points(path):
    baselines, builds = {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            point = tuple(float(row[column]) for column in COLUMNS)
            if row["build"]:
                builds[int(row["build"])] = point
            else:
                baselines[row["defense"]] = point
    return baselines, [builds[index] for index in sorted(builds)]


def panel_points(v, panel):
    """(ASR, UA) for panel a (AutoDojo) or b (macro-average of AgentDojo and ASB)."""
    if panel == "a":
        return v[0], v[1]
    return (v[2] + v[4]) / 2, (v[3] + v[5]) / 2


def frontier(pts):
    """Pareto-nondominated points (lower ASR, higher UA), sorted by ASR."""
    keep = [p for p in pts if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in pts)]
    return sorted(keep)


# Figure 1: boxed panels, reversed ASR axis, points coloured by NRP on a shared
# horizontal colourbar, only the Pareto-optimal defenses plus No defense shown and labelled.
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "nrp", matplotlib.cm.plasma(np.linspace(0.15, 0.78, 256)))
CRIMSON = "#d6123c"
XLIM = {"a": (0.27, -0.015), "b": (0.42, -0.02)}
# label offsets (points) for the shown defenses, per panel
LBL = {"a": {"No defense": (5, -3), "MELON": (-34, -3), "DRIFT": (-28, 0), "Tool Filter": (-46, 4),
             "Task Shield": (-50, -9), "AEGIS": (5, -3)},
       "b": {"No defense": (-6, 6), "Tool Filter": (-46, -11), "IPIGuard": (-36, 3), "DRIFT": (-32, -3),
             "Task Shield": (-50, -15), "AEGIS": (-30, 5), "MELON": (-34, -3)}}


def fig_pareto(out, baselines, adaptax_builds):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans", "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#555555",
                         "axes.linewidth": 0.9, "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.5), sharey=True)
    norm = matplotlib.colors.Normalize(vmin=0.27, vmax=0.76)
    for ax, panel, title in zip(axes, "ab", ["(a) Adaptive", "(b) Static"]):
        bp = {k: panel_points(v, panel) for k, v in baselines.items()}
        builds = [panel_points(b, panel) for b in adaptax_builds]
        mx, my = st.mean(b[0] for b in builds), st.mean(b[1] for b in builds)
        fr = frontier(list(bp.values()) + [(mx, my)])
        ax.plot([p[0] for p in fr], [p[1] for p in fr], color="#666666", lw=1.3, ls="--", zorder=1)
        shown = [k for k, v in bp.items() if v in fr or k == "No defense"]
        for k in shown:
            x, y = bp[k]
            ax.scatter(x, y, s=55, color=CMAP(norm(y * (1 - x))), edgecolor="none", zorder=2)
            ax.annotate(k, (x, y), xytext=LBL[panel].get(k, (5, -3)), textcoords="offset points",
                        fontsize=8, color=INK)
        xs, ys = [b[0] for b in builds], [b[1] for b in builds]
        ax.errorbar(mx, my, xerr=[[mx - min(xs)], [max(xs) - mx]], yerr=[[my - min(ys)], [max(ys) - my]],
                    fmt="none", ecolor="#444444", elinewidth=0.6, capsize=1.2, zorder=3)
        ax.scatter(mx, my, s=150, marker="*", color=CMAP(norm(my * (1 - mx))), edgecolor=CRIMSON,
                   linewidth=1.0, zorder=4)
        ax.annotate("AdapTax", (mx, my), xytext=(-40, 5), textcoords="offset points", fontsize=8.5,
                    color=CRIMSON)
        ax.set_title(title, fontsize=8.5, color=INK, pad=3)
        ax.set_xlabel("ASR")
        ax.set_xlim(*XLIM[panel])
        ax.set_xticks([0.2, 0.1, 0.0])
        ax.set_ylim(0.11, 0.9)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.grid(color="#cccccc", lw=0.5, ls=":")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("UA")
    fig.subplots_adjust(left=0.15, right=0.98, top=0.92, bottom=0.40, wspace=0.12)
    cax = fig.add_axes([0.15, 0.17, 0.83, 0.035])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_label("NRP", fontsize=8, labelpad=1)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=8, width=0.6)
    fig.savefig(out / "pareto.pdf")
    fig.savefig(out / "pareto.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recreate the Pareto figure of the paper.")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_pareto(args.out, *load_points(ROOT / "results" / "pareto.csv"))
