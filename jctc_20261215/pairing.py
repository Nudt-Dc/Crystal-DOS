"""Plot the change in standardized validation score under matched DOS supervision."""
from pathlib import Path
import csv
import hashlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
SOURCE=args.data/'validation_run_metrics.csv'
OUT=args.out/'crystal_dos_pairing.pdf'
HERO,POINT,INK,MUTED='#D55E00','#5F8FB8','#333333','#666666'
CS_SUPPORT_COLORS={'axis':'#4D4D4D','neutral_mid':'#767676'}
FRACTIONS = ("label_fraction_001", "label_fraction_005", "label_fraction_010")
PAIRED, SHUFFLED = "lowlabel_full_correct", "lowlabel_full_shuffled"
with SOURCE.open(newline="", encoding="utf-8-sig") as handle:
    records = list(csv.DictReader(handle))

groups = {}
for resource in ("MP", "AFLOW"):
    for fraction in FRACTIONS:
        variants = {}
        for variant in (PAIRED, SHUFFLED):
            selected = [r for r in records if (r["resource"], r["fraction"], r["variant"]) ==
                        (resource, fraction, variant)]
            mapped = {(r["fold"], r["seed"]): float(r["selection_score"]) for r in selected}
            assert len(selected) == len(mapped) == 27
            variants[variant] = mapped
        assert variants[PAIRED].keys() == variants[SHUFFLED].keys()
        keys = sorted(variants[PAIRED])  # Same order and subtraction as original script.
        delta = np.array([variants[PAIRED][key] - variants[SHUFFLED][key] for key in keys])
        groups[resource, fraction] = (keys, delta)

all_delta = np.concatenate([value[1] for value in groups.values()])
assert len(all_delta) == 162 and np.isfinite(all_delta).all()
limit = max(abs(all_delta)) * 1.12  # Original limits, not tightened to amplify effect.
offsets = np.linspace(-.23, .23, 27)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": .03,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": .65,
    "axes.edgecolor": CS_SUPPORT_COLORS["axis"], "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True)
for ax, resource, letter in zip(axes, ("MP", "AFLOW"), ("a", "b")):
    for row, fraction in enumerate(FRACTIONS):
        keys, delta = groups[resource, fraction]
        scatter = ax.scatter(delta, row + offsets, s=17, color=POINT, alpha=.48,
                             edgecolors="white", linewidths=.25, zorder=3)
        mean = ax.scatter([delta.mean()], [row], s=52, marker="D", color=HERO,
                          edgecolors="white", linewidths=.8, zorder=5)
        assert np.array_equal(scatter.get_offsets()[:, 0], delta)
        assert np.array_equal(scatter.get_offsets()[:, 1], row + offsets)
        assert float(mean.get_offsets()[0, 0]) == float(delta.mean())
    ax.axvline(0, color=CS_SUPPORT_COLORS["neutral_mid"], linewidth=.9,
               linestyle=(0, (4, 3)), zorder=1)
    ax.set_title(f"({letter})  {resource}", loc="left", fontweight="bold", fontsize=10, pad=23)
    ax.text(.015, 1.035, "Paired DOS lower", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, color=HERO)
    ax.text(.985, 1.035, "Shuffled DOS lower", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_yticks([0, 1, 2], ["1%", "5%", "10%"])
    ax.set_xticks([-.04, -.02, 0, .02, .04])
    ax.set_xlim(-limit, limit)
    ax.set_ylim(2.5, -.5)
    ax.tick_params(axis="both", which="both", top=False, right=False, labeltop=False,
                   labelright=False, labelleft=True, length=3, width=.65)
    ax.set_xlabel("Standardized score ΔS (paired − shuffled)", labelpad=5)
axes[0].set_ylabel("Elastic training labels", labelpad=6)
legend = fig.legend(handles=[
    Line2D([], [], marker="o", markerfacecolor=POINT, markeredgecolor="white", alpha=.48,
           markersize=5, linestyle="None", label="Matched partition–seed unit"),
    Line2D([], [], marker="D", markerfacecolor=HERO, markeredgecolor="white",
           markersize=6.7, linestyle="None", label="Mean of 27 units"),
], loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False,
    handletextpad=.6, columnspacing=2.0)
legend.get_texts()[1].set_color(HERO)
legend.get_texts()[1].set_fontweight("bold")
fig.text(.5, .018, "27 matched units per budget · Validation only", ha="center",
         va="bottom", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, .085, 1, .90), pad=.7, w_pad=1.5)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for ax in axes:
    assert np.array_equal(ax.get_xlim(), (-limit, limit))
    assert np.array_equal(ax.get_ylim(), (2.5, -.5))
    for text in [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label, *ax.texts,
                 *ax.get_xticklabels(), *ax.get_yticklabels()]:
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
fig.savefig(OUT)
plt.close(fig)
print("PASS: 162 paired differences, six means, original offsets and axis range preserved.")
