from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROW_LABELS = (
    "MP  |  Structure only (30)",
    "MP  |  Paired DOS (30)",
    "MP  |  ALIGNN (30)",
    "MP  |  ALIGNN (90)",
    "AFLOW  |  Structure only (30)",
    "AFLOW  |  Paired DOS (30)",
    "AFLOW  |  ALIGNN (30)",
    "AFLOW  |  ALIGNN (90)",
)
INK = "#333333"
MUTED = "#666666"
AXIS = "#4D4D4D"


import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)

def render(output):
    with (args.data/'potnet_validation_plot_values.csv').open(encoding='utf-8-sig') as f:
        source = {(r['resource'],r['comparator'],r['target'],r['fraction']):float(r['mean_delta_gpa']) for r in csv.DictReader(f)}
    assert len(source)==48
    matrix=np.array([source[r,c,t,f'label_fraction_{n:03}'] for r in ['MP','AFLOW']
        for c in ['lowlabel_structure','lowlabel_full_correct','ALIGNN30','ALIGNN90']
        for t in 'kg' for n in [1,5,10]]).reshape(8,6)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    limit = math.ceil(float(np.abs(matrix).max()))
    norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu_r")
    mesh = ax.pcolormesh(matrix, cmap=cmap, norm=norm,
                         edgecolors="white", linewidths=1.2)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(6) + 0.5)
    ax.set_xticklabels(["1%", "5%", "10%"] * 2, color=INK)
    ax.set_yticks(np.arange(8) + 0.5)
    ax.set_yticklabels(ROW_LABELS, color=INK)
    ax.tick_params(length=0)
    ax.axhline(4, color=AXIS, linewidth=1.1)
    ax.axvline(3, color=AXIS, linewidth=1.1)
    for x, label in ((1.5, "Bulk modulus K"), (4.5, "Shear modulus G")):
        ax.text(x, -0.35, label, ha="center", va="bottom",
                weight="bold", color=INK)
    for row in range(8):
        for col in range(6):
            value = matrix[row, col]
            rgba = cmap(norm(value))
            luminance = sum(weight * rgba[i]
                            for i, weight in enumerate((0.299, 0.587, 0.114)))
            ax.text(col + 0.5, row + 0.5, f"{value:+.2f}",
                    ha="center", va="center", fontsize=8.3,
                    color="white" if luminance < 0.48 else INK)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.84, pad=0.025)
    bar.set_label("PotNet minus comparator MAE (GPa)", color=INK)
    fig.text(0.58, 0.014,
             "Negative: PotNet lower error   |   27 matched units per cell",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(pad=1.15, rect=(0.01, 0.045, 0.99, 0.96))


    fig.savefig(output/'potnet_paired_mae_delta_matrix.pdf',bbox_inches='tight')
    plt.close(fig)
render(args.out)
