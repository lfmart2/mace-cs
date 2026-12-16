"""Figures of the report (docs/report/fig/). Numbers are copied from docs/results/summary.md;
learning curves are read from docs/results/learning_curves.csv. Run: python docs/report/figs.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig"
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": "#191919",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)
C = {"Built-in": "#257de0", "B (one-hot)": "#f47230", "C (FiLM)": "#00b894"}
H = {"Built-in": "", "B (one-hot)": "////", "C (FiLM)": "...."}
models = list(C)
# gap MAEs (meV), mean, std, n=3
gaps = {
    "Test IE": ([201, 166, 204], [13, 13, 21]),
    "Test S–T": ([109, 93, 112], [3, 8, 5]),
    "Held-out IE": ([776, 677, 707], [44, 43, 29]),
    "Held-out S–T": ([580, 463, 548], [60, 36, 86]),
}
fig, ax = plt.subplots(figsize=(6.3, 2.7))
x = np.arange(len(gaps))
w = 0.26
for j, m in enumerate(models):
    mu = [gaps[k][0][j] for k in gaps]
    sd = [gaps[k][1][j] for k in gaps]
    ax.bar(
        x + (j - 1) * w,
        mu,
        w * 0.92,
        yerr=sd,
        color=C[m],
        hatch=H[m],
        edgecolor="white",
        linewidth=0,
        error_kw=dict(ecolor="#191919", elinewidth=0.8, capsize=2),
        label=m,
    )
ax.set_xticks(x, list(gaps))
ax.set_ylabel("MAE vs GFN2-xTB (meV)")
ax.set_ylim(0, 1000)
ax.legend(ncol=3, loc="upper left")
ax.set_title(
    "Same-geometry gap errors, mean ± sample std over 3 seeds (A off scale: 2.5–12.5 eV)",
    fontsize=8.5,
    color="#666666",
)
fig.tight_layout()
fig.savefig(OUT / "gaps.pdf")
# per-state energy MAE test & heldout
E = {
    "test": {
        "Built-in": ([2.14, 6.38, 4.20], [0.22, 0.52, 0.21]),
        "B (one-hot)": ([2.57, 5.79, 4.07], [0.22, 0.25, 0.25]),
        "C (FiLM)": ([2.15, 6.41, 4.24], [0.28, 0.58, 0.29]),
    },
    "held-out scaffold": {
        "Built-in": ([13.29, 10.07, 5.50], [2.83, 1.53, 0.70]),
        "B (one-hot)": ([12.29, 8.28, 4.81], [0.81, 0.51, 0.56]),
        "C (FiLM)": ([13.03, 8.40, 5.10], [1.93, 2.24, 0.60]),
    },
}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
for ax, (split, d) in zip(axs, E.items(), strict=True):
    x = np.arange(3)
    for j, m in enumerate(models):
        ax.bar(
            x + (j - 1) * w,
            d[m][0],
            w * 0.92,
            yerr=d[m][1],
            color=C[m],
            hatch=H[m],
            edgecolor="white",
            linewidth=0,
            error_kw=dict(ecolor="#191919", elinewidth=0.8, capsize=2),
            label=m,
        )
    ax.set_xticks(x, ["singlet", "cation", "triplet"])
    ax.set_title(split, fontsize=9)
axs[0].set_ylabel("energy MAE (meV/atom)")
axs[0].legend(loc="upper left", fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "energies.pdf")
# cost vs accuracy
fig, ax = plt.subplots(figsize=(3.3, 2.6))
cost = {
    "Built-in": (9.7, 0.5, 201, 13),
    "B (one-hot)": (15.3, 1.0, 166, 13),
    "C (FiLM)": (9.6, 0.3, 204, 21),
}
mk = {"Built-in": "o", "B (one-hot)": "s", "C (FiLM)": "^"}
off = {"Built-in": (-10, 12), "B (one-hot)": (-10, 8), "C (FiLM)": (12, -14)}
for m, (t, ts, e, es) in cost.items():
    ax.errorbar(
        t,
        e,
        xerr=ts,
        yerr=es,
        fmt=mk[m],
        ms=7,
        color=C[m],
        mec="white",
        mew=1.5,
        ecolor="#666666",
        elinewidth=0.8,
        capsize=2,
    )
    ax.annotate(
        m,
        (t, e),
        textcoords="offset points",
        xytext=off[m],
        fontsize=8,
        color="#191919",
        ha="left" if off[m][0] > 0 else "right",
    )
ax.set_xlabel("training time per run (h)")
ax.set_ylabel("test vertical IE MAE (meV)")
ax.set_xlim(8, 17)
ax.set_ylim(140, 235)
fig.tight_layout()
fig.savefig(OUT / "cost.pdf")
# learning curves (from results/learning_curves.csv, exported on the laptop)
path = HERE.parent / "results" / "learning_curves.csv"
d = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(path)):
    d[r["model"]][int(r["epoch"])].append((float(r["val_E_meV_atom"]), float(r["val_F_meV_A"])))
names = {"A": "A (no state)", "builtin": "Built-in", "B": "B (one-hot)", "C": "C (FiLM)"}
col = {"A": "#666666", "builtin": C["Built-in"], "B": C["B (one-hot)"], "C": C["C (FiLM)"]}
ls = {"A": ":", "builtin": "-", "B": "--", "C": "-."}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7))
for k, ax in enumerate(axs):
    for m in ["A", "builtin", "B", "C"]:
        ep = sorted(d[m])
        v = np.array([[x[k] for x in d[m][e]] for e in ep])
        ax.fill_between(ep, v.min(1), v.max(1), color=col[m], alpha=0.18, linewidth=0)
        ax.plot(ep, v.mean(1), color=col[m], lw=1.6, ls=ls[m], label=names[m])
    ax.axvline(30.5, color="#999999", lw=0.8)
    ax.set_xlabel("epoch")
axs[0].set_yscale("log")
axs[0].set_ylabel("validation energy MAE (meV/atom)")
axs[0].text(31, 60, "Stage Two", fontsize=7.5, color="#666666")
axs[1].set_ylabel("validation force MAE (meV/Å)")
axs[1].set_ylim(40, 200)
axs[1].legend(fontsize=7.5, loc="center right")
fig.tight_layout()
fig.savefig(OUT / "learning.pdf")
