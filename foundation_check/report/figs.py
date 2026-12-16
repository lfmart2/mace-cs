"""Figures for the foundation-model report, from results/comparison/per_molecule.csv.

    python foundation_check/report/figs.py   (from the repository root)
writes foundation_check/report/fig/parity.pdf and fig/errors.pdf
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "results" / "comparison" / "per_molecule.csv"
OUT = HERE / "fig"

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
COL = {"UMA": "#257de0", "MACE-OMOL-0": "#f47230", "xTB": "#7f7f7f"}
MK = {"UMA": "o", "MACE-OMOL-0": "s", "xTB": "^"}

rows = list(csv.DictReader(open(CSV)))
OUT.mkdir(exist_ok=True)


def col(name, q):
    return np.array([float(r[f"{name}_{q}_eV"]) for r in rows])


# --- parity --------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0))
for ax, q, title in ((axs[0], "IE", "Vertical IE"), (axs[1], "ST", "S–T gap")):
    x = col("dft", q)
    lo, hi = x.min(), x.max()
    for name in ("xTB", "MACE-OMOL-0", "UMA"):
        y = col(name, q)
        label = name
        if name == "xTB":
            shift = float((y - x).mean())
            y = y - shift
            label = "GFN2-xTB, mean shift removed"
        ax.scatter(
            x, y, s=14, marker=MK[name], color=COL[name], alpha=0.85, label=label, linewidths=0
        )
        lo, hi = min(lo, y.min()), max(hi, y.max())
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#191919", lw=0.7, ls="--")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("DFT reference (eV)")
    ax.set_ylabel("predicted (eV)")
    ax.set_title(title, fontsize=9)
handles, labels_ = axs[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "parity.pdf")

# --- per-molecule signed errors -------------------------------------------------------
order = sorted(range(len(rows)), key=lambda i: (rows[i]["split"] != "test", rows[i]["mol_id"]))
labels = [rows[i]["mol_id"].replace("heldout_scaffold_", "H").replace("test_", "T") for i in order]
fig, axs = plt.subplots(2, 1, figsize=(6.3, 4.2), sharex=True)
for ax, q, title in ((axs[0], "IE", "vertical IE"), (axs[1], "ST", "S–T gap")):
    x = np.arange(len(order))
    ref = col("dft", q)[order]
    for name, dx in (("MACE-OMOL-0", -0.17), ("UMA", 0.17)):
        err = (col(name, q)[order] - ref) * 1000
        clip = np.clip(err, -1000, 1000)
        ax.scatter(x + dx, clip, s=12, marker=MK[name], color=COL[name], label=name, linewidths=0)
        for xi, e in zip(x, err, strict=True):
            if abs(e) > 1000:
                ax.annotate(
                    f"{e / 1000:+.1f} eV",
                    (xi + dx, np.sign(e) * 1000),
                    xytext=(0, 5 if e < 0 else -5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if e < 0 else "top",
                    rotation=90,
                    fontsize=6,
                    color=COL["MACE-OMOL-0"],
                )
    ax.axhline(0, color="#191919", lw=0.6)
    ax.axvline(17.5, color="#666666", lw=0.6, ls=":")
    ax.set_ylim(-1200, 400)
    ax.set_ylabel(f"error, {title} (meV)")
tr = axs[0].get_xaxis_transform()
axs[0].text(8.5, 1.02, "test", ha="center", fontsize=8, color="#666666", transform=tr)
axs[0].text(
    27.5, 1.02, "held-out phenoxazines", ha="center", fontsize=8, color="#666666", transform=tr
)
axs[0].legend(loc="lower right", fontsize=7, ncol=2)
axs[1].set_xticks(np.arange(len(order)), labels, rotation=90, fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "errors.pdf")
print("wrote", *sorted(p.name for p in OUT.glob("*.pdf")))
