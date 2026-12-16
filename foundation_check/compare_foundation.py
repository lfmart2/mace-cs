"""Compare foundation-MLIP vertical gaps with DFT and GFN2-xTB on the DFT-check molecules.

Reference: the stability-corrected wB97X-D3(BJ)/def2-SVP energies of the DFT spot check
(dft_check/, DECISIONS_LOG rows 29-30a), loaded with the same functions that produced the
published DFT-check tables (dft_check/compare_dft_xtb.py), so the reference numbers are
identical. Predictors: GFN2-xTB (from xtb_reference.json) and every folder of
predict_gaps.py results given with --pred NAME=DIR.

For each predictor and each split (test, heldout_scaffold, all), for the vertical IE and the
S-T gap, errors are predictor minus DFT: mean signed error (MSE), MAE, RMSE, MAE after
removing the mean shift, Pearson r and Spearman rho.

The foundation models were trained on OMol25 (wB97M-V/def2-TZVPD), a different functional
and a larger basis than the reference here, so part of any difference is the level of
theory, not model error. Molecules missing from a predictor's folder are listed, never
dropped silently; statistics use only molecules that every predictor has.

Usage (from the repository root):
    python foundation_check/compare_foundation.py \
        --reference dft_check/results/xtb_reference.json \
        --dft-results dft_check/results/dft --stability dft_check/results/stability \
        --pred MACE-OMOL-0=foundation_check/results/mace-omol \
        --pred UMA=foundation_check/results/uma \
        --out foundation_check/results/comparison
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DFT_MODULE = HERE.parent / "dft_check" / "compare_dft_xtb.py"
QUANTITIES = ("IE", "ST")


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("compare_dft_xtb", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_predictions(folder: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        rec = json.loads(f.read_text())
        out[rec["mol_id"]] = rec
    return out


def dft_rows(dftmod, reference: dict, dft_results: Path, stability: Path | None, s2_tol: float):
    dft = dftmod.load_dft(dft_results)
    notes = dftmod.apply_stability(dft, stability) if stability else []
    return dftmod.build_table(reference, dft, s2_tol), notes


def build_table(base_rows: list[dict], preds: dict[str, dict[str, dict]]):
    """One row per molecule with DFT, xTB and every predictor's gaps.

    Returns (rows, missing) where missing maps predictor name to the molecules it lacks.
    A prediction whose atom count differs from the reference raises ValueError: it was
    made at another geometry and cannot be compared.
    """
    missing = {name: [] for name in preds}
    rows = []
    for r in base_rows:
        row = {
            "mol_id": r["mol_id"],
            "split": r["split"],
            "n_atoms": r["n_atoms"],
            "dft_IE_eV": r["dft_IE_eV"],
            "dft_ST_eV": r["dft_ST_eV"],
            "xTB_IE_eV": r["xtb_IE_eV"],
            "xTB_ST_eV": r["xtb_ST_eV"],
            "dft_flags": r["flags"],
        }
        complete = True
        for name, pred in preds.items():
            p = pred.get(r["mol_id"])
            if p is None:
                missing[name].append(r["mol_id"])
                complete = False
                continue
            if p["n_atoms"] != r["n_atoms"]:
                raise ValueError(
                    f"{name} {r['mol_id']}: {p['n_atoms']} atoms, reference has {r['n_atoms']}"
                )
            row[f"{name}_IE_eV"] = p["IE_eV"]
            row[f"{name}_ST_eV"] = p["ST_eV"]
        if complete:
            rows.append(row)
    return rows, missing


def summarise(dftmod, rows: list[dict], names: list[str]) -> dict:
    """summary[predictor][split][quantity] = statistics of predictor - DFT."""
    out = {}
    splits = sorted({r["split"] for r in rows}) + ["all"]
    for name in names:
        out[name] = {}
        for split in splits:
            sel = [r for r in rows if split == "all" or r["split"] == split]
            out[name][split] = {}
            for q in QUANTITIES:
                s = dftmod.stats(
                    np.array([r[f"{name}_{q}_eV"] for r in sel]),
                    np.array([r[f"dft_{q}_eV"] for r in sel]),
                )
                s["pred_mean_eV"] = s.pop("xtb_mean_eV")
                err = np.array([r[f"{name}_{q}_eV"] - r[f"dft_{q}_eV"] for r in sel])
                s["median_AE_meV"] = float(np.median(np.abs(err)) * 1000) if len(err) else None
                s["max_AE_meV"] = float(np.abs(err).max() * 1000) if len(err) else None
                out[name][split][q] = s
    return out


def fmt(v, nd=0):
    return "–" if v is None else f"{v:.{nd}f}"


def write_markdown(path: Path, rows, summary, names, method: str, missing, notes) -> None:
    lines = [
        f"# Foundation MLIPs and GFN2-xTB vs DFT ({method}) vertical gaps",
        "",
        "Same geometry (GFN2-xTB singlet minimum) for all three states and all methods. "
        "Errors are predictor − DFT. The foundation models were trained on OMol25 "
        "(ωB97M-V/def2-TZVPD), not on the reference method.",
        "",
        "| predictor | set | quantity | n | DFT mean (eV) | pred. mean (eV) | MSE (meV) "
        "| MAE (meV) | median AE (meV) | max AE (meV) | RMSE (meV) | MAE, shift removed (meV) "
        "| Pearson r | Spearman ρ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for split, block in summary[name].items():
            for q, s in block.items():
                lines.append(
                    f"| {name} | {split} | {'vertical IE' if q == 'IE' else 'S–T gap'} | "
                    f"{s['n']} | {fmt(s['dft_mean_eV'], 2)} | {fmt(s['pred_mean_eV'], 2)} | "
                    f"{fmt(s['MSE_meV'])} | {fmt(s['MAE_meV'])} | {fmt(s['median_AE_meV'])} | "
                    f"{fmt(s['max_AE_meV'])} | {fmt(s['RMSE_meV'])} | "
                    f"{fmt(s['MAE_shift_removed_meV'])} | {fmt(s['pearson_r'], 3)} | "
                    f"{fmt(s['spearman_rho'], 3)} |"
                )
    head = " | ".join(f"IE {n} | S–T {n}" for n in names)
    lines += [
        "",
        "## Per molecule (eV)",
        "",
        f"| mol_id | split | atoms | IE DFT | S–T DFT | {head} |",
        "|---|---|---|---|---|" + "---|" * (2 * len(names)),
    ]
    for r in rows:
        vals = " | ".join(f"{r[f'{n}_IE_eV']:.3f} | {r[f'{n}_ST_eV']:.3f}" for n in names)
        lines.append(
            f"| {r['mol_id']} | {r['split']} | {r['n_atoms']} | {r['dft_IE_eV']:.3f} | "
            f"{r['dft_ST_eV']:.3f} | {vals} |"
        )
    for name, mols in missing.items():
        if mols:
            lines += ["", f"Missing from {name} (left out of all statistics): {', '.join(mols)}"]
    if notes:
        lines += ["", f"DFT open-shell energies after stability analysis; {len(notes)} lowered."]
    path.write_text("\n".join(lines) + "\n")


def parity_plot(path: Path, rows, names) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#1f5fa8", "#c2571a", "#2e8b57", "#7b4ea3"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    for ax, q, title in ((axes[0], "IE", "Vertical IE"), (axes[1], "ST", "S–T gap")):
        x = np.array([r[f"dft_{q}_eV"] for r in rows])
        lo, hi = x.min(), x.max()
        for i, name in enumerate(names):
            y = np.array([r[f"{name}_{q}_eV"] for r in rows])
            label = name
            if name == "xTB":
                shift = float((y - x).mean())
                y = y - shift
                label = f"xTB − {shift:+.2f} eV (mean shift)"
            ax.scatter(x, y, s=16, color=colours[i % len(colours)], label=label, alpha=0.85)
            lo, hi = min(lo, y.min()), max(hi, y.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.5", lw=1, ls="--")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("DFT ωB97X-D3(BJ)/def2-SVP (eV)")
        ax.set_ylabel("predicted (eV)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--dft-results", type=Path, required=True)
    ap.add_argument("--stability", type=Path, default=None)
    ap.add_argument("--pred", action="append", default=[], metavar="NAME=DIR", required=True)
    ap.add_argument("--out", type=Path, default=Path("comparison"))
    ap.add_argument("--dft-module", type=Path, default=DEFAULT_DFT_MODULE)
    ap.add_argument("--s2-tol", type=float, default=0.1)
    args = ap.parse_args()

    dftmod = load_module(args.dft_module)
    reference = json.loads(args.reference.read_text())
    base, notes = dft_rows(dftmod, reference, args.dft_results, args.stability, args.s2_tol)
    preds = {}
    for item in args.pred:
        name, _, folder = item.partition("=")
        if not folder or name in ("xTB", "dft"):
            raise SystemExit(f"--pred needs NAME=DIR with NAME not xTB/dft, got {item!r}")
        preds[name] = load_predictions(Path(folder))
    rows, missing = build_table(base, preds)
    if not rows:
        raise SystemExit("no molecule is complete for every predictor")
    names = ["xTB", *preds]
    summary = summarise(dftmod, rows, names)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_molecule.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    models = {n: next(iter(p.values()))["model"] for n, p in preds.items() if p}
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "reference": "wB97X-D3(BJ)/def2-SVP, stability-corrected"
                if args.stability
                else "wB97X-D3(BJ)/def2-SVP, first SCF solutions",
                "models": models,
                "missing": missing,
                "summary": summary,
            },
            indent=1,
        )
    )
    write_markdown(
        args.out / "summary.md", rows, summary, names, "ωB97X-D3(BJ)/def2-SVP", missing, notes
    )
    try:
        parity_plot(args.out / "parity.pdf", rows, names)
    except ImportError:
        print("matplotlib not available: no parity plot")
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
