"""Compare GFN2-xTB and DFT vertical gaps at the same geometries (DFT spot check).

Reads xtb_reference.json (from export_dft_inputs.py) and the per-state JSON files from
dft_single_points.py, and computes for every molecule with all three DFT states:

    vertical IE   = E(cation)  - E(singlet)     at the xTB singlet minimum
    S-T gap       = E(triplet) - E(singlet)     same geometry

Then, over molecules, for xTB minus DFT: mean signed error (MSE), MAE, RMSE, the MAE after
removing the mean shift (i.e. the scatter around a constant offset), Pearson r and
Spearman rho. Raw GFN2-xTB IEs are known to be several eV too high (xtb's own IP/EA mode
adds an empirical shift that the labels do not have), so the raw MSE of the IE is expected
to be large; the correlation and the shift-corrected MAE say whether xTB ranks and spaces
the molecules like DFT does.

Molecules with an unconverged SCF or spin contamination above --s2-tol are flagged in the
table and listed, never removed silently; statistics are given with and without them.

With --stability, the cation and triplet energies are replaced by the stable solutions
found by stability_check.py (after checking that the first solution is the same one).

Usage:
    python compare_dft_xtb.py --reference dft_check/xtb_reference.json \
        --results dft_check/dft_results --out dft_check/comparison [--stability stability]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HARTREE_TO_EV = 27.211386245988
STATES = ("singlet", "cation", "triplet")


def load_dft(results: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for f in sorted(results.glob("*.json")):
        rec = json.loads(f.read_text())
        out.setdefault(rec["mol_id"], {})[rec["state"]] = rec
    return out


def apply_stability(dft: dict, stability: Path, tol_Eh: float = 1e-5) -> list[str]:
    """Replace open-shell energies by the stable solutions from stability_check.py.

    Each <mol_id>_<state>_stability.json holds the energy as first converged (E_initial)
    and after following any internal instability (E_final). E_initial must reproduce the
    energy in the main results to tol_Eh, otherwise the run is not the same calculation
    and a ValueError is raised. Returns notes for the states that changed.
    """
    notes = []
    for f in sorted(stability.glob("*_stability.json")):
        st = json.loads(f.read_text())
        rec = dft.get(st["mol_id"], {}).get(st["state"])
        if rec is None:
            continue
        if abs(st["E_initial_Eh"] - rec["energy_Eh"]) > tol_Eh:
            raise ValueError(
                f"{f.name}: E_initial {st['E_initial_Eh']:.8f} does not match "
                f"the main result {rec['energy_Eh']:.8f} Eh"
            )
        rec["energy_Eh_first_solution"] = rec["energy_Eh"]
        rec["energy_Eh"] = st["E_final_Eh"]
        rec["stability_lowering_meV"] = st["lowering_meV"]
        rec["stable_at_end"] = st["stable_at_end"]
        if "s2_final" in st:
            rec["s2"] = st["s2_final"]
            rec["spin_contamination"] = st["s2_final"] - rec["s2_exact"]
        if st["lowering_meV"] > 0.05:
            notes.append(f"{st['mol_id']} {st['state']}: lowered {st['lowering_meV']:.1f} meV")
    return notes


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as scipy.stats.rankdata."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def stats(xtb: np.ndarray, dft: np.ndarray) -> dict:
    """Error statistics of xtb relative to dft (both in eV); errors reported in meV."""
    n = len(xtb)
    err = xtb - dft
    out = {
        "n": n,
        "dft_mean_eV": float(dft.mean()) if n else None,
        "xtb_mean_eV": float(xtb.mean()) if n else None,
        "MSE_meV": float(err.mean() * 1000) if n else None,
        "MAE_meV": float(np.abs(err).mean() * 1000) if n else None,
        "RMSE_meV": float(np.sqrt((err**2).mean()) * 1000) if n else None,
        "MAE_shift_removed_meV": float(np.abs(err - err.mean()).mean() * 1000) if n else None,
        "pearson_r": None,
        "spearman_rho": None,
    }
    if n >= 3 and np.std(xtb) > 0 and np.std(dft) > 0:
        out["pearson_r"] = float(np.corrcoef(xtb, dft)[0, 1])
        out["spearman_rho"] = float(np.corrcoef(rankdata(xtb), rankdata(dft))[0, 1])
    return out


def build_table(reference: dict, dft: dict, s2_tol: float) -> list[dict]:
    rows = []
    for mol_id, ref in sorted(reference["molecules"].items()):
        states = dft.get(mol_id, {})
        if not all(s in states for s in STATES):
            continue
        e = {s: states[s]["energy_Eh"] * HARTREE_TO_EV for s in STATES}
        flags = []
        for s in STATES:
            if not states[s]["converged"]:
                flags.append(f"{s}: SCF not converged")
            if states[s].get("stable_at_end") is False:
                flags.append(f"{s}: still unstable after stability rounds")
            if abs(states[s]["spin_contamination"]) > s2_tol:
                flags.append(f"{s}: <S2> {states[s]['s2']:.3f} (exact {states[s]['s2_exact']})")
        rows.append(
            {
                "mol_id": mol_id,
                "split": ref["split"],
                "smiles": ref["smiles"],
                "n_atoms": ref["n_atoms"],
                "xtb_IE_eV": ref["xtb_IE_eV"],
                "dft_IE_eV": e["cation"] - e["singlet"],
                "xtb_ST_eV": ref["xtb_ST_eV"],
                "dft_ST_eV": e["triplet"] - e["singlet"],
                "s2_cation": states["cation"]["s2"],
                "s2_triplet": states["triplet"]["s2"],
                "stab_lowering_triplet_meV": states["triplet"].get("stability_lowering_meV"),
                "stab_lowering_cation_meV": states["cation"].get("stability_lowering_meV"),
                "flags": "; ".join(flags),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for label, subset in (("all", rows), ("unflagged", [r for r in rows if not r["flags"]])):
        for split in sorted({r["split"] for r in rows}) + ["any"]:
            sel = [r for r in subset if split == "any" or r["split"] == split]
            key = f"{label}/{split}"
            out[key] = {
                q: stats(
                    np.array([r[f"xtb_{q}_eV"] for r in sel]),
                    np.array([r[f"dft_{q}_eV"] for r in sel]),
                )
                for q in ("IE", "ST")
            }
    return out


def fmt(v, nd=0):
    return "–" if v is None else f"{v:.{nd}f}"


def write_markdown(path: Path, rows: list[dict], summary: dict, method: str) -> None:
    lines = [
        f"# GFN2-xTB vs DFT vertical gaps ({method})",
        "",
        "Same geometry (xTB singlet minimum) for all three states. Errors are xTB − DFT.",
        "",
        "| set | quantity | n | DFT mean (eV) | xTB mean (eV) | MSE (meV) | MAE (meV) "
        "| RMSE (meV) | MAE, shift removed (meV) | Pearson r | Spearman ρ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, block in summary.items():
        for q, s in block.items():
            if s["n"] == 0:
                continue
            lines.append(
                f"| {key} | {'vertical IE' if q == 'IE' else 'S–T gap'} | {s['n']} | "
                f"{fmt(s['dft_mean_eV'], 2)} | {fmt(s['xtb_mean_eV'], 2)} | "
                f"{fmt(s['MSE_meV'])} | {fmt(s['MAE_meV'])} | {fmt(s['RMSE_meV'])} | "
                f"{fmt(s['MAE_shift_removed_meV'])} | {fmt(s['pearson_r'], 3)} | "
                f"{fmt(s['spearman_rho'], 3)} |"
            )
    lines += [
        "",
        "## Per molecule",
        "",
        "| mol_id | split | atoms | IE xTB | IE DFT | S–T xTB | S–T DFT | ⟨S²⟩ cation "
        "| ⟨S²⟩ triplet | flags |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['mol_id']} | {r['split']} | {r['n_atoms']} | {r['xtb_IE_eV']:.3f} | "
            f"{r['dft_IE_eV']:.3f} | {r['xtb_ST_eV']:.3f} | {r['dft_ST_eV']:.3f} | "
            f"{r['s2_cation']:.3f} | {r['s2_triplet']:.3f} | {r['flags'] or '–'} |"
        )
    path.write_text("\n".join(lines) + "\n")


def parity_plot(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, q, title in ((axes[0], "IE", "Vertical IE"), (axes[1], "ST", "S–T gap")):
        x = np.array([r[f"dft_{q}_eV"] for r in rows])
        y = np.array([r[f"xtb_{q}_eV"] for r in rows])
        ax.scatter(x, y, s=18, color="#1f5fa8")
        shift = float((y - x).mean())
        lo, hi = min(x.min(), y.min() - shift), max(x.max(), y.max() - shift)
        ax.plot(
            [lo, hi],
            [lo + shift, hi + shift],
            color="0.5",
            lw=1,
            ls="--",
            label=f"DFT + {shift:+.2f} eV",
        )
        ax.set_xlabel("DFT (eV)")
        ax.set_ylabel("GFN2-xTB (eV)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("comparison"))
    ap.add_argument(
        "--stability",
        type=Path,
        default=None,
        help="folder of stability_check.py results: use the stable energies",
    )
    ap.add_argument(
        "--s2-tol", type=float, default=0.1, help="flag |<S2> - exact| above this (default 0.1)"
    )
    args = ap.parse_args()

    reference = json.loads(args.reference.read_text())
    dft = load_dft(args.results)
    stability_notes = apply_stability(dft, args.stability) if args.stability else []
    rows = build_table(reference, dft, args.s2_tol)
    incomplete = sorted(set(reference["molecules"]) - {r["mol_id"] for r in rows})
    if not rows:
        raise SystemExit("no molecule has all three DFT states yet")
    args.out.mkdir(parents=True, exist_ok=True)
    method = next(iter(next(iter(dft.values())).values()))["method"]
    method_str = f"{method['xc']}/{method['basis']}"
    summary = summarise(rows)
    with open(args.out / "per_molecule.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "method": method,
                "incomplete": incomplete,
                "summary": summary,
                "stability_used": args.stability is not None,
                "stability_notes": stability_notes,
            },
            indent=1,
        )
    )
    write_markdown(args.out / "summary.md", rows, summary, method_str)
    if args.stability:
        with open(args.out / "summary.md", "a") as fh:
            fh.write(
                "\nOpen-shell energies after stability analysis (stability_check.py). "
                f"States lowered: {len(stability_notes)}\n\n"
            )
            fh.writelines(f"- {n}\n" for n in stability_notes)
    try:
        parity_plot(args.out / "parity.pdf", rows)
    except ImportError:
        print("matplotlib not available: no parity plot")
    print((args.out / "summary.md").read_text())
    if incomplete:
        print(f"not yet complete (skipped): {', '.join(incomplete)}")


if __name__ == "__main__":
    main()
