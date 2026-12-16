"""Export the xTB singlet-minimum geometries of the test molecules for the DFT spot check.

Runs on the laptop, inside ~/mace-cs, in the mace-cs environment. It only reads one split
file and writes small text files, so it takes a few seconds and does not disturb training.

For every molecule in the chosen split(s) it takes the geometry with source == "min" and
source_state == "singlet" (the GFN2-xTB minimum of the neutral singlet) and the three xTB
labels of that geometry (singlet, cation, triplet). It writes

    <out>/xyz/<mol_id>.xyz      plain XYZ; the comment line is JSON with mol_id, smiles,
                                split, the geometry hash and the three xTB energies (eV)
    <out>/xtb_reference.json    the same xTB numbers for all molecules, plus the source
                                file's SHA-256, so the comparison can be traced to the data

Usage:
    python export_dft_inputs.py --splits data/splits/test.extxyz --out dft_check
    python export_dft_inputs.py --splits data/splits/test.extxyz \
        data/splits/heldout_scaffold.extxyz --out dft_check
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STATES = ("singlet", "cation", "triplet")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_singlet_minima(frames) -> dict[str, dict]:
    """Group the singlet-minimum records by molecule; return one entry per molecule.

    Each entry has the symbols, positions and the xTB energy of each of the three states.
    Raises ValueError if a molecule lacks a state or if its three records do not share
    one geometry (they must: every geometry is labelled in all three states).
    """
    groups: dict[str, list] = defaultdict(list)
    for at in frames:
        if at.info.get("source") == "min" and at.info.get("source_state") == "singlet":
            groups[at.info["mol_id"]].append(at)
    out = {}
    for mol_id, recs in sorted(groups.items()):
        by_state = {r.info["state"]: r for r in recs}
        missing = [s for s in STATES if s not in by_state]
        if missing:
            raise ValueError(f"{mol_id}: no singlet-minimum label for {missing}")
        ref = by_state["singlet"]
        for s in STATES:
            r = by_state[s]
            if r.get_chemical_symbols() != ref.get_chemical_symbols() or not np.allclose(
                r.positions, ref.positions, atol=1e-8
            ):
                raise ValueError(f"{mol_id}: {s} record is not at the singlet geometry")
        out[mol_id] = {
            "mol_id": mol_id,
            "smiles": None if ref.info.get("smiles") is None else str(ref.info["smiles"]),
            "geom_id": None if ref.info.get("geom_id") is None else int(ref.info["geom_id"]),
            "symbols": ref.get_chemical_symbols(),
            "positions": ref.positions.tolist(),
            "xtb_energy_eV": {s: float(by_state[s].info["REF_energy"]) for s in STATES},
        }
    return out


def write_xyz(path: Path, entry: dict, split: str) -> None:
    meta = {k: entry[k] for k in ("mol_id", "smiles", "geom_id", "xtb_energy_eV")}
    meta["split"] = split
    lines = [str(len(entry["symbols"])), json.dumps(meta)]
    for sym, (x, y, z) in zip(entry["symbols"], entry["positions"], strict=True):
        lines.append(f"{sym:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    from ase.io import read

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("dft_check"))
    args = ap.parse_args()

    xyz_dir = args.out / "xyz"
    xyz_dir.mkdir(parents=True, exist_ok=True)
    reference = {"source_files": {}, "molecules": {}}
    for split_file in args.splits:
        split = split_file.stem
        frames = read(split_file, index=":")
        entries = select_singlet_minima(frames)
        reference["source_files"][str(split_file)] = sha256(split_file)
        for mol_id, e in entries.items():
            write_xyz(xyz_dir / f"{mol_id}.xyz", e, split)
            ev = e["xtb_energy_eV"]
            reference["molecules"][mol_id] = {
                "split": split,
                "smiles": e["smiles"],
                "n_atoms": len(e["symbols"]),
                "xtb_energy_eV": ev,
                "xtb_IE_eV": ev["cation"] - ev["singlet"],
                "xtb_ST_eV": ev["triplet"] - ev["singlet"],
            }
        print(f"{split_file}: {len(entries)} molecules")
    (args.out / "xtb_reference.json").write_text(json.dumps(reference, indent=1))
    print(f"wrote {len(reference['molecules'])} xyz files to {xyz_dir}")


if __name__ == "__main__":
    main()
