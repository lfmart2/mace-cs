"""Day-5 pipeline run: carbazole, CBP and 2-phenylpyridine in three states, plus Ir(ppy)3.

Usage (from the repo root, env mace-cs active):
    OMP_NUM_THREADS=4 python scripts/run_day5.py --out data/day5

Writes:
    <out>/labelled.extxyz      labelled structures (REF_energy, REF_forces, state, hash, ...)
    <out>/quarantine.jsonl     everything that failed, with the reason (one JSON per line)
    <out>/summary.csv          per-molecule energies, vertical gaps and timings

The xTB energies here are at MMFF94 geometries (no xTB relaxation), so the "vertical"
gaps are only a sanity check of sign and size, not results.
Ir(ppy)3 is expected to fail at the structure stage (MMFF94 has no iridium parameters, and
the SMILES cannot express the dative Ir-N bonds); it is included to show the quarantine.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from ase.io import write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.xtb_pipeline import STATES, Outcome, run_smiles  # noqa: E402

MOLECULES = {
    "carbazole": "c1ccc2c(c1)[nH]c1ccccc12",
    "cbp": "c1ccc2c(c1)c1ccccc1n2-c1ccc(cc1)-c1ccc(cc1)-n1c2ccccc2c2ccccc21",
    "2-phenylpyridine": "c1ccc(cc1)-c1ccccn1",
    "ir_ppy3": "[Ir+3].[c-]1ccccc1-c1ccccn1.[c-]1ccccc1-c1ccccn1.[c-]1ccccc1-c1ccccn1",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/day5")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    outcome = Outcome()
    t0 = time.perf_counter()
    for mol_id, smi in MOLECULES.items():
        n_before = len(outcome.labelled)
        run_smiles(smi, mol_id, n_conformers=1, seed=args.seed, outcome=outcome)
        print(f"{mol_id:18s} labelled {len(outcome.labelled) - n_before} of {len(STATES)}")
    total = time.perf_counter() - t0

    write(out / "labelled.extxyz", outcome.labelled, format="extxyz")
    with open(out / "quarantine.jsonl", "w") as fh:
        for rec in outcome.quarantined:
            fh.write(json.dumps(rec) + "\n")

    # one row per molecule: energies per state, vertical IE and S-T gap at the MMFF geometry
    rows = {}
    for at in outcome.labelled:
        r = rows.setdefault(
            at.info["mol_id"], {"mol_id": at.info["mol_id"], "n_atoms": len(at), "xtb_wall_s": 0.0}
        )
        r[f"E_{at.info['state']}_eV"] = round(at.info["REF_energy"], 6)
        r["xtb_wall_s"] += at.info["xtb_wall_s"]
    for r in rows.values():
        if "E_cation_eV" in r and "E_singlet_eV" in r:
            r["vertical_IE_eV"] = round(r["E_cation_eV"] - r["E_singlet_eV"], 4)
        if "E_triplet_eV" in r and "E_singlet_eV" in r:
            r["vertical_ST_gap_eV"] = round(r["E_triplet_eV"] - r["E_singlet_eV"], 4)
        r["xtb_wall_s"] = round(r["xtb_wall_s"], 3)
    cols = [
        "mol_id",
        "n_atoms",
        "E_singlet_eV",
        "E_cation_eV",
        "E_triplet_eV",
        "vertical_IE_eV",
        "vertical_ST_gap_eV",
        "xtb_wall_s",
    ]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows.values())

    print(
        f"\nlabelled {len(outcome.labelled)}, quarantined {len(outcome.quarantined)}, "
        f"total {total:.1f} s, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}"
    )
    for r in rows.values():
        print(r)
    for q in outcome.quarantined:
        print("QUARANTINED:", q["mol_id"], q.get("state", "-"), q["stage"], "|", q["reason"])


if __name__ == "__main__":
    main()
