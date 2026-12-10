"""NVE stability tests of trained models (Project Brief, section 5, item 3; models/md.py).

For one run (Brief: seed 0 of each model), for each selected molecule and each state, run
10 ps of NVE from that state's xTB minimum and record stability, time to the first
unphysical event and energy drift. The model is converted to float64 for MD.

Molecule selection (fixed, seeded, written to the output): --n_test molecules from the test
split and --n_heldout from the held-out scaffold, 20 in total by default. The order is fixed,
so raising --n_test / --n_heldout later only adds molecules.

Cost: one force call of the L = 1, 64-channel model on a ~40-atom molecule takes about
0.1 s in float64 on 4 cloud threads, so 10 ps at 0.5 fs (20,000 steps) is about 30 min per
trajectory if it stays stable. Unstable trajectories stop early.

Usage (WSL2, ~/mace-cs):
    python scripts/nve.py --run runs/C_L1_s0 --threads 2           # full protocol
    python scripts/nve.py --run runs/C_L1_s0 --ps 0.5 --n_test 1 --n_heldout 1   # quick check
Resumable: finished trajectories are kept in results/nve/<run>/<mol>_<state>.json and skipped.
Summary: results/nve/<run>/summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: F401,E402

from models.data import read_split, z_table_from  # noqa: E402
from models.io import load_run  # noqa: E402
from models.md import StateModelCalculator, run_nve  # noqa: E402
from models.state import STATES  # noqa: E402


def start_geometries(atoms_list):
    """{mol_id: {state: Atoms}} for geometries with source == "min" and source_state == state
    (the xTB minimum on that state's surface, labelled in that state)."""
    out = {}
    for at in atoms_list:
        if at.info["source"] == "min" and at.info["source_state"] == at.info["state"]:
            out.setdefault(at.info["mol_id"], {})[at.info["state"]] = at
    return {m: d for m, d in out.items() if len(d) == len(STATES)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--n_heldout", type=int, default=10)
    ap.add_argument("--ps", type=float, default=10.0)
    ap.add_argument("--dt_fs", type=float, default=1.0)
    ap.add_argument(
        "--temperature",
        type=float,
        default=600.0,
        help=(
            "initial Maxwell-Boltzmann temperature; starting at a minimum, the mean T is about half"
        ),
    )
    ap.add_argument("--seed", type=int, default=0, help="selection and velocity seed")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/nve")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    run_dir = Path(args.run)
    model, cfg = load_run(run_dir, dtype="float64")
    z_table = z_table_from(read_split(args.data, "train"))
    out_dir = Path(args.out) / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen = {}
    for split, n in (("test", args.n_test), ("heldout_scaffold", args.n_heldout)):
        geoms = start_geometries(read_split(args.data, split))
        ids = sorted(geoms)
        # One fixed random order per split; the first n are used. Asking for more molecules
        # later keeps the earlier ones, so a run can be extended without redoing anything.
        order = np.random.default_rng(args.seed).permutation(len(ids))
        pick = sorted(ids[k] for k in order[:n])
        chosen.update({m: (split, geoms[m]) for m in pick})
    (out_dir / "selection.json").write_text(
        json.dumps(
            {"molecules": {m: s for m, (s, _) in chosen.items()}, "args": vars(args)}, indent=1
        )
    )

    rows = []
    for mol_id, (split, per_state) in chosen.items():
        for i, (state, q, mult) in enumerate(STATES):
            path = out_dir / f"{mol_id}_{state}.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
                continue
            calc = StateModelCalculator(model, z_table, cfg["model_config"]["r_max"], q, mult)
            t0 = time.perf_counter()
            res = run_nve(
                per_state[state],
                calc,
                temperature_K=args.temperature,
                dt_fs=args.dt_fs,
                total_ps=args.ps,
                seed=args.seed + i,
            )
            res.update(mol_id=mol_id, split=split, state=state, run=run_dir.name)
            path.write_text(json.dumps(res))
            rows.append(res)
            print(
                f"{mol_id:22s} {state:8s} {'stable' if res['stable'] else res['event']:14s} "
                f"t={res['time_to_event_ps']:.2f} ps  drift {res['drift_meV_per_atom_ps']:.3f} "
                f"meV/atom/ps  T={res['mean_temperature_K']:.0f} K  "
                f"{time.perf_counter() - t0:.0f} s",
                flush=True,
            )

    summary = {"run": run_dir.name, "ps": args.ps, "n_trajectories": len(rows), "by_state": {}}
    for state, _, _ in STATES:
        for split in ("test", "heldout_scaffold", "all"):
            r = [x for x in rows if x["state"] == state and (split == "all" or x["split"] == split)]
            if not r:
                continue
            drifts = [x["drift_meV_per_atom_ps"] for x in r if x["stable"]]
            summary["by_state"][f"{state}/{split}"] = {
                "n": len(r),
                "n_stable": sum(x["stable"] for x in r),
                "events": {
                    e: sum(x["event"] == e for x in r) for e in {x["event"] for x in r} if e
                },
                "median_time_to_event_ps": float(np.median([x["time_to_event_ps"] for x in r])),
                "median_abs_drift_meV_per_atom_ps": float(np.median(np.abs(drifts)))
                if drifts
                else None,
            }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["by_state"], indent=1))


if __name__ == "__main__":
    main()
