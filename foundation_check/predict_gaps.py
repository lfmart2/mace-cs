"""Vertical IE and S-T gap from a pretrained foundation MLIP at fixed geometries.

Part of the foundation-model comparison (DECISIONS_LOG row 32). Two models that take the
total charge and spin multiplicity as input, both trained on OMol25 (wB97M-V/def2-TZVPD):

    mace-omol   MACE-OMOL-0 extra-large (ACEsuit; Academic Software License)
                loaded with mace.calculators.mace_omol; runs in the mace-cs env
    uma         UMA small, task "omol" (Meta FAIR Chemistry; FAIR Chemistry License v1)
                loaded with fairchem.core; needs its own env (torch 2.13, e3nn >= 0.5)

For every XYZ file (the DFT-check geometries in dft_check/inputs_all/xyz, i.e. the GFN2-xTB
singlet minima) it computes one single-point energy per state at the same geometry:

    singlet   charge 0, multiplicity 1
    cation    charge 1, multiplicity 2
    triplet   charge 0, multiplicity 3

and writes <out>/<mol_id>.json with the three energies, the two gaps,

    vertical IE = E(cation)  - E(singlet)
    S-T gap     = E(triplet) - E(singlet),

the model, its licence, package versions and timing. Existing files are skipped, so an
interrupted run resumes when the same command is started again. Both models read the state
from atoms.info["charge"] and atoms.info["spin"] (spin = multiplicity 2S+1, as in OMol25).

Nothing here is trained or fine-tuned: these are the published checkpoints, used as is.

Usage (from the repository root):
    python foundation_check/predict_gaps.py --backend mace-omol \
        dft_check/inputs_all/xyz/*.xyz --out foundation_check/results/mace-omol
    python foundation_check/predict_gaps.py --backend uma \
        dft_check/inputs_all/xyz/*.xyz --out foundation_check/results/uma
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from ase import Atoms

# (state, total charge, spin multiplicity 2S+1)
STATES = (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))

UMA_INFERENCE_SETTINGS = "batch"

BACKENDS = {
    "mace-omol": {
        "default_model": "extra_large",
        "description": "MACE-OMOL-0 extra-large (1024 channels)",
        "licence": "Academic Software License (ASL), academic non-commercial use",
        "training_data": "OMol25, wB97M-V/def2-TZVPD",
    },
    "uma": {
        "default_model": "uma-s-1p2p1",
        "description": f"UMA small, task omol, inference settings {UMA_INFERENCE_SETTINGS!r}",
        "licence": "FAIR Chemistry License v1",
        "training_data": "OMol25 (omol task), wB97M-V/def2-TZVPD",
    },
}


def read_xyz(path: Path) -> tuple[Atoms, dict]:
    """Read an XYZ file written by export_dft_inputs.py; the comment line is JSON metadata."""
    text = Path(path).read_text()
    lines = text.splitlines()
    n = int(lines[0])
    try:
        meta = json.loads(lines[1])
    except json.JSONDecodeError:
        meta = {"comment": lines[1]}
    meta.setdefault("mol_id", Path(path).stem)
    symbols, coords = [], []
    for line in lines[2 : 2 + n]:
        parts = line.split()
        symbols.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    if len(symbols) != n:
        raise ValueError(f"{path}: expected {n} atoms, found {len(symbols)}")
    meta["xyz_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return Atoms(symbols=symbols, positions=np.array(coords)), meta


def make_calculator(backend: str, model: str | None, device: str = "cpu"):
    """Return an ASE calculator for the backend (imports only the package it needs)."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
    model = model or BACKENDS[backend]["default_model"]
    if backend == "mace-omol":
        from mace.calculators import mace_omol

        return mace_omol(model=model, device=device, default_dtype="float64")
    if backend == "uma":
        from fairchem.core import FAIRChemCalculator, pretrained_mlip

        # "batch" = FP32, no torch.compile, MOLE experts not merged. fairchem's default
        # (nitro, which falls back to "multigpu" without a GPU) compiles the model with
        # torch.compile, which needs a C++ compiler on the CPU, and merges the experts for
        # one fixed charge/spin, re-merging whenever the state changes, as it does here at
        # every call. "batch" is fairchem's general path for changing inputs.
        predictor = pretrained_mlip.get_predict_unit(
            model, device=device, inference_settings=UMA_INFERENCE_SETTINGS
        )
        return FAIRChemCalculator(predictor, task_name="omol")
    raise AssertionError("unreachable")


def state_energy(calc, atoms: Atoms, charge: int, multiplicity: int) -> float:
    """Potential energy (eV) of one charge/spin state at the given geometry.

    ASE calculators cache the last result and decide whether to recompute by comparing
    positions, numbers, cell and pbc, but not atoms.info. Without calc.reset() the second
    state at the same geometry would silently get the first state's energy.
    """
    a = atoms.copy()
    a.info["charge"] = int(charge)
    a.info["spin"] = int(multiplicity)
    calc.reset()
    a.calc = calc
    return float(a.get_potential_energy())


def predict_molecule(calc, atoms: Atoms) -> dict:
    """Energies of the three states, the two vertical gaps, and the time per state."""
    energies, wall = {}, {}
    for state, charge, mult in STATES:
        t0 = time.perf_counter()
        energies[state] = state_energy(calc, atoms, charge, mult)
        wall[state] = round(time.perf_counter() - t0, 3)
    return {
        "energy_eV": energies,
        "IE_eV": energies["cation"] - energies["singlet"],
        "ST_eV": energies["triplet"] - energies["singlet"],
        "wall_s": wall,
    }


def environment(backend: str, threads: int) -> dict:
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "host": platform.node(),
        "threads": threads,
    }
    try:
        import torch

        env["torch"] = torch.__version__
    except ImportError:
        pass
    pkg = {"mace-omol": ("mace", "e3nn"), "uma": ("fairchem.core", "e3nn")}.get(backend, ())
    for name in pkg:
        try:
            mod = __import__(name, fromlist=["__version__"])
            env[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            env[name] = None
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xyz", nargs="+", type=Path)
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--model", default=None, help="checkpoint name or path (default per backend)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    args.out.mkdir(parents=True, exist_ok=True)

    todo = [p for p in args.xyz if not (args.out / f"{p.stem}.json").exists()]
    print(f"{len(args.xyz) - len(todo)} done already, {len(todo)} to run")
    if not todo:
        return
    calc = make_calculator(args.backend, args.model, args.device)
    model_info = dict(
        BACKENDS[args.backend], model=args.model or BACKENDS[args.backend]["default_model"]
    )
    env = environment(args.backend, args.threads)

    for path in todo:
        atoms, meta = read_xyz(path)
        res = predict_molecule(calc, atoms)
        rec = {
            "mol_id": meta["mol_id"],
            "split": meta.get("split"),
            "smiles": meta.get("smiles"),
            "n_atoms": len(atoms),
            "xyz_file": path.name,
            "xyz_sha256": meta["xyz_sha256"],
            "backend": args.backend,
            "model": model_info,
            "states": {s: {"charge": q, "multiplicity": m} for s, q, m in STATES},
            **res,
            "environment": env,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (args.out / f"{meta['mol_id']}.json").write_text(json.dumps(rec, indent=1))
        print(
            f"{meta['mol_id']:24s} IE {res['IE_eV']:7.3f} eV  S-T {res['ST_eV']:7.3f} eV  "
            f"({sum(res['wall_s'].values()):.1f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
