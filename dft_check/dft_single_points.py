"""DFT single points (singlet, radical cation, triplet) at fixed geometries, with PySCF.

Part of the DFT spot check of the GFN2-xTB labels (DECISIONS_LOG row 29). The models stay
trained on xTB; this only measures how far the xTB vertical gaps are from one DFT method.

For each XYZ file (written by export_dft_inputs.py) and each state it runs one SCF at the
given geometry and writes <out>/<mol_id>_<state>.json. A file that already exists is
skipped, so an interrupted run is resumed by starting the same command again.

    singlet   charge 0, multiplicity 1   restricted Kohn-Sham (RKS)
    cation    charge 1, multiplicity 2   unrestricted Kohn-Sham (UKS)
    triplet   charge 0, multiplicity 3   UKS

Default method: wB97X-D3(BJ)/def2-SVP with density fitting (def2-universal-jkfit).
In PySCF "wb97x-d3bj" is the wB97X-V exchange-correlation functional without its VV10
term, plus the D3(BJ) dispersion correction (needs the pyscf-dispersion package). If that
package is missing, --no-dispersion runs the same functional without D3(BJ): D3(BJ) depends
only on the geometry, not on charge or spin, so it is identical in all three states and
cancels exactly in the vertical IE and the S-T gap. The JSON records which variant ran.

Needs only PySCF and NumPy. Uses GPU4PySCF automatically if it is installed and a GPU is
visible (--device auto), otherwise the CPU.

Usage:
    python dft_single_points.py xyz/*.xyz --out dft_results --threads 4
    python dft_single_points.py xyz/test_003.xyz --out dft_results --states singlet
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np

HARTREE_TO_EV = 27.211386245988  # CODATA 2018, same value as ASE's units.Hartree
STATES = {"singlet": (0, 1), "cation": (1, 2), "triplet": (0, 3)}


def read_xyz(path: Path) -> tuple[list[str], np.ndarray, dict]:
    """Read an XYZ file; the comment line is parsed as JSON if possible."""
    lines = Path(path).read_text().splitlines()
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
    return symbols, np.array(coords), meta


def build_molecule(symbols, coords, charge: int, mult: int, basis: str, verbose: int = 3):
    from pyscf import gto

    return gto.M(
        atom=[(s, tuple(c)) for s, c in zip(symbols, coords, strict=True)],
        unit="Angstrom",
        charge=charge,
        spin=mult - 1,
        basis=basis,
        verbose=verbose,
    )


def make_scf(mol, xc: str, dispersion: bool, density_fit: bool):
    """RKS for closed shells, UKS otherwise; xc and dispersion as described above."""
    from pyscf import dft

    mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
    if xc.lower() == "wb97x-d3bj" and not dispersion:
        mf.xc, mf.nlc = "wb97x-v", False  # same functional as wb97x-d3bj, no D3(BJ)
    else:
        mf.xc = xc
    mf.conv_tol = 1e-9
    if density_fit:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    return mf


def open_shell_guess(singlet_mo: np.ndarray, n_electrons: int, mult: int):
    """UKS starting density from the converged singlet orbitals (n_electrons = new count).

    Cation: the singlet HOMO is emptied in the beta set. Triplet: the beta HOMO electron is
    moved to the alpha LUMO. Starting from these orbitals avoids the slow, oscillating SCF
    seen for triplets from PySCF's default atomic guess (cloud test, 2026-12-14).
    """
    n_unpaired = mult - 1
    n_alpha = (n_electrons + n_unpaired) // 2
    n_beta = n_electrons - n_alpha
    nmo = singlet_mo.shape[1]
    occ_a = np.zeros(nmo)
    occ_b = np.zeros(nmo)
    occ_a[:n_alpha] = 1.0
    occ_b[:n_beta] = 1.0
    dm_a = (singlet_mo * occ_a) @ singlet_mo.T
    dm_b = (singlet_mo * occ_b) @ singlet_mo.T
    return np.array([dm_a, dm_b])


def run_state(
    symbols,
    coords,
    state: str,
    basis: str,
    xc: str,
    dispersion: bool,
    density_fit: bool,
    use_gpu: bool,
    verbose: int = 3,
    singlet_mo: np.ndarray | None = None,
    diis_cycles: int = 50,
) -> dict:
    """One SCF; return energies, convergence and spin diagnostics as a dict.

    Open shells start from the singlet orbitals when given. DIIS runs for at most
    `diis_cycles`; if it has not converged, the second-order (Newton) solver continues from
    the last density. The singlet's orbitals are returned under "_mo_coeff" (not saved).
    """
    charge, mult = STATES[state]
    mol = build_molecule(symbols, coords, charge, mult, basis, verbose)
    mf = make_scf(mol, xc, dispersion, density_fit)
    mf.max_cycle = diis_cycles
    dm0 = None
    if mol.spin != 0 and singlet_mo is not None:
        dm0 = open_shell_guess(singlet_mo, mol.nelectron, mult)
    if use_gpu:
        mf = mf.to_gpu()
    t0 = time.perf_counter()
    energy = float(mf.kernel(dm0))
    n_cycles = getattr(mf, "cycles", None)
    second_order = False
    if not mf.converged:
        second_order = True
        dm_last = mf.make_rdm1()
        mf = mf.newton()
        mf.max_cycle = 50
        energy = float(mf.kernel(dm0=dm_last))
    wall = time.perf_counter() - t0
    if use_gpu:
        mf = mf.to_cpu()

    s2_exact = 0.5 * (mult - 1) * (0.5 * (mult - 1) + 1)
    s2 = 0.0 if mol.spin == 0 else float(mf.spin_square()[0])
    summary = {
        k: float(np.asarray(v).sum())
        for k, v in getattr(mf, "scf_summary", {}).items()
        if np.ndim(v) <= 1 and k != "gap"
    }
    return {
        "state": state,
        "charge": charge,
        "multiplicity": mult,
        "energy_Eh": energy,
        "energy_eV": energy * HARTREE_TO_EV,
        "dispersion_Eh": summary.get("dispersion"),
        "converged": bool(mf.converged),
        "guess": "singlet orbitals" if dm0 is not None else "pyscf default (minao)",
        "diis_cycles": n_cycles,
        "second_order_fallback": second_order,
        "s2": s2,
        "s2_exact": s2_exact,
        "spin_contamination": s2 - s2_exact,
        "n_ao": int(mol.nao_nr()),
        "n_electrons": int(mol.nelectron),
        "wall_s": round(wall, 1),
        "_mo_coeff": np.asarray(mf.mo_coeff) if mol.spin == 0 else None,
    }


def environment(use_gpu: bool) -> dict:
    import pyscf

    env = {
        "pyscf": pyscf.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "host": socket.gethostname(),
        "cpu": platform.processor() or platform.machine(),
        "threads": None,
        "gpu": None,
    }
    from pyscf import lib

    env["threads"] = lib.num_threads()
    if use_gpu:
        import cupy
        import gpu4pyscf

        env["gpu4pyscf"] = gpu4pyscf.__version__
        env["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    try:
        from pyscf.dispersion import dftd3  # noqa: F401  (pyscf-dispersion)

        env["pyscf_dispersion"] = True
    except ImportError:
        env["pyscf_dispersion"] = False
    return env


def gpu_available() -> bool:
    try:
        import cupy
        import gpu4pyscf  # noqa: F401

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xyz", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("dft_results"))
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--xc", default="wb97x-d3bj")
    ap.add_argument(
        "--no-dispersion",
        action="store_true",
        help="skip D3(BJ) (cancels exactly in vertical IE and S-T gap)",
    )
    ap.add_argument("--no-density-fit", action="store_true")
    ap.add_argument("--states", nargs="+", default=list(STATES), choices=list(STATES))
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--verbose", type=int, default=3)
    args = ap.parse_args()

    from pyscf import lib

    if args.threads:
        lib.num_threads(args.threads)
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    use_gpu = {"cpu": False, "gpu": True, "auto": gpu_available()}[args.device]
    env = environment(use_gpu)
    dispersion = not args.no_dispersion
    if dispersion and args.xc.lower().endswith("d3bj") and not env["pyscf_dispersion"]:
        raise SystemExit(
            "pyscf-dispersion is not installed: run "
            "'pip install --user pyscf-dispersion' or add --no-dispersion"
        )
    print(json.dumps(env))
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.xyz:
        symbols, coords, meta = read_xyz(path)
        singlet_mo = None
        todo = [st for st in args.states if not (args.out / f"{meta['mol_id']}_{st}.json").exists()]
        if any(st != "singlet" for st in todo):
            # open shells need the singlet orbitals as a guess: (re)compute the singlet
            todo = ["singlet"] + [st for st in todo if st != "singlet"]
        for state in args.states:
            if state not in todo:
                print(f"skip {meta['mol_id']}_{state}.json (exists)")
        for state in todo:
            target = args.out / f"{meta['mol_id']}_{state}.json"
            print(f"--- {meta['mol_id']} {state}: {len(symbols)} atoms", flush=True)
            res = run_state(
                symbols,
                coords,
                state,
                args.basis,
                args.xc,
                dispersion,
                not args.no_density_fit,
                use_gpu,
                args.verbose,
                singlet_mo,
            )
            mo = res.pop("_mo_coeff")
            if state == "singlet":
                singlet_mo = mo
                if target.exists():  # recomputed only for the guess; keep the old file
                    continue
            record = {
                "mol_id": meta["mol_id"],
                "smiles": meta.get("smiles"),
                "split": meta.get("split"),
                "geom_id": meta.get("geom_id"),
                "xyz_file": path.name,
                "method": {
                    "xc": args.xc,
                    "basis": args.basis,
                    "dispersion": dispersion,
                    "density_fit": not args.no_density_fit,
                    "auxbasis": None if args.no_density_fit else "def2-universal-jkfit",
                    "reference": "RKS" if state == "singlet" else "UKS",
                    "device": "gpu" if use_gpu else "cpu",
                },
                **res,
                "environment": env,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, indent=1))
            tmp.rename(target)  # written last: a partial file never counts as done
            print(
                f"    E = {res['energy_Eh']:.8f} Eh, converged {res['converged']}, "
                f"<S2> {res['s2']:.3f}, cycles {res['diis_cycles']}, "
                f"Newton {res['second_order_fallback']}, {res['wall_s']} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
