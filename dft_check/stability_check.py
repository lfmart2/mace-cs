"""Internal stability check of the open-shell (UKS) solutions of the DFT spot check.

An SCF can converge to a saddle point (for example a slightly wrong triplet) instead of the
lowest UKS solution. For each XYZ file this script recomputes the singlet (for the guess),
reconverges the cation and/or triplet exactly as dft_single_points.py does, runs PySCF's
internal stability analysis, and while an instability is found, follows it and reconverges
(at most --max-rounds times). It writes <out>/<mol_id>_<state>_stability.json with the
energy before and after, so the effect on the vertical IE and S-T gap is known.

Cloud test, test_009 triplet: unstable; following it lowered E by 0.74 mEh (20 meV).

Usage:
    OPENBLAS_NUM_THREADS=1 python stability_check.py inputs_all/xyz/*.xyz \
        --out stability --threads 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import dft_single_points as d


def check(symbols, coords, state, singlet_mo, basis, xc, max_rounds):
    charge, mult = d.STATES[state]
    mol = d.build_molecule(symbols, coords, charge, mult, basis, verbose=0)
    mf = d.make_scf(mol, xc, True, True)
    mf.max_cycle = 50
    e0 = float(mf.kernel(d.open_shell_guess(singlet_mo, mol.nelectron, mult)))
    if not mf.converged:
        mf = mf.newton()
        e0 = float(mf.kernel(mf.make_rdm1()))
    e = e0
    rounds = []
    for _ in range(max_rounds):
        mo_new, _, stable, _ = mf.stability(return_status=True)
        rounds.append(bool(stable))
        if stable:
            break
        e = float(mf.kernel(mf.make_rdm1(mo_new, mf.mo_occ)))
        if not mf.converged:
            mf = mf.newton()
            e = float(mf.kernel(mf.make_rdm1()))
    return {
        "E_initial_Eh": e0,
        "E_final_Eh": e,
        "lowering_meV": (e0 - e) * d.HARTREE_TO_EV * 1000,
        "stable_per_round": rounds,
        "stable_at_end": rounds[-1] if rounds else None,
        "converged": bool(mf.converged),
        "s2_final": float(mf.spin_square()[0]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xyz", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("stability"))
    ap.add_argument(
        "--states", nargs="+", default=["triplet", "cation"], choices=["triplet", "cation"]
    )
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--xc", default="wb97x-d3bj")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    from pyscf import lib

    if args.threads:
        lib.num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.xyz:
        symbols, coords, meta = d.read_xyz(path)
        todo = [
            s
            for s in args.states
            if not (args.out / f"{meta['mol_id']}_{s}_stability.json").exists()
        ]
        if not todo:
            continue
        t0 = time.perf_counter()
        singlet = d.run_state(
            symbols, coords, "singlet", args.basis, args.xc, True, True, False, verbose=0
        )
        for state in todo:
            res = check(
                symbols, coords, state, singlet["_mo_coeff"], args.basis, args.xc, args.max_rounds
            )
            res.update(
                mol_id=meta["mol_id"],
                state=state,
                E_singlet_Eh=singlet["energy_Eh"],
                wall_s=round(time.perf_counter() - t0, 1),
            )
            target = args.out / f"{meta['mol_id']}_{state}_stability.json"
            target.with_suffix(".tmp").write_text(json.dumps(res, indent=1))
            target.with_suffix(".tmp").rename(target)
            print(
                f"{meta['mol_id']} {state}: stable {res['stable_per_round']}, "
                f"lowered {res['lowering_meV']:.1f} meV",
                flush=True,
            )


if __name__ == "__main__":
    main()
