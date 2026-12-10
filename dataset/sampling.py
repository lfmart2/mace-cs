"""Geometry sampling: ~20 geometries per molecule, each labelled in all three states.

Project Brief section 4, item 3, with the Nov 30 decision: geometries come from all three
state surfaces, and every geometry is labelled as singlet, cation and triplet. That gives
the models a direct state contrast on identical geometries and makes vertical quantities
exact.

Recipe per molecule (default 20 geometries -> 60 labels):
    2  MMFF94 conformers (the starting structures, no xTB)            source "mmff"
    for each state s of the three:
        1  xTB minimum of state s                                     source "min"
        2  normal-mode displacements around that minimum (500 K)      source "nm"
        3  snapshots of a short Langevin MD in state s (600 K)        source "md"

Functions:
    relax                xTB geometry optimisation in one state
    numerical_hessian    second derivatives from central differences of xTB forces
    normal_modes         mass-weighted Hessian -> frequencies and modes (rigid motions removed)
    normal_mode_sample   random harmonic displacement at temperature T
    md_snapshots         Langevin MD in one state; returns evenly spaced frames
    sample_and_label     the whole recipe for one molecule, with quarantine
"""

from __future__ import annotations

import numpy as np
from ase import Atoms, units
from ase.constraints import FixCom
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, ZeroRotation, thermalize_momenta
from ase.optimize import BFGS

from .xtb_pipeline import (
    STATES,
    Outcome,
    XTBFailure,
    conformer_to_atoms,
    embed_conformers,
    label_structure,
    make_calculator,
    smiles_to_mol,
)

RECIPE = {
    "n_mmff": 2,
    "n_nm": 2,
    "n_md": 3,
    "T_nm": 500.0,
    "T_md": 600.0,
    "md_steps": 300,
    "md_timestep_fs": 0.5,
    "relax_fmax": 0.05,
    "relax_steps": 400,
}


def relax(atoms: Atoms, charge: int, mult: int, fmax: float = 0.05, steps: int = 400) -> Atoms:
    """Minimise the GFN2-xTB energy in one state with BFGS; return a new Atoms.

    Converged means the largest force component is below fmax (eV/A). Not converging
    within `steps`, or an SCF failure along the way, raises XTBFailure.
    """
    work = atoms.copy()
    work.calc = make_calculator(charge, mult)
    try:
        converged = BFGS(work, logfile=None).run(fmax=fmax, steps=steps)
    except Exception as exc:
        raise XTBFailure(f"relax: {type(exc).__name__}: {exc}") from exc
    if not converged:
        raise XTBFailure(f"relax: not converged in {steps} steps")
    out = Atoms(work.get_chemical_symbols(), positions=work.get_positions())
    return out


def numerical_hessian(atoms: Atoms, charge: int, mult: int, h: float = 0.005) -> np.ndarray:
    """3N x 3N Hessian (eV/A^2) from central differences of the analytic xTB forces.

    H[i, j] = d2E / dx_i dx_j = -dF_j / dx_i ~ -(F_j(x_i + h) - F_j(x_i - h)) / 2h.
    Costs 6N single points. The result is symmetrised, which removes most of the
    finite-difference noise.
    """
    work = atoms.copy()
    work.calc = make_calculator(charge, mult)
    x0 = atoms.get_positions().copy()
    n = 3 * len(atoms)
    hess = np.zeros((n, n))
    for i in range(n):
        a, c = divmod(i, 3)
        grads = []
        for sign in (+1, -1):
            x = x0.copy()
            x[a, c] += sign * h
            work.set_positions(x)
            grads.append(-work.get_forces().ravel())
        hess[i] = (grads[0] - grads[1]) / (2 * h)
    return 0.5 * (hess + hess.T)


def normal_modes(atoms: Atoms, hessian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vibrational angular frequencies (ASE units) and Cartesian-space mode vectors.

    Mass-weight the Hessian (H_ij / sqrt(m_i m_j)), diagonalise, and drop the 6 eigenvalues
    closest to zero (3 translations + 3 rotations; all molecules here are non-linear).
    Eigenvalues are omega^2; negative ones (imaginary modes, i.e. not a true minimum)
    are kept with omega < 0 so the caller can see them.
    Returns omega (n_vib,) and modes (n_vib, N, 3), where each mode is a unit vector in
    mass-weighted coordinates.
    """
    m = np.repeat(atoms.get_masses(), 3)
    mw = hessian / np.sqrt(np.outer(m, m))
    evals, evecs = np.linalg.eigh(mw)
    keep = np.sort(np.argsort(np.abs(evals))[6:])
    omega = np.sign(evals[keep]) * np.sqrt(np.abs(evals[keep]))
    modes = evecs[:, keep].T.reshape(len(keep), len(atoms), 3)
    return omega, modes


def normal_mode_sample(
    atoms: Atoms,
    omega: np.ndarray,
    modes: np.ndarray,
    T: float,
    rng: np.random.Generator,
    omega_floor_cm: float = 100.0,
) -> Atoms:
    """Random displacement from the classical harmonic Boltzmann distribution at T.

    Each mode coordinate q_k (mass-weighted) is drawn from a Gaussian with variance
    kT / omega_k^2, so on average every mode holds kT/2 of potential energy. Very soft or
    imaginary modes would give huge displacements, so omega is floored at
    `omega_floor_cm` (cm^-1). Cartesian displacement = sum_k q_k e_k / sqrt(m).
    """
    kT = units.kB * T
    # ASE's convention (ase.vibrations): hbar*omega [eV] = S * omega, S as below
    S = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    floor = omega_floor_cm * units.invcm / S  # cm^-1 -> ASE omega units
    w = np.maximum(np.abs(omega), floor)
    q = rng.normal(0.0, np.sqrt(kT) / w)
    disp_mw = np.tensordot(q, modes, axes=1)  # (N, 3), mass-weighted
    disp = disp_mw / np.sqrt(atoms.get_masses())[:, None]
    out = atoms.copy()
    out.positions = atoms.positions + disp
    return out


def md_snapshots(
    atoms: Atoms,
    charge: int,
    mult: int,
    T: float,
    n_steps: int,
    n_frames: int,
    timestep_fs: float,
    seed: int,
) -> list[Atoms]:
    """Langevin MD (NVT) in one state; return n_frames evenly spaced frames.

    Velocities start from a seeded Maxwell-Boltzmann distribution at T with no net
    translation or rotation. Frames are taken at steps n_steps/n_frames, 2*n_steps/n_frames,
    ..., n_steps, so the first frame is already away from the minimum.
    """
    work = atoms.copy()
    work.calc = make_calculator(charge, mult)
    rng = np.random.default_rng(seed)
    thermalize_momenta(work, temperature_K=T, rng=rng)
    Stationary(work)
    ZeroRotation(work)
    work.set_constraint(FixCom())  # keeps the centre of mass fixed (ASE's recommended way)
    dyn = Langevin(
        work,
        timestep_fs * units.fs,
        temperature_K=T,
        friction=0.01 / units.fs,
        fixcm=False,
        rng=rng,
    )
    frames = []
    every = n_steps // n_frames
    try:
        for _ in range(n_frames):
            dyn.run(every)
            frames.append(Atoms(work.get_chemical_symbols(), positions=work.get_positions()))
    except Exception as exc:
        raise XTBFailure(f"md: {type(exc).__name__}: {exc}") from exc
    return frames


def sample_and_label(
    smiles: str,
    mol_id: str,
    seed: int = 0,
    recipe: dict | None = None,
    outcome: Outcome | None = None,
) -> Outcome:
    """Full recipe for one molecule: sample ~20 geometries, label each in all 3 states.

    Any failed step (structure, relaxation, Hessian, MD, single point) goes to quarantine
    with its stage and reason; the rest of the molecule continues. Each labelled record
    carries `source` (mmff/min/nm/md), `source_state` (the surface it was sampled on, or
    "none" for MMFF) and `geom_id`.
    """
    r = {**RECIPE, **(recipe or {})}
    outcome = outcome if outcome is not None else Outcome()
    rng = np.random.default_rng(seed)

    def quarantine(stage, reason, state=None):
        outcome.quarantined.append(
            {"mol_id": mol_id, "smiles": smiles, "stage": stage, "state": state, "reason": reason}
        )

    try:
        mol = smiles_to_mol(smiles)
        conf_ids = embed_conformers(mol, n_conformers=r["n_mmff"], seed=seed)
    except ValueError as exc:
        quarantine("structure", str(exc))
        return outcome

    geoms = [(conformer_to_atoms(mol, c), "mmff", "none") for c in conf_ids]
    start = geoms[0][0]
    for state, (charge, mult) in STATES.items():
        try:
            minimum = relax(start, charge, mult, r["relax_fmax"], r["relax_steps"])
        except XTBFailure as exc:
            quarantine("relax", str(exc), state)
            continue
        geoms.append((minimum, "min", state))
        try:
            omega, modes = normal_modes(minimum, numerical_hessian(minimum, charge, mult))
            for _ in range(r["n_nm"]):
                geoms.append(
                    (normal_mode_sample(minimum, omega, modes, r["T_nm"], rng), "nm", state)
                )
        except XTBFailure as exc:
            quarantine("hessian", str(exc), state)
        try:
            md_seed = int(rng.integers(2**31))
            for fr in md_snapshots(
                minimum,
                charge,
                mult,
                r["T_md"],
                r["md_steps"],
                r["n_md"],
                r["md_timestep_fs"],
                md_seed,
            ):
                geoms.append((fr, "md", state))
        except XTBFailure as exc:
            quarantine("md", str(exc), state)

    for gid, (atoms, source, source_state) in enumerate(geoms):
        for state in STATES:
            label_structure(
                atoms,
                mol_id,
                smiles,
                state,
                gid,
                outcome,
                extra={"source": source, "source_state": source_state, "geom_id": gid},
            )
    return outcome
