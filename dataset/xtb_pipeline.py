"""SMILES -> 3D structure -> GFN2-xTB energy and forces in three electronic states.

Plan of record: Bridging Plan, Week 1 Day 5 and Project 1 "Data". This module is the first
stage of the dataset: it turns a SMILES string into labelled structures. Geometry sampling
(state-specific minima, MD snapshots) and the train/test splits come later and reuse it.

Pipeline, one function per step:
    smiles_to_mol        SMILES -> RDKit molecule with explicit hydrogens
    embed_conformers     ETKDG 3D coordinates, cleaned up with the MMFF94 force field
    conformer_to_atoms   one RDKit conformer -> ASE Atoms
    check_spin_parity    can this (charge, multiplicity) exist for this molecule?
    make_calculator      tblite calculator for one state (also used by sampling.py)
    xtb_single_point     GFN2-xTB energy (eV) and forces (eV/A) with tblite
    structure_hash       SHA-256 fingerprint of (structure, state, method settings)
    label_structure      runs one single point; returns a labelled record or a quarantine record
    run_smiles           the whole chain for one molecule, all states, all conformers

Labels are GFN2-xTB, not DFT. Units: energy in eV, forces in eV/A (ASE convention).
Keys follow MACE: REF_energy, REF_forces, total_charge, total_spin (= multiplicity 2S+1).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from importlib.metadata import version

import numpy as np
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

# The three electronic states of the study: name -> (total charge, spin multiplicity 2S+1).
STATES = {
    "singlet": (0, 1),  # neutral ground state, closed shell
    "cation": (1, 2),  # radical cation, one unpaired electron (doublet)
    "triplet": (0, 3),  # neutral, two unpaired electrons
}

# GFN2-xTB settings used for every label. They enter the hash, so changing any of them
# changes every structure_hash and old and new labels cannot be mixed by accident.
XTB_SETTINGS = {
    "method": "GFN2-xTB",
    "accuracy": 1.0,
    "electronic_temperature": 300.0,  # K, Fermi smearing (tblite default)
    "max_iterations": 250,
}


class XTBFailure(RuntimeError):
    """Raised when a single point does not give a usable result."""


# ---------------------------------------------------------------------------------------
# 1. Structures
# ---------------------------------------------------------------------------------------
def smiles_to_mol(smiles: str) -> Chem.Mol:
    """Parse a SMILES string and add explicit hydrogens.

    RDKit stores hydrogens implicitly; 3D embedding and xTB need every atom, so they are
    made explicit here. Raises ValueError for a SMILES that RDKit cannot parse.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    return Chem.AddHs(mol)


def embed_conformers(
    mol: Chem.Mol, n_conformers: int = 1, seed: int = 42, mmff_max_iters: int = 2000
) -> list[int]:
    """Generate 3D conformers with ETKDG and relax each one with MMFF94.

    ETKDG (distance geometry + torsion preferences from crystal structures) gives a sensible
    starting shape; MMFF94 then removes strained bond lengths and angles. The fixed random
    seed makes the conformers reproducible. Returns the conformer ids. Raises ValueError if
    embedding fails or MMFF has no parameters for the molecule.
    """
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not conf_ids:
        raise ValueError("ETKDG embedding failed")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94 has no parameters for this molecule")
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=mmff_max_iters)
    # each result is (not_converged_flag, energy); flag 1 means more iterations were needed
    for cid, (not_converged, _energy) in zip(conf_ids, results, strict=True):
        if not_converged:
            raise ValueError(f"MMFF94 did not converge for conformer {cid}")
    return conf_ids


def conformer_to_atoms(mol: Chem.Mol, conf_id: int) -> Atoms:
    """Copy element symbols and coordinates (Angstrom) of one conformer into ASE Atoms."""
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = mol.GetConformer(conf_id).GetPositions()
    return Atoms(symbols=symbols, positions=positions)


# ---------------------------------------------------------------------------------------
# 2. States and labels
# ---------------------------------------------------------------------------------------
def check_spin_parity(atoms: Atoms, charge: int, multiplicity: int) -> None:
    """Raise ValueError if (charge, multiplicity) is impossible for these atoms.

    Number of electrons = sum of atomic numbers - charge. The number of unpaired electrons
    (multiplicity - 1) must have the same parity as the electron count: an even-electron
    system can be a singlet or triplet, an odd-electron system only a doublet, quartet, ...
    """
    n_electrons = int(atoms.get_atomic_numbers().sum()) - charge
    n_unpaired = multiplicity - 1
    if n_unpaired < 0 or n_unpaired > n_electrons or (n_electrons - n_unpaired) % 2:
        raise ValueError(f"{n_electrons} electrons cannot have multiplicity {multiplicity}")


def make_calculator(charge: int, multiplicity: int, settings: dict | None = None):
    """A tblite GFN2-xTB ASE calculator for one electronic state, with the project settings."""
    from tblite.ase import TBLite  # imported here so the structure code works without tblite

    settings = {**XTB_SETTINGS, **(settings or {})}
    return TBLite(charge=charge, multiplicity=multiplicity, verbosity=0, **settings)


def xtb_single_point(
    atoms: Atoms, charge: int, multiplicity: int, settings: dict | None = None
) -> tuple[float, np.ndarray]:
    """GFN2-xTB energy (eV) and forces (eV/A) for one structure in one electronic state.

    tblite raises an exception when the self-consistent field does not converge; that, and
    any non-finite number in the result, is turned into XTBFailure so the caller can
    quarantine the structure instead of losing it.
    """
    work = atoms.copy()  # never attach a calculator to the caller's object
    work.calc = make_calculator(charge, multiplicity, settings)
    try:
        energy = float(work.get_potential_energy())
        forces = np.array(work.get_forces(), dtype=float)
    except Exception as exc:  # tblite reports SCF failures as generic exceptions
        raise XTBFailure(f"{type(exc).__name__}: {exc}") from exc
    if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
        raise XTBFailure("non-finite energy or forces")
    return energy, forces


def structure_hash(
    atoms: Atoms, charge: int, multiplicity: int, settings: dict | None = None
) -> str:
    """SHA-256 fingerprint of everything that determines a label.

    Inputs: element numbers, coordinates rounded to 1e-6 A, charge, multiplicity, xTB
    settings and the tblite version. Same inputs -> same hash on any machine, so a label can
    be traced back to the exact structure and settings that produced it, and duplicates
    are easy to find.
    """
    payload = {
        "numbers": atoms.get_atomic_numbers().tolist(),
        "positions": np.round(atoms.get_positions(), 6).tolist(),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "settings": {**XTB_SETTINGS, **(settings or {})},
        "tblite": version("tblite"),
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Outcome:
    """Result of labelling: `labelled` (ASE Atoms with labels) and `quarantined` (dicts)."""

    labelled: list[Atoms] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)


def label_structure(
    atoms: Atoms,
    mol_id: str,
    smiles: str,
    state: str,
    conf_id: int,
    outcome: Outcome,
    settings: dict | None = None,
    extra: dict | None = None,
) -> None:
    """Label one structure in one state and append it to `outcome`.

    Success -> a copy of `atoms` with REF_energy, REF_forces, total_charge, total_spin and
    provenance (mol_id, smiles, state, conf_id, hash, wall time, plus anything in `extra`,
    e.g. how the geometry was generated) in atoms.info/arrays.
    Failure -> a quarantine record with the reason and the coordinates, so the case can be
    inspected and rerun later. Nothing is dropped silently.
    """
    charge, mult = STATES[state]
    h = structure_hash(atoms, charge, mult, settings)
    meta = {
        "mol_id": mol_id,
        "smiles": smiles,
        "state": state,
        "conf_id": conf_id,
        "total_charge": charge,
        "total_spin": mult,
        "hash": h,
        **(extra or {}),
    }
    try:
        check_spin_parity(atoms, charge, mult)
        t0 = time.perf_counter()
        energy, forces = xtb_single_point(atoms, charge, mult, settings)
        wall = time.perf_counter() - t0
    except (XTBFailure, ValueError) as exc:
        outcome.quarantined.append(
            {
                **meta,
                "stage": "xtb",
                "reason": str(exc),
                "symbols": atoms.get_chemical_symbols(),
                "positions": atoms.get_positions().tolist(),
            }
        )
        return
    out = atoms.copy()
    out.info.update(meta)
    out.info["REF_energy"] = energy
    out.info["xtb_wall_s"] = round(wall, 4)
    out.arrays["REF_forces"] = forces
    outcome.labelled.append(out)


def run_smiles(
    smiles: str,
    mol_id: str,
    n_conformers: int = 1,
    seed: int = 42,
    states: tuple[str, ...] = tuple(STATES),
    settings: dict | None = None,
    outcome: Outcome | None = None,
) -> Outcome:
    """Whole chain for one molecule: SMILES -> conformers -> xTB labels in every state.

    A molecule that fails before xTB (bad SMILES, embedding, MMFF) is quarantined once
    with stage "structure"; its states are then not attempted.
    """
    outcome = outcome if outcome is not None else Outcome()
    try:
        mol = smiles_to_mol(smiles)
        conf_ids = embed_conformers(mol, n_conformers=n_conformers, seed=seed)
    except ValueError as exc:
        outcome.quarantined.append(
            {"mol_id": mol_id, "smiles": smiles, "stage": "structure", "reason": str(exc)}
        )
        return outcome
    for cid in conf_ids:
        atoms = conformer_to_atoms(mol, cid)
        for state in states:
            label_structure(atoms, mol_id, smiles, state, cid, outcome, settings)
    return outcome
