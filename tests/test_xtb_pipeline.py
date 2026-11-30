"""Tests for dataset/xtb_pipeline.py.  Run:  pytest -q tests/test_xtb_pipeline.py

Small molecules (formaldehyde, water) keep the xTB tests to a few seconds.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.xtb_pipeline import (STATES, Outcome, check_spin_parity,  # noqa: E402
                                  conformer_to_atoms, embed_conformers, label_structure,
                                  run_smiles, smiles_to_mol, structure_hash,
                                  xtb_single_point)


@pytest.fixture(scope="module")
def formaldehyde():
    mol = smiles_to_mol("C=O")
    cid = embed_conformers(mol, n_conformers=1, seed=0)[0]
    return conformer_to_atoms(mol, cid)


# ---- structures ---------------------------------------------------------------------
def test_carbazole_structure_has_all_atoms():
    """Carbazole is C12H9N: 22 atoms once hydrogens are explicit, in the SMILES order."""
    mol = smiles_to_mol("c1ccc2c(c1)[nH]c1ccccc12")
    cid = embed_conformers(mol, n_conformers=1, seed=0)[0]
    atoms = conformer_to_atoms(mol, cid)
    assert atoms.get_chemical_formula() == "C12H9N"
    assert len(atoms) == 22
    # MMFF geometry is chemically sane: every C-H bond between 1.0 and 1.2 A
    d = atoms.get_all_distances()
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H":
            nb = a.GetNeighbors()[0].GetIdx()
            assert 1.0 < d[a.GetIdx(), nb] < 1.2


def test_embedding_is_reproducible():
    """Same seed -> identical coordinates (needed for reproducible datasets)."""
    pos = []
    for _ in range(2):
        mol = smiles_to_mol("c1ccc(cc1)-c1ccccn1")
        cid = embed_conformers(mol, n_conformers=1, seed=7)[0]
        pos.append(conformer_to_atoms(mol, cid).get_positions())
    assert np.allclose(pos[0], pos[1])


def test_bad_smiles_raises():
    with pytest.raises(ValueError):
        smiles_to_mol("c1ccc")   # unclosed ring


# ---- states --------------------------------------------------------------------------
def test_spin_parity(formaldehyde):
    """CH2O has 16 electrons: singlet and triplet allowed; cation (15 e) must be a doublet."""
    for charge, mult in STATES.values():
        check_spin_parity(formaldehyde, charge, mult)        # all three states valid
    with pytest.raises(ValueError):
        check_spin_parity(formaldehyde, 0, 2)                # 16 e cannot be a doublet
    with pytest.raises(ValueError):
        check_spin_parity(formaldehyde, 1, 1)                # 15 e cannot be a singlet


# ---- xTB labels ----------------------------------------------------------------------
@pytest.mark.parametrize("state", list(STATES))
def test_forces_are_minus_energy_gradient(formaldehyde, state):
    """Energy-force consistency: analytic force = -dE/dx by central finite difference."""
    charge, mult = STATES[state]
    _, forces = xtb_single_point(formaldehyde, charge, mult, {"accuracy": 0.01})
    h = 1e-4
    for atom, axis in [(0, 0), (1, 2), (2, 1)]:
        plus, minus = formaldehyde.copy(), formaldehyde.copy()
        plus.positions[atom, axis] += h
        minus.positions[atom, axis] -= h
        e_p, _ = xtb_single_point(plus, charge, mult, {"accuracy": 0.01})
        e_m, _ = xtb_single_point(minus, charge, mult, {"accuracy": 0.01})
        assert forces[atom, axis] == pytest.approx(-(e_p - e_m) / (2 * h), abs=1e-4)


@pytest.mark.parametrize("state", list(STATES))
def test_rotation(formaldehyde, state):
    """Energy is invariant and forces rotate with the molecule (labels are physical)."""
    charge, mult = STATES[state]
    e0, f0 = xtb_single_point(formaldehyde, charge, mult)
    R = Rotation.random(random_state=1).as_matrix()
    rot = formaldehyde.copy()
    rot.positions = formaldehyde.positions @ R.T
    e1, f1 = xtb_single_point(rot, charge, mult)
    assert e1 == pytest.approx(e0, abs=1e-6)
    assert np.allclose(f1, f0 @ R.T, atol=1e-5)


def test_states_give_different_energies(formaldehyde):
    """Same geometry, three states, three energies; removing an electron costs energy."""
    e = {s: xtb_single_point(formaldehyde, *STATES[s])[0] for s in STATES}
    assert e["cation"] - e["singlet"] > 3.0      # vertical IE is several eV
    assert e["triplet"] - e["singlet"] > 0.5     # closed-shell ground state lies lowest


# ---- hashes --------------------------------------------------------------------------
def test_hash_is_deterministic_and_sensitive(formaldehyde):
    h = structure_hash(formaldehyde, 0, 1)
    assert h == structure_hash(formaldehyde.copy(), 0, 1)
    assert h != structure_hash(formaldehyde, 1, 2)                       # other state
    assert h != structure_hash(formaldehyde, 0, 1, {"accuracy": 0.1})    # other settings
    moved = formaldehyde.copy()
    moved.positions[0, 0] += 1e-3
    assert h != structure_hash(moved, 0, 1)                              # other geometry


# ---- labelling and quarantine --------------------------------------------------------
def test_label_record_has_mace_keys(formaldehyde):
    out = Outcome()
    label_structure(formaldehyde, "m0", "C=O", "cation", 0, out)
    at = out.labelled[0]
    assert at.info["total_charge"] == 1 and at.info["total_spin"] == 2
    assert np.isfinite(at.info["REF_energy"])
    assert at.arrays["REF_forces"].shape == (len(at), 3)
    assert at.calc is None and formaldehyde.calc is None   # nothing attached


def test_scf_failure_is_quarantined_not_dropped(formaldehyde):
    """Force an SCF failure (1 iteration): the structure must land in quarantine."""
    out = Outcome()
    for state in STATES:
        label_structure(formaldehyde, "m0", "C=O", state, 0, out, {"max_iterations": 1})
    assert len(out.labelled) + len(out.quarantined) == len(STATES)
    assert len(out.quarantined) >= 1
    rec = out.quarantined[0]
    assert rec["stage"] == "xtb" and rec["reason"] and len(rec["positions"]) == 4


def test_structure_failure_is_quarantined():
    """Molecule MMFF cannot handle (iridium) is quarantined at the structure stage."""
    out = run_smiles("[Ir+3].[c-]1ccccc1-c1ccccn1", "ir", n_conformers=1)
    assert out.labelled == []
    assert len(out.quarantined) == 1 and out.quarantined[0]["stage"] == "structure"


def test_run_smiles_counts():
    """Two conformers x three states = six records, every one accounted for."""
    out = run_smiles("CCO", "ethanol", n_conformers=2, seed=0)
    assert len(out.labelled) + len(out.quarantined) == 6
    assert {a.info["state"] for a in out.labelled} == set(STATES)
