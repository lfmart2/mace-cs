"""Tests for dataset/sampling.py.  Run:  pytest -q tests/test_sampling.py  (~1 min)"""
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import units
from ase.vibrations import Vibrations

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.sampling import (md_snapshots, normal_mode_sample, normal_modes,  # noqa: E402
                              numerical_hessian, relax, sample_and_label)
from dataset.xtb_pipeline import (STATES, conformer_to_atoms, embed_conformers,  # noqa: E402
                                  make_calculator, smiles_to_mol)

S = units._hbar * 1e10 / np.sqrt(units._e * units._amu)   # omega (ASE) -> hbar*omega (eV)


@pytest.fixture(scope="module")
def ch2o_min():
    mol = smiles_to_mol("C=O")
    start = conformer_to_atoms(mol, embed_conformers(mol, seed=0)[0])
    return relax(start, 0, 1)


def test_relax_reaches_a_minimum(ch2o_min):
    at = ch2o_min.copy()
    at.calc = make_calculator(0, 1)
    assert np.abs(at.get_forces()).max() < 0.05


def test_hessian_symmetric_and_matches_ase_vibrations(ch2o_min, tmp_path):
    """Independent check: our frequencies vs ASE's own finite-difference Vibrations."""
    hess = numerical_hessian(ch2o_min, 0, 1)
    assert np.allclose(hess, hess.T)
    omega, modes = normal_modes(ch2o_min, hess)
    assert omega.shape == (6,) and modes.shape == (6, 4, 3)    # 3N - 6 = 6 for CH2O
    assert np.all(omega > 0)                                    # true minimum
    ours = np.sort(S * omega)
    at = ch2o_min.copy()
    at.calc = make_calculator(0, 1)
    vib = Vibrations(at, delta=0.005, name=str(tmp_path / "vib"))
    vib.run()
    ase_e = np.sort(np.abs(vib.get_energies()))[-6:]
    assert np.allclose(ours, ase_e, rtol=0.01)


def test_normal_mode_sampling_has_harmonic_energy():
    """On a known Hessian, the mean harmonic energy of samples is (n_vib/2) kT."""
    from ase.build import molecule
    at = molecule("CH4")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(15, 15))
    hess = A @ A.T                                    # random positive-definite "Hessian"
    # project out rigid motions so that normal_modes drops exactly them
    omega, modes = normal_modes(at, hess)
    T = 500.0
    m = np.sqrt(at.get_masses())[:, None]
    energies = []
    for _ in range(4000):
        d = normal_mode_sample(at, omega, modes, T, rng, omega_floor_cm=0.0).positions \
            - at.positions
        q = np.tensordot(modes, d * m, axes=([1, 2], [0, 1]))   # back to mode coordinates
        energies.append(0.5 * np.sum(omega**2 * q**2))
    assert np.mean(energies) == pytest.approx(len(omega) / 2 * units.kB * T, rel=0.05)


def test_md_reproducible_and_finite(ch2o_min):
    a = md_snapshots(ch2o_min, 1, 2, 600.0, 40, 2, 0.5, seed=3)
    b = md_snapshots(ch2o_min, 1, 2, 600.0, 40, 2, 0.5, seed=3)
    assert len(a) == 2
    assert np.allclose(a[1].positions, b[1].positions)
    assert not np.allclose(a[1].positions, ch2o_min.positions)


def test_sample_and_label_counts_and_provenance():
    out = sample_and_label("C=O", "ch2o", seed=0, recipe={"md_steps": 30})
    n_geom = 2 + 3 * (1 + 2 + 3)
    assert len(out.labelled) + len(out.quarantined) == 3 * n_geom
    assert out.quarantined == []
    by_geom = {}
    for at in out.labelled:
        by_geom.setdefault(at.info["geom_id"], []).append(at)
    for frames in by_geom.values():          # each geometry labelled in all three states
        assert {f.info["state"] for f in frames} == set(STATES)
        assert all(np.allclose(f.positions, frames[0].positions) for f in frames)
    sources = {(a.info["source"], a.info["source_state"]) for a in out.labelled}
    assert ("mmff", "none") in sources and ("md", "triplet") in sources
