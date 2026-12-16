"""Tests for the foundation-model comparison (predict_gaps.py, compare_foundation.py).

The unit tests need only NumPy and ASE. The two integration tests run a real model on one
molecule and are skipped unless its package (and, for MACE-OMOL-0, the checkpoint) is there:

    MACE_OMOL_MODEL=/path/to/MACE-omol-0-extra-large-1024.model   (else the mace cache)
    pytest foundation_check/test_foundation_check.py -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import compare_foundation as cf  # noqa: E402
import predict_gaps as pg  # noqa: E402

XYZ_DIR = ROOT / "dft_check" / "inputs_all" / "xyz"
DFT_MODULE = ROOT / "dft_check" / "compare_dft_xtb.py"


class StateCalc(Calculator):
    """Fake calculator: energy depends on charge, spin and geometry; counts calls."""

    implemented_properties = ["energy"]

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        q = atoms.info.get("charge", 0)
        m = atoms.info.get("spin", 1)
        self.results = {"energy": -10.0 + 7.0 * q + 2.0 * (m - 1) + 0.1 * atoms.positions[0, 0]}


def water() -> Atoms:
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])


# --- predict_gaps.py ------------------------------------------------------------------


def test_states_match_dft_check():
    assert pg.STATES == (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))


def test_state_energy_not_cached_across_states():
    """Same calculator, same geometry: each state must be computed, not read from cache."""
    calc, at = StateCalc(), water()
    e = [pg.state_energy(calc, at, q, m) for _, q, m in pg.STATES]
    assert calc.calls == 3
    assert e[1] - e[0] == pytest.approx(9.0)  # 7 (charge) + 2 (doublet)
    assert e[2] - e[0] == pytest.approx(4.0)


def test_state_energy_leaves_input_atoms_untouched():
    at = water()
    pg.state_energy(StateCalc(), at, 1, 2)
    assert "charge" not in at.info and at.calc is None


def test_predict_molecule_gaps():
    res = pg.predict_molecule(StateCalc(), water())
    assert res["IE_eV"] == pytest.approx(9.0)
    assert res["ST_eV"] == pytest.approx(4.0)
    assert set(res["energy_eV"]) == {"singlet", "cation", "triplet"}


def test_read_xyz_metadata_and_hash(tmp_path):
    p = tmp_path / "m.xyz"
    p.write_text('2\n{"mol_id": "x1", "split": "test"}\nH 0 0 0\nH 0 0 0.74\n')
    at, meta = pg.read_xyz(p)
    assert len(at) == 2 and meta["mol_id"] == "x1" and len(meta["xyz_sha256"]) == 64
    assert at.positions[1, 2] == pytest.approx(0.74)


def test_read_xyz_atom_count_mismatch(tmp_path):
    p = tmp_path / "bad.xyz"
    p.write_text("3\ncomment\nH 0 0 0\nH 0 0 0.74\n")
    with pytest.raises(ValueError):
        pg.read_xyz(p)


@pytest.mark.skipif(not XYZ_DIR.exists(), reason="DFT-check geometries not present")
def test_all_dft_check_geometries_readable():
    files = sorted(XYZ_DIR.glob("*.xyz"))
    assert len(files) == 38
    for f in files:
        at, meta = pg.read_xyz(f)
        assert meta["mol_id"] == f.stem and len(at) > 0


def test_unknown_backend():
    with pytest.raises(ValueError):
        pg.make_calculator("nope", None)


# --- compare_foundation.py ------------------------------------------------------------


def _fake_dataset(tmp_path, shift=0.1, scatter=None, drop=None):
    """Reference JSON, DFT results folder and one predictor folder (pred = DFT + shift)."""
    rng = np.random.default_rng(0)
    ref = {"molecules": {}}
    dft_dir, pred_dir = tmp_path / "dft", tmp_path / "pred"
    dft_dir.mkdir()
    pred_dir.mkdir()
    ha = 27.211386245988
    for i in range(6):
        mol = f"m{i}"
        split = "test" if i < 3 else "heldout_scaffold"
        ie, st = 7.0 + 0.3 * i, 3.0 - 0.1 * i
        ref["molecules"][mol] = {
            "split": split,
            "smiles": "C",
            "n_atoms": 10 + i,
            "xtb_IE_eV": ie + 4.5,
            "xtb_ST_eV": st - 0.7,
        }
        e_s = -500.0 - i
        for state, e in (("singlet", e_s), ("cation", e_s + ie / ha), ("triplet", e_s + st / ha)):
            (dft_dir / f"{mol}_{state}.json").write_text(
                json.dumps(
                    {
                        "mol_id": mol,
                        "state": state,
                        "energy_Eh": e,
                        "converged": True,
                        "s2": 0.0,
                        "s2_exact": 0.0,
                        "spin_contamination": 0.0,
                        "method": {"xc": "wb97x-d3bj", "basis": "def2-svp"},
                    }
                )
            )
        if drop == mol:
            continue
        noise = rng.normal(0, scatter) if scatter else 0.0
        (pred_dir / f"{mol}.json").write_text(
            json.dumps(
                {
                    "mol_id": mol,
                    "n_atoms": 10 + i,
                    "IE_eV": ie + shift + noise,
                    "ST_eV": st + shift,
                    "model": {"model": "fake"},
                }
            )
        )
    return ref, dft_dir, pred_dir


@pytest.mark.skipif(not DFT_MODULE.exists(), reason="dft_check/compare_dft_xtb.py not present")
def test_compare_constant_shift(tmp_path):
    ref, dft_dir, pred_dir = _fake_dataset(tmp_path, shift=0.1)
    mod = cf.load_module(DFT_MODULE)
    base, _ = cf.dft_rows(mod, ref, dft_dir, None, 0.1)
    rows, missing = cf.build_table(base, {"F": cf.load_predictions(pred_dir)})
    s = cf.summarise(mod, rows, ["xTB", "F"])
    assert s["F"]["all"]["IE"]["MSE_meV"] == pytest.approx(100.0, abs=1e-6)
    assert s["F"]["all"]["IE"]["MAE_shift_removed_meV"] == pytest.approx(0.0, abs=1e-6)
    assert s["F"]["all"]["ST"]["pearson_r"] == pytest.approx(1.0)
    assert s["F"]["all"]["IE"]["median_AE_meV"] == pytest.approx(100.0, abs=1e-6)
    assert s["xTB"]["all"]["IE"]["MSE_meV"] == pytest.approx(4500.0, abs=1e-6)
    assert s["xTB"]["test"]["ST"]["n"] == 3
    assert missing == {"F": []}


@pytest.mark.skipif(not DFT_MODULE.exists(), reason="dft_check/compare_dft_xtb.py not present")
def test_compare_missing_molecule_is_reported(tmp_path):
    ref, dft_dir, pred_dir = _fake_dataset(tmp_path, drop="m2")
    mod = cf.load_module(DFT_MODULE)
    base, _ = cf.dft_rows(mod, ref, dft_dir, None, 0.1)
    rows, missing = cf.build_table(base, {"F": cf.load_predictions(pred_dir)})
    assert missing == {"F": ["m2"]}
    assert len(rows) == 5


@pytest.mark.skipif(not DFT_MODULE.exists(), reason="dft_check/compare_dft_xtb.py not present")
def test_compare_rejects_other_geometry(tmp_path):
    ref, dft_dir, pred_dir = _fake_dataset(tmp_path)
    rec = json.loads((pred_dir / "m0.json").read_text())
    rec["n_atoms"] = 99
    (pred_dir / "m0.json").write_text(json.dumps(rec))
    mod = cf.load_module(DFT_MODULE)
    base, _ = cf.dft_rows(mod, ref, dft_dir, None, 0.1)
    with pytest.raises(ValueError):
        cf.build_table(base, {"F": cf.load_predictions(pred_dir)})


# --- integration: real models on one molecule -----------------------------------------


def _mace_omol_model():
    path = os.environ.get("MACE_OMOL_MODEL")
    if path and Path(path).exists():
        return path
    cached = Path.home() / ".cache" / "mace" / "MACE-omol-0-extra-large-1024.model"
    return str(cached) if cached.exists() else None


def _real_model_checks(calc):
    at, _ = pg.read_xyz(XYZ_DIR / "test_003.xyz")
    res = pg.predict_molecule(calc, at)
    # physically sensible vertical gaps for a closed-shell organic molecule
    assert 5.0 < res["IE_eV"] < 11.0
    assert 1.5 < res["ST_eV"] < 6.0
    # permutation invariance: reversing the atom order changes nothing
    rev = at[::-1]
    assert pg.predict_molecule(calc, rev)["IE_eV"] == pytest.approx(res["IE_eV"], abs=1e-5)
    # rotation invariance
    rot = at.copy()
    rot.rotate(37, "x", center="COM")
    rot.rotate(71, "z", center="COM")
    assert pg.predict_molecule(calc, rot)["ST_eV"] == pytest.approx(res["ST_eV"], abs=1e-5)


@pytest.mark.skipif(
    importlib.util.find_spec("mace") is None or _mace_omol_model() is None or not XYZ_DIR.exists(),
    reason="mace-torch or the MACE-OMOL-0 checkpoint not available",
)
def test_mace_omol_real_molecule():
    _real_model_checks(pg.make_calculator("mace-omol", _mace_omol_model()))


def _uma_available() -> bool:
    """fairchem-core installed and a Hugging Face token present (UMA weights are gated)."""
    if importlib.util.find_spec("fairchem") is None:
        return False
    from huggingface_hub import get_token

    return get_token() is not None


@pytest.mark.skipif(
    not _uma_available() or not XYZ_DIR.exists(),
    reason="fairchem-core not installed or no Hugging Face login for the gated UMA weights",
)
def test_uma_real_molecule():
    _real_model_checks(pg.make_calculator("uma", None))
