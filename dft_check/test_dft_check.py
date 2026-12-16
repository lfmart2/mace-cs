"""Tests for the DFT spot check scripts (export, DFT single points, comparison).

Run from the folder that holds the three scripts:  python -m pytest -q test_dft_check.py
Needs PySCF (and pyscf-dispersion for the D3(BJ) test), ASE and NumPy. About 1 minute.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import compare_dft_xtb as cmp  # noqa: E402
import dft_single_points as dsp  # noqa: E402
import export_dft_inputs as exp  # noqa: E402

WATER = (
    ["O", "H", "H"],
    np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]),
)


# ---------- export ----------


def _frames(shift_triplet: float = 0.0):
    from ase import Atoms

    out = []
    pos = WATER[1]
    for state, e in (("singlet", -100.0), ("cation", -88.0), ("triplet", -97.0)):
        p = pos + (shift_triplet if state == "triplet" else 0.0)
        a = Atoms(WATER[0], positions=p)
        a.info.update(
            mol_id="test_x",
            smiles="O",
            state=state,
            source="min",
            source_state="singlet",
            geom_id=np.int64(3),
            REF_energy=e,
        )
        out.append(a)
    decoy = Atoms(WATER[0], positions=pos + 0.3)
    decoy.info.update(
        mol_id="test_x",
        smiles="O",
        state="singlet",
        source="md",
        source_state="singlet",
        geom_id=7,
        REF_energy=-99.0,
    )
    return out + [decoy]


def test_select_singlet_minima_picks_min_records_and_gaps():
    entries = exp.select_singlet_minima(_frames())
    e = entries["test_x"]
    assert e["xtb_energy_eV"] == {"singlet": -100.0, "cation": -88.0, "triplet": -97.0}
    assert e["geom_id"] == 3


def test_select_singlet_minima_rejects_mismatched_geometry():
    with pytest.raises(ValueError, match="not at the singlet geometry"):
        exp.select_singlet_minima(_frames(shift_triplet=0.01))


def test_xyz_round_trip(tmp_path):
    entry = exp.select_singlet_minima(_frames())["test_x"]
    exp.write_xyz(tmp_path / "test_x.xyz", entry, "test")
    symbols, coords, meta = dsp.read_xyz(tmp_path / "test_x.xyz")
    assert symbols == WATER[0]
    np.testing.assert_allclose(coords, WATER[1], atol=1e-9)
    assert meta["mol_id"] == "test_x" and meta["split"] == "test"
    assert meta["xtb_energy_eV"]["cation"] == -88.0


# ---------- DFT ----------


@pytest.fixture(scope="module")
def water_singlet():
    return dsp.run_state(*WATER, "singlet", "def2-svp", "wb97x-d3bj", True, True, False, verbose=0)


def test_open_shell_guess_has_right_electron_counts(water_singlet):
    mol = dsp.build_molecule(*WATER, 0, 3, "def2-svp", verbose=0)
    s = mol.intor("int1e_ovlp")
    for mult, n_el, (na, nb) in ((3, 10, (6, 4)), (2, 9, (5, 4))):
        dm = dsp.open_shell_guess(water_singlet["_mo_coeff"], n_el, mult)
        assert np.trace(dm[0] @ s) == pytest.approx(na, abs=1e-8)
        assert np.trace(dm[1] @ s) == pytest.approx(nb, abs=1e-8)


def test_water_vertical_ie_is_physical(water_singlet):
    """Independent check: water's experimental vertical IE is 12.6 eV; a range-separated
    hybrid with a double-zeta basis should land within ~0.6 eV of it."""
    cat = dsp.run_state(
        *WATER,
        "cation",
        "def2-svp",
        "wb97x-d3bj",
        True,
        True,
        False,
        verbose=0,
        singlet_mo=water_singlet["_mo_coeff"],
    )
    assert cat["converged"] and water_singlet["converged"]
    ie = cat["energy_eV"] - water_singlet["energy_eV"]
    assert 12.0 < ie < 13.2
    assert abs(cat["spin_contamination"]) < 0.05


def test_singlet_orbital_guess_reaches_same_triplet_as_default_guess(water_singlet):
    """The guess changes the starting point, not the answer (small molecule, both converge)."""
    t_guess = dsp.run_state(
        *WATER,
        "triplet",
        "def2-svp",
        "wb97x-d3bj",
        True,
        True,
        False,
        verbose=0,
        singlet_mo=water_singlet["_mo_coeff"],
    )
    t_default = dsp.run_state(
        *WATER, "triplet", "def2-svp", "wb97x-d3bj", True, True, False, verbose=0
    )
    assert t_guess["guess"] == "singlet orbitals"
    assert t_guess["energy_Eh"] == pytest.approx(t_default["energy_Eh"], abs=1e-6)


def test_no_dispersion_variant_differs_only_by_d3_energy(water_singlet):
    """wb97x-d3bj without D3(BJ) must equal the full result minus the dispersion energy,
    which is why it cancels in vertical IE and S-T gap."""
    nod = dsp.run_state(*WATER, "singlet", "def2-svp", "wb97x-d3bj", False, True, False, verbose=0)
    assert nod["energy_Eh"] == pytest.approx(
        water_singlet["energy_Eh"] - water_singlet["dispersion_Eh"], abs=1e-7
    )


# ---------- comparison ----------


def test_stats_on_known_numbers():
    dft = np.array([1.0, 2.0, 3.0, 4.0])
    xtb = dft + np.array([1.1, 0.9, 1.0, 1.0])  # shift 1 eV with +-0.1 noise
    s = cmp.stats(xtb, dft)
    assert s["MSE_meV"] == pytest.approx(1000.0)
    assert s["MAE_meV"] == pytest.approx(1000.0)
    assert s["MAE_shift_removed_meV"] == pytest.approx(50.0)
    assert s["spearman_rho"] == pytest.approx(1.0)
    assert s["pearson_r"] > 0.99


def test_rankdata_ties():
    np.testing.assert_allclose(cmp.rankdata(np.array([3.0, 1.0, 3.0, 2.0])), [3.5, 1.0, 3.5, 2.0])


def test_build_table_flags_spin_contamination_and_skips_incomplete():
    ha = 1 / cmp.HARTREE_TO_EV
    ref = {
        "molecules": {
            "a": {
                "split": "test",
                "smiles": "X",
                "n_atoms": 3,
                "xtb_IE_eV": 12.0,
                "xtb_ST_eV": 3.0,
            },
            "b": {
                "split": "test",
                "smiles": "Y",
                "n_atoms": 3,
                "xtb_IE_eV": 11.0,
                "xtb_ST_eV": 2.0,
            },
        }
    }

    def rec(e_ev, s2, exact, conv=True):
        return {
            "energy_Eh": e_ev * ha,
            "converged": conv,
            "s2": s2,
            "s2_exact": exact,
            "spin_contamination": s2 - exact,
        }

    dft = {
        "a": {
            "singlet": rec(0.0, 0, 0),
            "cation": rec(8.0, 0.9, 0.75),
            "triplet": rec(3.5, 2.01, 2.0),
        },
        "b": {"singlet": rec(0.0, 0, 0)},
    }
    rows = cmp.build_table(ref, dft, s2_tol=0.1)
    assert [r["mol_id"] for r in rows] == ["a"]
    assert rows[0]["dft_IE_eV"] == pytest.approx(8.0)
    assert rows[0]["dft_ST_eV"] == pytest.approx(3.5)
    assert "cation" in rows[0]["flags"] and "triplet" not in rows[0]["flags"]


def test_compare_end_to_end(tmp_path):
    """Comparison script on hand-made inputs: files written and numbers right."""
    ref = {"molecules": {}}
    res = tmp_path / "res"
    res.mkdir()
    for i, (ie_x, ie_d) in enumerate([(12.0, 8.0), (12.5, 8.4), (13.0, 9.1)]):
        mid = f"m{i}"
        ref["molecules"][mid] = {
            "split": "test",
            "smiles": "C",
            "n_atoms": 5,
            "xtb_IE_eV": ie_x,
            "xtb_ST_eV": 3.0,
        }
        for st, e in (("singlet", 0.0), ("cation", ie_d), ("triplet", 3.2)):
            exact = {"singlet": 0, "cation": 0.75, "triplet": 2.0}[st]
            (res / f"{mid}_{st}.json").write_text(
                json.dumps(
                    {
                        "mol_id": mid,
                        "state": st,
                        "energy_Eh": e / cmp.HARTREE_TO_EV,
                        "converged": True,
                        "s2": exact,
                        "s2_exact": exact,
                        "spin_contamination": 0,
                        "method": {"xc": "wb97x-d3bj", "basis": "def2-svp"},
                    }
                )
            )
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    sys.argv = [
        "compare",
        "--reference",
        str(tmp_path / "ref.json"),
        "--results",
        str(res),
        "--out",
        str(tmp_path / "out"),
    ]
    cmp.main()
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())["summary"]
    assert summ["all/any"]["IE"]["MSE_meV"] == pytest.approx(4000.0)
    assert summ["all/any"]["ST"]["MSE_meV"] == pytest.approx(-200.0)
    assert (tmp_path / "out" / "summary.md").exists()


def test_apply_stability_replaces_energy_and_checks_identity(tmp_path):
    dft = {"m": {"triplet": {"energy_Eh": -10.0}, "cation": {"energy_Eh": -9.7}}}
    (tmp_path / "m_triplet_stability.json").write_text(
        json.dumps(
            {
                "mol_id": "m",
                "state": "triplet",
                "E_initial_Eh": -10.0,
                "E_final_Eh": -10.002,
                "lowering_meV": 54.4,
                "stable_at_end": True,
            }
        )
    )
    notes = cmp.apply_stability(dft, tmp_path)
    assert dft["m"]["triplet"]["energy_Eh"] == -10.002
    assert dft["m"]["triplet"]["energy_Eh_first_solution"] == -10.0
    assert dft["m"]["cation"]["energy_Eh"] == -9.7  # no stability file: unchanged
    assert len(notes) == 1
    (tmp_path / "m_cation_stability.json").write_text(
        json.dumps(
            {
                "mol_id": "m",
                "state": "cation",
                "E_initial_Eh": -9.6,
                "E_final_Eh": -9.6,
                "lowering_meV": 0.0,
                "stable_at_end": True,
            }
        )
    )
    with pytest.raises(ValueError, match="does not match"):
        cmp.apply_stability(dft, tmp_path)
