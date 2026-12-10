"""Tests for models/evaluation.py, models/md.py and models/io.py.

Run:  pytest -q tests/test_eval.py      (about 30-60 s)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule
from ase.calculators.emt import EMT
from ase.cluster import Icosahedron
from ase.optimize import BFGS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mace  # noqa: F401,E402  (before e3nn.o3)
from mace.tools.utils import AtomicNumberTable  # noqa: E402

from models.data import training_statistics, to_graphs  # noqa: E402
from models.evaluation import (derived_quantities, flatten, mean_std,  # noqa: E402
                               per_state_errors, predict)
from models.factory import ModelConfig, build_model  # noqa: E402
from models.io import load_run  # noqa: E402
from models.md import (StateModelCalculator, bond_graph, check_event,  # noqa: E402
                       drift_per_atom, run_nve)
from models.state import STATES, StateOffset  # noqa: E402

torch.set_default_dtype(torch.float64)
Z = [1, 6, 7, 8, 9, 16]
Z_TABLE = AtomicNumberTable(Z)
SMALL = ModelConfig(channels=8, max_L=1, max_ell=2, correlation=2, radial_MLP=[16, 16],
                    film_hidden=8)


def labelled(at, state, energy, forces=None, mol_id="m0", geom_id=0):
    at = at.copy()
    name, q, m = STATES[state]
    at.info.update(total_charge=q, total_spin=m, REF_energy=energy, state=name,
                   mol_id=mol_id, geom_id=geom_id)
    at.arrays["REF_forces"] = np.zeros((len(at), 3)) if forces is None else forces
    return at


# ---------------------------------------------------------------- evaluation
def test_per_state_errors_known_values():
    at = molecule("CH4")                                   # 5 atoms
    atoms = [labelled(at, 0, -10.0), labelled(at, 1, 2.0)]
    e_pred = np.array([-10.5, 2.1])                        # errors 0.5 and 0.1 eV
    f_pred = [np.full((5, 3), 0.2), np.zeros((5, 3))]      # 0.2 eV/A on every component
    r = per_state_errors(atoms, e_pred, f_pred)
    assert r["singlet"]["E_mae_meV"] == pytest.approx(500)
    assert r["singlet"]["E_mae_meV_per_atom"] == pytest.approx(100)
    assert r["singlet"]["F_mae_meV_A"] == pytest.approx(200)
    assert r["cation"]["E_mae_meV"] == pytest.approx(100)
    assert r["cation"]["F_mae_meV_A"] == pytest.approx(0)
    assert r["all"]["E_mae_meV"] == pytest.approx(300) and r["all"]["n"] == 2
    assert "triplet" not in r


def test_derived_quantities_exact_and_state_blind():
    at = molecule("C6H6")
    atoms = []
    for g in range(3):
        for s, e in zip(range(3), (-100.0, -88.0, -97.0)):    # IE 12 eV, S-T 3 eV
            atoms.append(labelled(at, s, e + g, geom_id=g))
    e_ref = np.array([a.info["REF_energy"] for a in atoms])
    # a model that is exact except +0.2 eV on every cation
    e_hat = e_ref + np.array([0.0, 0.2, 0.0] * 3)
    d = derived_quantities(atoms, e_hat)
    assert d["n_geometries"] == 3 and d["n_skipped"] == 0
    assert d["IE"]["mae_meV"] == pytest.approx(200)
    assert d["IE"]["mean_signed_meV"] == pytest.approx(200)
    assert d["dEST"]["mae_meV"] == pytest.approx(0)
    assert d["IE"]["ref_mean_eV"] == pytest.approx(12)
    # a state-blind model (same energy for all states) misses the full gaps
    blind = np.repeat(e_ref[0::3], 3)
    d = derived_quantities(atoms, blind)
    assert d["IE"]["mae_meV"] == pytest.approx(12000)
    assert d["dEST"]["mae_meV"] == pytest.approx(3000)


def test_derived_quantities_skips_incomplete_or_moved_groups():
    at = molecule("C6H6")
    moved = at.copy()
    moved.positions[0] += 0.1
    atoms = [labelled(at, 0, -1.0, geom_id=0), labelled(at, 1, 1.0, geom_id=0),     # no triplet
             labelled(at, 0, -1.0, geom_id=1), labelled(at, 1, 1.0, geom_id=1),
             labelled(moved, 2, 0.0, geom_id=1)]                                     # moved
    d = derived_quantities(atoms, np.zeros(len(atoms)))
    assert d["n_geometries"] == 0 and d["n_skipped"] == 2


def test_mean_std_and_flatten():
    assert mean_std([1.0, 3.0]) == {"mean": 2.0, "std": pytest.approx(np.sqrt(2)), "n_seeds": 2}
    assert np.isnan(mean_std([5.0])["std"])
    assert flatten({"a": {"b": 1, "c": {"d": 2.5}}, "s": "x", "f": True}) == {"a.b": 1.0, "a.c.d": 2.5}


# ---------------------------------------------------------------- MD helpers
def test_drift_fit():
    t = np.linspace(0, 10, 101)
    e = 0.05 * t + 1.0                                     # 50 meV/ps for 10 atoms
    assert drift_per_atom(t, e, 10) == pytest.approx(5.0)


def test_events_bond_break_and_close_contact():
    at = molecule("CH4")
    at.calc = EMT()                       # any calculator, only for get_forces
    ref = bond_graph(at)
    assert ref.sum() == 8                 # 4 C-H bonds, symmetric
    e0 = 0.0
    assert check_event(at, ref, 0.0, e0) is None
    broken = at.copy()
    broken.calc = EMT()
    broken.positions[1] = broken.positions[0] + 3.0 * (broken.positions[1] - broken.positions[0])
    assert check_event(broken, ref, 0.0, e0) == "bond_change"
    close = at.copy()
    close.calc = EMT()
    close.positions[2] = close.positions[1] + [0.3, 0, 0]
    assert check_event(close, ref, 0.0, e0) == "close_contact"
    assert check_event(at, ref, 5.0, e0) == "energy_blowup"


def test_nve_harness_conserves_energy_with_emt():
    """Independent check of the MD loop with ASE's EMT potential (Cu13 cluster)."""
    cu = Icosahedron("Cu", 2)
    cu.calc = EMT()
    BFGS(cu, logfile=None).run(fmax=1e-4)   # start at the minimum, as the real protocol does
    res = run_nve(cu, EMT(), temperature_K=300, dt_fs=1.0, total_ps=0.5, log_every=10, seed=0)
    assert res["stable"] and res["simulated_ps"] == pytest.approx(0.5)
    assert abs(res["drift_meV_per_atom_ps"]) < 0.5
    # starting at a minimum, kinetic energy is shared with the potential: mean T ~ 150 K
    assert 80 < res["mean_temperature_K"] < 250


# ---------------------------------------------------------------- calculator and loading
def make_model(kind="C"):
    torch.manual_seed(0)
    const = (0.0, 0.0, 0.0) if kind == "A" else (0.0, 12.0, 2.5)
    model = build_model(kind, SMALL, Z, StateOffset(np.full((1, 6), -10.0), const), 8.0, 1.0, 0.0)
    for n, p in model.named_parameters():
        if "films" in n:
            with torch.no_grad():
                p.normal_(0, 0.3)
    return model.eval()


def test_calculator_matches_model_and_finite_differences():
    model = make_model("C")
    at = molecule("C5H5N")
    at.rattle(0.05, seed=2)
    for state, (_, q, m) in enumerate(STATES):
        calc = StateModelCalculator(model, Z_TABLE, SMALL.r_max, q, m)
        a = at.copy()
        a.calc = calc
        e_pred, f_pred = predict(model, [labelled(at, state, 0.0)], Z_TABLE, SMALL.r_max)
        assert a.get_potential_energy() == pytest.approx(e_pred[0], abs=1e-9)
        np.testing.assert_allclose(a.get_forces(), f_pred[0], atol=1e-9)
        h, i, k = 1e-5, 3, 1
        p, mi = at.copy(), at.copy()
        p.positions[i, k] += h
        mi.positions[i, k] -= h
        p.calc = StateModelCalculator(model, Z_TABLE, SMALL.r_max, q, m)
        mi.calc = StateModelCalculator(model, Z_TABLE, SMALL.r_max, q, m)
        fd = -(p.get_potential_energy() - mi.get_potential_energy()) / (2 * h)
        assert fd == pytest.approx(a.get_forces()[i, k], abs=1e-6)
    e_states = []
    for _, q, m in STATES:
        a = at.copy()
        a.calc = StateModelCalculator(model, Z_TABLE, SMALL.r_max, q, m)
        e_states.append(a.get_potential_energy())
    assert len({round(e, 8) for e in e_states}) == 3        # the state reaches the calculator


def test_load_run_reproduces_trained_model(tmp_path):
    """Save a model the way scripts/train.py does and rebuild it with load_run."""
    atoms = []
    for i, name in enumerate(("C5H5N", "CH3CH2OH", "HCF3", "SH2", "C6H6", "CH3CH2NH2")):
        for s in range(3):
            atoms.append(labelled(molecule(name), s, -100.0 + 10 * s + i, mol_id=f"m{i}"))
    stats = training_statistics(atoms, Z_TABLE, to_graphs(atoms, Z_TABLE, SMALL.r_max))
    off = stats["offsets"]["molecule"]
    model = build_model("C", SMALL, Z, StateOffset(off["element_table"], off["state_constant"]),
                        stats["avg_num_neighbors"], stats["force_rms"], stats["shift"]["molecule"])
    for n, p in model.named_parameters():
        if "films" in n:
            with torch.no_grad():
                p.normal_(0, 0.3)
    jsonable = lambda x: ({k: jsonable(v) for k, v in x.items()} if isinstance(x, dict)  # noqa: E731
                          else x.tolist() if isinstance(x, np.ndarray) else x)
    cfg = {"args": {"model": "C", "dtype": "float64", "offset": "molecule", "seed": 0},
           "model_config": SMALL.__dict__, "n_params": 0, "stats": jsonable(stats),
           "split_sha256": {}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), tmp_path / "best_model.pt")
    loaded, _ = load_run(tmp_path)
    e1, f1 = predict(model.eval(), atoms[:6], Z_TABLE, SMALL.r_max)
    e2, f2 = predict(loaded, atoms[:6], Z_TABLE, SMALL.r_max)
    np.testing.assert_allclose(e1, e2, atol=1e-10)
    np.testing.assert_allclose(np.concatenate(f1), np.concatenate(f2), atol=1e-10)
