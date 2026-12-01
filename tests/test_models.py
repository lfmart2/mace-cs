"""Unit tests for the four models (Project Brief, section 6).

Run:  pytest -q tests/test_models.py      (about 1 minute on a laptop)

Small models (8 channels) are used so the tests are fast; the checks do not depend on size.
Every model is tested in a non-trivial state: FiLM weights are randomised so that C is NOT
at its identity initialisation (otherwise its equivariance tests would only test MACE).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mace  # noqa: F401,E402  (must come before e3nn.o3)
from mace.modules.models import ScaleShiftMACE
from mace.tools.utils import AtomicNumberTable

from models.data import loader, to_graphs, training_statistics
from models.factory import KINDS, BUILTIN_EMBEDDING_SPECS, ModelConfig, build_model, count_parameters
from models.film import FiLM, FiLMScaleShiftMACE, state_features
from models.state import STATES, StateOffset, fit_offsets, state_index
from e3nn import o3  # noqa: E402

torch.set_default_dtype(torch.float64)
Z = [1, 6, 7, 8, 9, 16]
Z_TABLE = AtomicNumberTable(Z)
SMALL = ModelConfig(channels=8, max_L=1, max_ell=2, correlation=2, radial_MLP=[16, 16],
                    film_hidden=8)


# ---------------------------------------------------------------- helpers
def with_state(at: Atoms, state: int, energy=0.0) -> Atoms:
    at = at.copy()
    _, q, m = STATES[state]
    at.info.update(total_charge=q, total_spin=m, REF_energy=energy)
    at.arrays["REF_forces"] = np.zeros((len(at), 3))
    return at


def pyridine(state=0) -> Atoms:
    at = molecule("C5H5N")
    at.rattle(0.05, seed=1)        # break symmetry so forces are not trivially zero
    return with_state(at, state)


def batch_of(atoms_list):
    graphs = to_graphs(atoms_list, Z_TABLE, SMALL.r_max)
    return next(iter(loader(graphs, batch_size=len(graphs), shuffle=False))).to_dict()


def randomise_film(model):
    """Move C away from gamma = 1, beta = 0 so its tests exercise the FiLM path."""
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if "films" in name:
            with torch.no_grad():
                p.normal_(0.0, 0.3)


def offset_for(kind, seed=0):
    table = np.random.default_rng(seed).normal(-10, 1, (1, len(Z)))
    const = (0.0, 0.0, 0.0) if kind == "A" else (0.0, 12.0, 2.5)
    return StateOffset(table, const)


def make(kind, seed=0):
    torch.manual_seed(seed)
    model = build_model(kind, SMALL, Z, offset_for(kind, seed), avg_num_neighbors=8.0,
                        scale=1.0, shift=0.0)
    if kind == "C":
        randomise_film(model)
    return model


def energy_forces(model, atoms_list):
    out = model(batch_of(atoms_list), training=False, compute_force=True)
    return out["energy"].detach().numpy(), out["forces"].detach().numpy()


# ---------------------------------------------------------------- state bookkeeping
def test_state_index_maps_and_rejects_unknown():
    q = torch.tensor([0.0, 1.0, 0.0])
    m = torch.tensor([1.0, 2.0, 3.0])
    assert state_index(q, m).tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        state_index(torch.tensor([-1.0]), torch.tensor([2.0]))   # anion: not in our set


def test_fit_offsets_recovers_known_tables():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 12, (60, 4)).astype(float)
    states = np.repeat([0, 1, 2], 20)
    # "element" mode: a separate per-element table for each state
    true = rng.normal(-20, 5, (3, 4))
    energies = np.einsum("ij,ij->i", counts, true[states])
    table, const = fit_offsets(counts, energies, states, "element")
    np.testing.assert_allclose(table, true, atol=1e-8)
    assert np.all(const == 0)
    # "molecule" mode: one per-element table plus one constant per state
    e0, delta = rng.normal(-20, 5, 4), np.array([0.0, 11.5, 2.7])
    energies = counts @ e0 + delta[states]
    table, const = fit_offsets(counts, energies, states, "molecule")
    np.testing.assert_allclose(table[0], e0, atol=1e-8)
    np.testing.assert_allclose(const, delta, atol=1e-8)
    # "blind" mode: one table, no state information
    table, const = fit_offsets(counts, counts @ e0, states, "blind")
    np.testing.assert_allclose(table[0], e0, atol=1e-8)
    assert table.shape == (1, 4) and np.all(const == 0)


def test_state_offset_picks_state_and_element():
    node_attrs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    node_state = torch.tensor([0, 1, 2])
    graph_state = torch.tensor([0, 1, 2])
    batch = torch.tensor([0, 1, 2])               # one atom per molecule
    per_state = StateOffset(np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]))
    assert per_state(node_attrs, node_state, graph_state, batch, 3).tolist() == [1.0, 20.0, 30.0]
    per_mol = StateOffset(np.array([[1.0, 10.0]]), (0.0, 5.0, 2.0))
    assert per_mol(node_attrs, node_state, graph_state, batch, 3).tolist() == [1.0, 15.0, 12.0]
    # two atoms in one molecule: the state constant is added once, not per atom
    two = per_mol(node_attrs[1:], torch.tensor([1, 1]), torch.tensor([1]), torch.tensor([0, 0]), 1)
    assert two.tolist() == [25.0]
    blind = StateOffset(np.array([[1.0, 10.0]]))
    assert not blind.state_aware and per_mol.state_aware and per_state.state_aware


# ---------------------------------------------------------------- the FiLM layer itself
def test_film_is_identity_at_init():
    film = FiLM(o3.Irreps("4x0e+3x1o"))
    h = torch.randn(5, film.irreps.dim)
    cond = state_features(torch.tensor([1.0] * 5), torch.tensor([2.0] * 5))
    assert torch.equal(film(h, cond), h)


def test_film_layer_equivariant_and_shifts_scalars_only():
    irreps = o3.Irreps("4x0e+3x1o")
    film = FiLM(irreps)
    for p in film.parameters():
        torch.nn.init.normal_(p, 0, 0.5)
    h = torch.randn(6, irreps.dim)
    cond = state_features(torch.ones(6), 2 * torch.ones(6))
    D = irreps.D_from_matrix(torch.tensor(Rotation.random(random_state=3).as_matrix()))
    # f(D h) == D f(h): rotation commutes with FiLM
    torch.testing.assert_close(film(h @ D.T, cond), film(h, cond) @ D.T)
    # with h = 0 the output is beta: nonzero on the 4 scalars, zero on the 9 vector parts
    out0 = film(torch.zeros(1, irreps.dim), cond[:1])
    assert torch.all(out0[0, 4:] == 0) and torch.any(out0[0, :4] != 0)


def test_state_features_encoding():
    f = state_features(torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 2.0, 3.0]))
    assert f.tolist() == [[0, 1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0, 1]]


def test_film_model_equals_mace_at_identity():
    """FiLMScaleShiftMACE.forward with gamma=1, beta=0 reproduces MACE's own forward."""
    model_c = build_model("C", SMALL, Z, offset_for("C"), 8.0, 1.3, 0.1).backbone
    torch.manual_seed(0)
    plain = build_model("A", SMALL, Z, offset_for("A"), 8.0, 1.3, 0.1).backbone
    missing, unexpected = plain.load_state_dict(model_c.state_dict(), strict=False)
    assert not missing and all(k.startswith("films.") for k in unexpected)
    for state in range(3):
        b = batch_of([pyridine(state), with_state(molecule("CH3CH2OH"), state)])
        oc = model_c(dict(b), compute_force=True)
        b = batch_of([pyridine(state), with_state(molecule("CH3CH2OH"), state)])
        op = ScaleShiftMACE.forward(plain, dict(b), compute_force=True)
        torch.testing.assert_close(oc["energy"], op["energy"])
        torch.testing.assert_close(oc["forces"], op["forces"])


# ---------------------------------------------------------------- whole models, all four
@pytest.mark.parametrize("kind", KINDS)
def test_rotation_invariance_and_force_equivariance(kind):
    model = make(kind)
    R = Rotation.random(random_state=7).as_matrix()
    for state in range(3):
        at = pyridine(state)
        rot = at.copy()
        rot.positions = at.positions @ R.T + np.array([0.3, -1.0, 2.0])   # rotate + translate
        e, f = energy_forces(model, [at])
        e_r, f_r = energy_forces(model, [rot])
        np.testing.assert_allclose(e_r, e, atol=1e-9)
        np.testing.assert_allclose(f_r, f @ R.T, atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_permutation_invariance(kind):
    model = make(kind)
    at = pyridine(1)
    perm = np.random.default_rng(0).permutation(len(at))
    e, f = energy_forces(model, [at])
    e_p, f_p = energy_forces(model, [at[perm]])
    np.testing.assert_allclose(e_p, e, atol=1e-9)
    np.testing.assert_allclose(f_p, f[perm], atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_forces_match_finite_differences(kind):
    model = make(kind)
    at = pyridine(2)
    _, f = energy_forces(model, [at])
    h = 1e-5
    for i, k in [(0, 0), (3, 1), (7, 2), (10, 0)]:
        plus, minus = at.copy(), at.copy()
        plus.positions[i, k] += h
        minus.positions[i, k] -= h
        fd = -(energy_forces(model, [plus])[0][0] - energy_forces(model, [minus])[0][0]) / (2 * h)
        assert abs(fd - f[i, k]) < 1e-6, (i, k, fd, f[i, k])


@pytest.mark.parametrize("kind", KINDS)
def test_state_dependence(kind):
    """A must give one energy for all three states; the others must distinguish them
    beyond the fixed offset (i.e. the network itself sees the state)."""
    model = make(kind)
    outs = [model(batch_of([pyridine(s)]), compute_force=True) for s in range(3)]
    inter = [float(o["energy"] - o["offset_energy"]) for o in outs]
    forces = [o["forces"].detach() for o in outs]
    if kind == "A":
        assert len({round(float(o["energy"]), 10) for o in outs}) == 1
        assert all(torch.equal(forces[0], f) for f in forces)
    else:
        assert abs(inter[0] - inter[1]) > 1e-6 and abs(inter[0] - inter[2]) > 1e-6
        assert not torch.allclose(forces[0], forces[1])


@pytest.mark.parametrize("kind", KINDS)
def test_mixed_state_batch_equals_single(kind):
    """States are per molecule: a batch holding different states must give the same
    result as evaluating each molecule alone (checks the graph -> node broadcast)."""
    model = make(kind)
    mols = [pyridine(0), with_state(molecule("CH3CH2OH"), 1), pyridine(2)]
    e_batch, f_batch = energy_forces(model, mols)
    e_single = np.concatenate([energy_forces(model, [m])[0] for m in mols])
    f_single = np.concatenate([energy_forces(model, [m])[1] for m in mols])
    np.testing.assert_allclose(e_batch, e_single, atol=1e-9)
    np.testing.assert_allclose(f_batch, f_single, atol=1e-9)


@pytest.mark.parametrize("kind", ["builtin", "B", "C"])
def test_state_parameters_get_gradients(kind):
    """The parameters that carry the state are trained (receive a gradient)."""
    model = make(kind)
    out = model(batch_of([pyridine(0), pyridine(1), pyridine(2)]), training=True)
    (out["energy"].sum() + out["forces"].pow(2).sum()).backward()
    key = {"builtin": "joint_embedding", "B": "node_embedding", "C": "films"}[kind]
    params = [(n, p) for n, p in model.named_parameters() if key in n]
    assert params
    for n, p in params:
        assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_parameter_counts_reported():
    counts = {k: count_parameters(make(k)) for k in KINDS}
    assert counts["A"] < counts["builtin"] and counts["A"] < counts["C"] < counts["B"]


def test_offset_is_identical_across_state_aware_models():
    """Fairness decision 1: same fixed offset for builtin, B and C, not trained; and A
    cannot be given a state-aware offset by mistake."""
    table, const = np.arange(6, dtype=float)[None], (0.0, 12.0, 2.5)
    models = [build_model(k, SMALL, Z, StateOffset(table, const), 8.0, 1.0, 0.0)
              for k in ("builtin", "B", "C")]
    for m in models:
        assert torch.equal(m.offset.table, torch.tensor(table))
        assert torch.equal(m.offset.state_constant, torch.tensor(const))
        assert not any("offset" in n for n, _ in m.named_parameters())
        assert torch.all(m.backbone.atomic_energies_fn.atomic_energies == 0)
    with pytest.raises(ValueError):
        build_model("A", SMALL, Z, StateOffset(table, const), 8.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        build_model("C", SMALL, Z, StateOffset(table), 8.0, 1.0, 0.0)


def test_training_statistics_on_synthetic_data():
    true = np.array([[-13.0, -40.0, -55.0, -70.0, -90.0, -100.0],
                     [-12.5, -39.6, -54.6, -69.6, -89.6, -99.6],
                     [-12.9, -39.9, -54.9, -69.9, -89.9, -99.9]])
    atoms = []
    for name in ("C5H5N", "CH3CH2OH", "HCF3", "SH2", "C6H6", "CH3CH2NH2"):
        for s in range(3):
            at = molecule(name)
            e = sum(true[s, Z.index(z)] for z in at.numbers)
            atoms.append(with_state(at, s, energy=e))
    graphs = to_graphs(atoms, Z_TABLE, 5.0)
    stats = training_statistics(atoms, Z_TABLE, graphs)
    np.testing.assert_allclose(stats["offsets"]["element"]["element_table"], true, atol=1e-8)
    assert abs(stats["shift"]["element"]) < 1e-8
    assert stats["avg_num_neighbors"] > 0
