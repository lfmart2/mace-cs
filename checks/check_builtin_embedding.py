"""Independent check of MACE's built-in charge/spin embedding (mace-torch 0.3.17).

NOT YET RUN: written against the 0.3.17 source but not executed; run it on the
WSL2 machine after creating the environment:   python check_builtin_embedding.py

What it checks on an untrained, randomly initialised model:
  1. With embedding_specs, a model has a `joint_embedding` module; without, it does not.
  2. Changing total_charge / total_spin changes the predicted energy (state enters).
  3. Energy is invariant to a random rotation for each state (equivariance kept).
  4. Forces equal -dE/dx by finite difference (energy-force consistency).
  5. After one backward pass, every joint_embedding parameter has a gradient,
     i.e. the embedding is trained, from scratch, with the rest of the model.
"""

import numpy as np
import torch
from ase import Atoms

# Import mace BEFORE e3nn.o3. `import mace` sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# (mace/__init__.py line 5). e3nn 0.4.4 loads its packaged constants.pt with torch.load,
# which PyTorch >= 2.6 refuses by default (weights_only=True). Importing e3nn.o3 first
# fails with "UnpicklingError: Weights only load failed".
from mace import data as mace_data
from mace import modules
from mace.tools import torch_geometric, utils
from scipy.spatial.transform import Rotation

# isort: split
from e3nn import o3  # noqa: E402  (must come after mace)

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

Z = [1, 6, 7, 8]
z_table = utils.AtomicNumberTable(Z)
R_MAX = 5.0

# total_spin in MACE is the spin MULTIPLICITY (2S+1; default 1.0 = singlet).
# Our states: neutral singlet (0, 1), radical cation (+1, 2), triplet (0, 3).
EMBEDDING_SPECS = {
    "total_charge": {
        "type": "categorical",
        "per": "graph",
        "num_classes": 3,
        "emb_dim": 16,
        "offset": 1,
    },  # charge -1..+1 -> index 0..2
    "total_spin": {
        "type": "categorical",
        "per": "graph",
        "num_classes": 4,
        "emb_dim": 16,
    },  # multiplicity 1..3 -> index 1..3
}


def build(specs):
    return modules.ScaleShiftMACE(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        num_interactions=2,
        num_elements=len(Z),
        hidden_irreps=o3.Irreps("16x0e+16x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.zeros(len(Z)),
        avg_num_neighbors=4.0,
        atomic_numbers=Z,
        correlation=2,
        gate=torch.nn.functional.silu,
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
        embedding_specs=specs,
    )


def molecule():
    # Formamide-like geometry; any small H/C/N/O molecule is fine for this check.
    return Atoms(
        "HCONHH",
        positions=[
            [0.00, 0.00, 0.00],
            [1.10, 0.00, 0.00],
            [1.70, 1.05, 0.00],
            [1.80, -1.20, 0.10],
            [2.80, -1.25, 0.15],
            [1.30, -2.05, 0.05],
        ],
    )


def batch(atoms, charge, mult):
    atoms = atoms.copy()
    atoms.info["charge"] = charge
    atoms.info["spin"] = mult
    keyspec = mace_data.KeySpecification(
        info_keys={"total_charge": "charge", "total_spin": "spin"}, arrays_keys={}
    )
    cfg = mace_data.config_from_atoms(atoms, key_specification=keyspec)
    graph = mace_data.AtomicData.from_config(cfg, z_table=z_table, cutoff=R_MAX)
    loader = torch_geometric.dataloader.DataLoader([graph], batch_size=1, shuffle=False)
    return next(iter(loader)).to_dict()


def energy_forces(model, atoms, q, m):
    out = model(batch(atoms, q, m), training=False, compute_force=True)
    return out["energy"].item(), out["forces"].detach().numpy()


def main():
    plain, cond = build(None), build(EMBEDDING_SPECS)
    assert not hasattr(plain, "joint_embedding")
    assert hasattr(cond, "joint_embedding")
    print("[1] joint_embedding present only when embedding_specs is given: OK")

    mol = molecule()
    states = [(0, 1), (1, 2), (0, 3)]
    E = {s: energy_forces(cond, mol, *s)[0] for s in states}
    print("[2] energies by (charge, multiplicity):", E)
    assert len({round(e, 10) for e in E.values()}) == 3, "state does not change energy"

    rot = Rotation.random(random_state=1).as_matrix()
    rmol = mol.copy()
    rmol.positions = mol.positions @ rot.T
    for s in states:
        assert abs(E[s] - energy_forces(cond, rmol, *s)[0]) < 1e-8
    print("[3] rotation invariance for all states: OK")

    _, F = energy_forces(cond, mol, 1, 2)
    h, i, k = 1e-5, 2, 1
    p, mneg = mol.copy(), mol.copy()
    p.positions[i, k] += h
    mneg.positions[i, k] -= h
    fd = -(energy_forces(cond, p, 1, 2)[0] - energy_forces(cond, mneg, 1, 2)[0]) / (2 * h)
    assert abs(fd - F[i, k]) < 1e-6, (fd, F[i, k])
    print(f"[4] force vs finite difference: {F[i, k]:.8f} vs {fd:.8f}: OK")

    cond.train()
    out = cond(batch(mol, 1, 2), training=True, compute_force=True)
    (out["energy"].sum() + out["forces"].pow(2).sum()).backward()
    missing = [
        n
        for n, p in cond.joint_embedding.named_parameters()
        if p.grad is None or p.grad.abs().sum() == 0
    ]
    assert not missing, f"no gradient: {missing}"
    print("[5] all joint_embedding parameters receive gradients: OK")


if __name__ == "__main__":
    main()
