"""Model C: per-layer FiLM conditioning of MACE on the electronic state.

FiLM = feature-wise linear modulation (Perez et al., AAAI 2018). After every MACE layer
(interaction + product block) the node features are rescaled and shifted by amounts that
depend only on the molecule's state s = (total charge, multiplicity):

    h_t  ->  gamma_t(s) * h_t + beta_t(s)

Why this keeps the model equivariant (and how it is enforced below):
  * gamma_t(s) is one invariant number per channel and irrep block. Multiplying every
    component of an l = 1 vector channel (x, y, z) by the same invariant number commutes with
    rotations, so equivariance is preserved. A different number per component would break it.
  * beta_t(s) is added only to the scalar (0e) channels. Adding a constant to a vector
    channel would not rotate with the molecule, so vectors get no shift.
  * gamma and beta depend on the state only, not on positions, so forces are still exactly
    -dE/dx (autograd differentiates through the same graph).

Initialisation: the last linear layer of each FiLM network starts at zero, so at step 0
gamma = 1 and beta = 0 and model C is exactly plain MACE (tested in tests/test_models.py).
The state then has to earn its influence through training.

What is new compared with MACE's built-in embedding (Built-in): that one ADDS a state
vector to the scalar node features once, before the first layer. FiLM acts at EVERY layer,
on vector channels too, and MULTIPLIES as well as adds.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

# mace must be imported before e3nn.o3 (e3nn 0.4.4 + torch >= 2.6, see SETUP_LOG.md).
from mace.modules.models import ScaleShiftMACE
from mace.modules.utils import get_outputs, prepare_graph
from mace.tools.scatter import scatter_sum

# isort: split
from e3nn import o3  # noqa: E402

N_CHARGE_CLASSES = 3  # charge -1, 0, +1  -> index charge + 1
N_MULT_CLASSES = 4  # multiplicity 1..3 -> index = multiplicity (index 0 unused)
STATE_FEATURE_DIM = N_CHARGE_CLASSES + N_MULT_CLASSES


def state_features(total_charge: torch.Tensor, total_spin: torch.Tensor) -> torch.Tensor:
    """Per-graph state input to FiLM: one-hot(charge + 1) concatenated with one-hot(mult).

    Same encoding as our Built-in embedding_specs (charge offset 1, multiplicity as index),
    so both models see the state in the same form.
    """
    q = torch.round(total_charge).long() + 1
    m = torch.round(total_spin).long()
    if bool(((q < 0) | (q >= N_CHARGE_CLASSES) | (m < 1) | (m >= N_MULT_CLASSES)).any()):
        raise ValueError("charge or multiplicity outside the FiLM encoding range")
    dtype = torch.get_default_dtype()
    return torch.cat(
        [
            torch.nn.functional.one_hot(q, N_CHARGE_CLASSES),
            torch.nn.functional.one_hot(m, N_MULT_CLASSES),
        ],
        dim=-1,
    ).to(dtype)


class FiLM(torch.nn.Module):
    """gamma(s) * h + beta(s) on e3nn features, respecting equivariance.

    irreps: layout of h, e.g. 64x0e + 64x1o. e3nn stores each block (mul, ir) as
    [mul, 2l+1] flattened, so channel c of a 1o block occupies 3 consecutive positions.
    """

    def __init__(self, irreps: o3.Irreps, in_dim: int = STATE_FEATURE_DIM, hidden: int = 16):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        gamma_index: List[int] = []  # feature position -> which gamma it uses
        beta_positions: List[int] = []  # feature positions of the scalar (0e) channels
        n_gamma, pos = 0, 0
        for mul, ir in self.irreps:
            for _ in range(mul):
                gamma_index += [n_gamma] * ir.dim
                if ir.l == 0 and ir.p == 1:
                    beta_positions.append(pos)
                n_gamma += 1
                pos += ir.dim
        self.n_gamma = n_gamma
        self.n_beta = len(beta_positions)
        self.register_buffer("gamma_index", torch.tensor(gamma_index, dtype=torch.long))
        self.register_buffer("beta_positions", torch.tensor(beta_positions, dtype=torch.long))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, self.n_gamma + self.n_beta),
        )
        torch.nn.init.zeros_(self.net[-1].weight)  # identity at initialisation
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """h: [n_nodes, irreps.dim]; cond: [n_nodes, in_dim] state features of each node."""
        out = self.net(cond)
        gamma = 1.0 + out[:, : self.n_gamma]  # [n_nodes, n_gamma]
        beta = out[:, self.n_gamma :]  # [n_nodes, n_beta]
        h = h * gamma[:, self.gamma_index]  # same gamma for x, y, z
        shift = torch.zeros_like(h)
        shift[:, self.beta_positions] = beta  # scalars only
        return h + shift


class FiLMScaleShiftMACE(ScaleShiftMACE):
    """ScaleShiftMACE with a FiLM layer after every interaction + product block.

    forward() below is MACE 0.3.17's ScaleShiftMACE.forward (models.py L459-629) reduced to
    the options this project uses (no LAMMPS, no pair repulsion, no built-in embedding,
    no stress), with one added line per layer: node_feats = film(node_feats, cond).
    tests/test_models.py checks that, with FiLM at its identity initialisation, this forward
    gives exactly the same energies and forces as MACE's own forward.
    """

    def __init__(self, film_hidden: int = 16, **kwargs):
        super().__init__(**kwargs)
        if hasattr(self, "joint_embedding") or hasattr(self, "pair_repulsion"):
            raise ValueError("FiLM model is meant to run without embedding_specs / ZBL")
        self.films = torch.nn.ModuleList(
            [FiLM(product.linear.irreps_out, hidden=film_hidden) for product in self.products]
        )

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
        **kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:
        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
        )
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        node_heads = ctx.node_heads.to(torch.int64)

        # Per-element E0 (zero in this project: the offset lives in StateConditioned below)
        node_e0 = self.atomic_energies_fn(data["node_attrs"])[num_atoms_arange, node_heads]
        e0 = scatter_sum(src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs).to(
            ctx.vectors.dtype
        )

        node_feats = self.node_embedding(data["node_attrs"])
        edge_attrs = self.spherical_harmonics(ctx.vectors)
        edge_feats, cutoff = self.radial_embedding(
            ctx.lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
        )

        # State of each node's molecule, as FiLM input: [n_graphs, 7] -> [n_nodes, 7]
        cond = state_features(data["total_charge"], data["total_spin"])
        cond = cond.to(node_feats.dtype)[data["batch"]]

        node_es_list = [torch.zeros_like(node_e0)]
        node_feats_list: List[torch.Tensor] = []
        for i, (interaction, product, film) in enumerate(
            zip(self.interactions, self.products, self.films)  # noqa: B905 (deferred: model code, training under way)
        ):
            node_feats, sc = interaction(
                node_attrs=data["node_attrs"],
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data["edge_index"],
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=None,
                lammps_natoms=(0, 0),
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=data["node_attrs"])
            node_feats = film(node_feats, cond)  # <-- the only change to MACE
            node_feats_list.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es_list.append(
                readout(node_feats_list[feat_idx], node_heads)[num_atoms_arange, node_heads]
            )

        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        node_inter_es = self.scale_shift(node_inter_es, node_heads)
        inter_e = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)
        total_energy = e0 + inter_e

        forces, virials, stress, hessian, _, _ = get_outputs(
            energy=inter_e,
            positions=ctx.positions,
            displacement=ctx.displacement,
            vectors=ctx.vectors,
            cell=ctx.cell,
            pbc=ctx.pbc,
            training=training,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=compute_hessian,
            compute_edge_forces=False,
        )
        return {
            "energy": total_energy,
            "node_energy": node_e0 + node_inter_es,
            "interaction_energy": inter_e,
            "forces": forces,
            "virials": virials,
            "stress": stress,
            "hessian": hessian,
            "displacement": ctx.displacement,
            "node_feats": torch.cat(node_feats_list, dim=-1),
        }
