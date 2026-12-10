"""Build the four models of the ablation with one function, so that everything except the
way the state enters is identical (Project Brief, section 3).

    kind      how the state enters                                    offset
    A         not at all (unmodified ScaleShiftMACE)                  state-blind
    builtin   MACE's own GenericJointEmbedding (embedding_specs):     shared
              added once to the scalar features before layer 1
    B         state one-hot appended to node_attrs, so it reaches     shared
              the input embedding, every skip connection and every
              product block through learned weights
    C         FiLM after every layer: h -> gamma(s) h + beta(s)       shared

Every model is wrapped in StateConditioned, which adds the fixed energy offset
(models/state.py), identical for Built-in, B and C. MACE's own per-element E0 is set to zero
inside the backbone so the offset is counted once.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

# mace before e3nn.o3 (see SETUP_LOG.md)
from mace import modules
from mace.modules.models import ScaleShiftMACE

# isort: split
from e3nn import o3  # noqa: E402

from .film import FiLMScaleShiftMACE
from .state import N_STATES, StateOffset, state_index

KINDS = ("A", "builtin", "B", "C")

# Built-in embedding specification, same as setup/check_builtin_embedding.py.
# Categorical index = value + offset: charge -1..+1 -> 0..2, multiplicity 1..3 -> 1..3.
BUILTIN_EMBEDDING_SPECS = {
    "total_charge": {
        "type": "categorical",
        "per": "graph",
        "num_classes": 3,
        "emb_dim": 16,
        "offset": 1,
    },
    "total_spin": {"type": "categorical", "per": "graph", "num_classes": 4, "emb_dim": 16},
}


@dataclass
class ModelConfig:
    """Size and physics settings shared by all four models. Defaults follow mace-torch's
    command-line defaults except channels / max_L, which the timed first run decides."""

    channels: int = 64
    max_L: int = 1  # 0 -> 64x0e, 1 -> 64x0e + 64x1o
    num_interactions: int = 2
    r_max: float = 5.0
    num_bessel: int = 8
    num_polynomial_cutoff: int = 5
    max_ell: int = 3
    correlation: int = 3
    MLP_irreps: str = "16x0e"
    radial_MLP: List[int] = field(default_factory=lambda: [64, 64, 64])
    film_hidden: int = 16

    def hidden_irreps(self) -> o3.Irreps:
        parts = [f"{self.channels}x0e"] + ([f"{self.channels}x1o"] if self.max_L >= 1 else [])
        if self.max_L >= 2:
            parts.append(f"{self.channels}x2e")
        return o3.Irreps("+".join(parts))


class StateConditioned(torch.nn.Module):
    """Backbone + fixed per-state energy offset (+ the state one-hot input for model B).

    energy = backbone energy + sum over atoms of E0[state, element]
    The offset does not depend on positions, so forces come from the backbone alone.
    """

    def __init__(
        self,
        kind: str,
        backbone: torch.nn.Module,
        offset: StateOffset,
        config: ModelConfig,
        z_list: List[int],
    ):
        super().__init__()
        self.kind = kind
        self.backbone = backbone
        self.offset = offset
        self.config = config
        self.z_list = list(z_list)

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        **kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:
        num_graphs = data["ptr"].numel() - 1
        graph_state = state_index(data["total_charge"], data["total_spin"])
        node_state = graph_state[data["batch"]]

        e_off = self.offset(data["node_attrs"], node_state, graph_state, data["batch"], num_graphs)

        if self.kind == "B":
            data = dict(data)  # do not modify the caller's batch
            onehot = torch.nn.functional.one_hot(node_state, N_STATES)
            data["node_attrs"] = torch.cat(
                [data["node_attrs"], onehot.to(data["node_attrs"].dtype)], -1
            )

        out = dict(self.backbone(data, training=training, compute_force=compute_force, **kwargs))
        out["energy"] = out["energy"] + e_off
        out["offset_energy"] = e_off
        return out


def build_model(
    kind: str,
    config: ModelConfig,
    z_list: List[int],
    offset: StateOffset,
    avg_num_neighbors: float,
    scale: float,
    shift: float,
) -> StateConditioned:
    """Build one of the four models around a fixed energy offset (models/state.py).
    Model A must get a state-blind offset; the others a state-aware one."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if offset.table.shape[1] != len(z_list):
        raise ValueError("offset table does not match the element list")
    if (kind == "A") == offset.state_aware:
        raise ValueError(
            f"model {kind} needs a {'state-blind' if kind == 'A' else 'state-aware'} offset"
        )

    n_attrs = len(z_list) + (N_STATES if kind == "B" else 0)
    interaction = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    common = dict(
        r_max=config.r_max,
        num_bessel=config.num_bessel,
        num_polynomial_cutoff=config.num_polynomial_cutoff,
        max_ell=config.max_ell,
        interaction_cls=interaction,
        interaction_cls_first=interaction,
        num_interactions=config.num_interactions,
        num_elements=n_attrs,
        hidden_irreps=config.hidden_irreps(),
        MLP_irreps=o3.Irreps(config.MLP_irreps),
        atomic_energies=np.zeros(n_attrs),
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=list(z_list),
        correlation=config.correlation,
        gate=torch.nn.functional.silu,
        radial_MLP=list(config.radial_MLP),
        atomic_inter_scale=scale,
        atomic_inter_shift=shift,
    )
    if kind == "C":
        backbone = FiLMScaleShiftMACE(film_hidden=config.film_hidden, **common)
    elif kind == "builtin":
        backbone = ScaleShiftMACE(
            embedding_specs=BUILTIN_EMBEDDING_SPECS, use_embedding_readout=False, **common
        )
    else:
        backbone = ScaleShiftMACE(**common)
    return StateConditioned(kind, backbone, offset, config, z_list)


def count_parameters(model: torch.nn.Module) -> int:
    """Trainable parameters only (the offset table is a buffer and is not counted)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def config_to_dict(config: ModelConfig) -> dict:
    return asdict(config)
