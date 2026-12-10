"""Electronic state bookkeeping and the shared per-state energy offset.

Project Brief, sections 3 (fairness decision 1) and 4.

Conventions (MACE 0.3.17): `total_charge` is the net charge, `total_spin` is the spin
MULTIPLICITY 2S+1 (see setup/builtin_charge_spin_notes.md section 4). Our three states:

    index 0  singlet  (charge 0, multiplicity 1)
    index 1  cation   (charge +1, multiplicity 2)
    index 2  triplet  (charge 0, multiplicity 3)

The energy offset. Every MACE model adds a constant per-atom energy E0 that depends on the
element only. For our data that cannot be enough: the cation of the same geometry is about
10-14 eV higher (raw GFN2 ionisation energy). The Brief asks that every state-aware model
(Built-in, B, C) gets exactly the same offset, so that differences between them come from
how the state enters the layers, not from who absorbs the constant part of the gap.

Here the offset is fixed (fitted once by least squares on the training set, never trained)
and identical for Built-in, B and C. Two forms are implemented (see fit_offsets); the
default "molecule" form is a per-element E0 plus one constant per state and molecule.
Model A (state-blind) gets a per-element E0 fitted on all states pooled, which is what
plain MACE would do.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch

# Same order everywhere: the index of a state is its position in this tuple.
STATES: Tuple[Tuple[str, int, int], ...] = (
    ("singlet", 0, 1),
    ("cation", 1, 2),
    ("triplet", 0, 3),
)
STATE_NAMES = [s[0] for s in STATES]
N_STATES = len(STATES)


def state_index(total_charge: torch.Tensor, total_spin: torch.Tensor) -> torch.Tensor:
    """Map per-graph (charge, multiplicity) to the state index 0/1/2.

    Raises if a graph has a state that is not in STATES (it would otherwise be
    silently treated as state 0).
    """
    charge = torch.round(total_charge).long()
    mult = torch.round(total_spin).long()
    idx = torch.full_like(charge, -1)
    for i, (_, q, m) in enumerate(STATES):
        idx = torch.where((charge == q) & (mult == m), torch.full_like(idx, i), idx)
    if bool((idx < 0).any()):
        bad = torch.stack([charge, mult], -1)[idx < 0][:3].tolist()
        raise ValueError(f"unknown (charge, multiplicity) in batch, e.g. {bad}")
    return idx


OFFSET_MODES = ("blind", "molecule", "element")


def fit_offsets(
    element_counts: np.ndarray,
    energies: np.ndarray,
    states: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of the fixed energy offset on the training set.

    element_counts: [n_structures, n_elements] number of atoms of each element.
    energies:       [n_structures] reference energies (eV).
    states:         [n_structures] state index 0/1/2.
    mode:
      "blind"     E = sum_atoms e[Z]                      (model A: one table, no state)
      "molecule"  E = sum_atoms e[Z] + delta[state]       (delta[singlet] = 0; one constant
                  per MOLECULE, so the state gap does not grow with molecule size, like a
                  vertical ionisation energy or singlet-triplet gap)
      "element"   E = sum_atoms e[state, Z]               (a separate table per state, so
                  the state gap is a sum over atoms and grows with molecule size)
    Returns (element_table [n_rows, n_elements], state_constant [N_STATES]); n_rows is 3 for
    "element" and 1 otherwise.

    np.linalg.lstsq returns the minimum-norm solution, so an element that never appears
    gets 0 instead of an error (data.z_table_from warns when that happens).
    """
    if mode not in OFFSET_MODES:
        raise ValueError(f"mode must be one of {OFFSET_MODES}")
    constants = np.zeros(N_STATES)
    if mode == "blind":
        coef, *_ = np.linalg.lstsq(element_counts, energies, rcond=None)
        return coef[None, :], constants
    if mode == "molecule":
        indicators = np.stack([states == s for s in range(1, N_STATES)], 1).astype(float)
        coef, *_ = np.linalg.lstsq(np.hstack([element_counts, indicators]), energies, rcond=None)
        n_el = element_counts.shape[1]
        constants[1:] = coef[n_el:]
        return coef[None, :n_el], constants
    table = []
    for s in range(N_STATES):
        mask = states == s
        if mask.sum() == 0:
            raise ValueError(f"no training structures in state {s}")
        coef, *_ = np.linalg.lstsq(element_counts[mask], energies[mask], rcond=None)
        table.append(coef)
    return np.array(table), constants


class StateOffset(torch.nn.Module):
    """Fixed energy offset (buffers, never trained):

        offset(molecule) = sum over atoms of E0[row, Z]  +  delta[state]

    where row = state if the table has 3 rows ("element" mode) and 0 otherwise.
    forward(node_attrs, node_state, graph_state, batch, num_graphs) -> [num_graphs] energies.
    node_attrs is the element one-hot [n_nodes, n_elements].
    """

    def __init__(
        self, element_table: np.ndarray, state_constant: Sequence[float] = (0.0, 0.0, 0.0)
    ):
        super().__init__()
        table = np.atleast_2d(np.asarray(element_table, dtype=float))
        dtype = torch.get_default_dtype()
        self.register_buffer("table", torch.tensor(table, dtype=dtype))
        self.register_buffer("state_constant", torch.tensor(list(state_constant), dtype=dtype))

    @property
    def state_aware(self) -> bool:
        return self.table.shape[0] > 1 or bool(self.state_constant.abs().sum() > 0)

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_state: torch.Tensor,
        graph_state: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        row = node_state if self.table.shape[0] > 1 else torch.zeros_like(node_state)
        per_node = (node_attrs * self.table.to(node_attrs.dtype)[row]).sum(-1)  # E0[row, Z]
        per_graph = torch.zeros(num_graphs, dtype=node_attrs.dtype, device=node_attrs.device)
        per_graph = per_graph.index_add(0, batch, per_node)
        return per_graph + self.state_constant.to(node_attrs.dtype)[graph_state]
