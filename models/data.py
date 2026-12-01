"""Load the extxyz splits into MACE graphs and compute the training-set statistics that
every model shares (energy offsets, force scale, average number of neighbours).

All statistics come from the TRAINING split only, so validation and test data never
influence a model before evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from ase.io import read

# mace before e3nn.o3 (see SETUP_LOG.md)
from mace import data as mace_data
from mace.tools import torch_geometric
from mace.tools.utils import AtomicNumberTable

from .state import OFFSET_MODES, STATES, StateOffset, fit_offsets

SPLITS = ("train", "val", "test", "heldout_scaffold")
STATE_OF = {(q, m): i for i, (_, q, m) in enumerate(STATES)}


def read_split(data_dir: str | Path, split: str):
    """ASE Atoms list of one split (data/splits/<split>.extxyz)."""
    return read(Path(data_dir) / "splits" / f"{split}.extxyz", index=":")


# Elements allowed by the dataset filter (dataset/fragments.py): H, C, N, O, F, S.
# A fixed table means every model and every split use the same element one-hot.
ELEMENTS = (1, 6, 7, 8, 9, 16)


def z_table_from(atoms_list) -> AtomicNumberTable:
    """The fixed element table; fails if a structure has an element outside it, and warns
    if an element of the table never occurs in `atoms_list` (its fitted offset would be 0)."""
    present = {int(z) for at in atoms_list for z in at.numbers}
    if not present <= set(ELEMENTS):
        raise ValueError(f"elements {sorted(present - set(ELEMENTS))} not in {ELEMENTS}")
    missing = set(ELEMENTS) - present
    if missing:
        print(f"WARNING: elements {sorted(missing)} never occur in these structures")
    return AtomicNumberTable(list(ELEMENTS))


def to_graphs(atoms_list, z_table: AtomicNumberTable, r_max: float) -> list:
    """ase.Atoms (keys REF_energy, REF_forces, total_charge, total_spin) -> AtomicData."""
    keyspec = mace_data.KeySpecification.from_defaults()
    configs = [mace_data.config_from_atoms(at, key_specification=keyspec) for at in atoms_list]
    return [mace_data.AtomicData.from_config(c, z_table=z_table, cutoff=r_max) for c in configs]


def loader(graphs: list, batch_size: int, shuffle: bool, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return torch_geometric.dataloader.DataLoader(
        graphs, batch_size=batch_size, shuffle=shuffle, drop_last=False, generator=gen)


def state_of(at) -> int:
    return STATE_OF[(int(round(at.info["total_charge"])), int(round(at.info["total_spin"])))]


def training_statistics(train_atoms, z_table: AtomicNumberTable, train_graphs) -> Dict:
    """Offsets for every mode (state.fit_offsets), force RMS, mean residuals, avg neighbours."""
    zs = list(z_table.zs)
    counts = np.array([[int((at.numbers == z).sum()) for z in zs] for at in train_atoms], float)
    energies = np.array([at.info["REF_energy"] for at in train_atoms])
    states = np.array([state_of(at) for at in train_atoms])
    n_atoms = counts.sum(1)

    offsets, shifts, residual_mae = {}, {}, {}
    for mode in OFFSET_MODES:
        table, const = fit_offsets(counts, energies, states, mode)
        rows = states if len(table) > 1 else np.zeros_like(states)
        e0 = np.einsum("ij,ij->i", counts, table[rows]) + const[states]
        offsets[mode] = {"element_table": table, "state_constant": const}
        shifts[mode] = float(np.mean((energies - e0) / n_atoms))
        residual_mae[mode] = float(np.mean(np.abs(energies - e0)))

    forces = np.concatenate([at.arrays["REF_forces"].ravel() for at in train_atoms])
    neigh = []
    for g in train_graphs:
        _, receivers = g.edge_index
        neigh.append(torch.bincount(receivers, minlength=g.num_nodes))
    return {
        "z_list": zs,
        "offsets": offsets,            # {mode: {element_table, state_constant}}
        "shift": shifts,               # mean per-atom residual after the offset (ScaleShift)
        "offset_residual_mae_eV": residual_mae,
        "force_rms": float(np.sqrt(np.mean(forces ** 2))),
        "avg_num_neighbors": float(torch.cat(neigh).double().mean()),
        "n_train": len(train_atoms),
    }


def make_offset(stats: Dict, kind: str, mode: str) -> Tuple[StateOffset, float]:
    """Model A always gets the state-blind offset; the others get `mode` ("molecule" or
    "element"), the same for all three. Returns (offset module, ScaleShift shift)."""
    use = "blind" if kind == "A" else mode
    if kind != "A" and mode == "blind":
        raise ValueError("state-aware models need a state-aware offset")
    o = stats["offsets"][use]
    return StateOffset(o["element_table"], o["state_constant"]), stats["shift"][use]
