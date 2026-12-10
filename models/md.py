"""Short NVE stability tests of trained models (Project Brief, section 5, item 3).

These are stability tests, not production MD: does a trained model keep a molecule intact
and conserve energy for 10 ps in a given electronic state?

Protocol (one trajectory per molecule and state):
  * start from the xTB minimum of that state (geometry with source = "min" and
    source_state = state), so every model starts from the same structure;
  * Maxwell-Boltzmann velocities at 600 K from a fixed seed (mean T about 300 K, because the
    run starts at a minimum), centre-of-mass momentum and total angular momentum removed;
  * velocity Verlet, time step 1 fs, 10 ps (10,000 steps), model in float64
    (scripts/nve.py defaults; see DECISIONS_LOG rows 16-17);
  * every `log_every` steps record time, potential, kinetic and total energy;
  * stop at the first unphysical event:
      - "bond_change": the covalent-bond graph differs from the starting one (a bond is
        formed or broken; bonds are pairs closer than 1.25 x the sum of covalent radii);
      - "close_contact": any two atoms closer than 0.6 A;
      - "energy_blowup": |E_tot - E_tot(0)| > 1 eV;
      - "nan": non-finite energy or forces.
Reported per trajectory: time to the first event (or the full 10 ps), energy drift (slope of
a straight-line fit of E_tot(t), in meV/atom/ps) and the RMS fluctuation of E_tot.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.data import covalent_radii
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.md.verlet import VelocityVerlet
from mace.tools import torch_geometric

from .data import to_graphs


class StateModelCalculator(Calculator):
    """ASE calculator for one of our models in a fixed electronic state.

    The state is set once (charge, multiplicity) and written into every graph, exactly as
    in training (keys total_charge and total_spin = multiplicity)."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, model, z_table, r_max: float, charge: int, multiplicity: int, **kw):
        super().__init__(**kw)
        self.model, self.z_table, self.r_max = model, z_table, r_max
        self.charge, self.multiplicity = charge, multiplicity

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        at = self.atoms.copy()
        at.info.update(total_charge=self.charge, total_spin=self.multiplicity)
        graph = to_graphs([at], self.z_table, self.r_max)[0]
        batch = next(iter(torch_geometric.dataloader.DataLoader([graph], batch_size=1)))
        out = self.model(batch.to_dict(), training=False, compute_force=True)
        self.results = {
            "energy": float(out["energy"].detach()[0]),
            "forces": out["forces"].detach().double().numpy(),
        }


def bond_graph(atoms, factor: float = 1.25) -> np.ndarray:
    """Boolean adjacency: atoms i, j bonded if d_ij < factor * (r_cov,i + r_cov,j)."""
    d = atoms.get_all_distances()
    r = covalent_radii[atoms.numbers]
    adj = d < factor * (r[:, None] + r[None, :])
    np.fill_diagonal(adj, False)
    return adj


def check_event(
    atoms,
    ref_bonds: np.ndarray,
    e_tot: float,
    e0: float,
    min_dist: float = 0.6,
    max_de: float = 1.0,
) -> Optional[str]:
    """Name of the first unphysical event in this frame, or None."""
    if not np.isfinite(e_tot) or not np.all(np.isfinite(atoms.get_forces())):
        return "nan"
    d = atoms.get_all_distances()
    np.fill_diagonal(d, np.inf)
    if d.min() < min_dist:
        return "close_contact"
    if not np.array_equal(bond_graph(atoms), ref_bonds):
        return "bond_change"
    if abs(e_tot - e0) > max_de:
        return "energy_blowup"
    return None


def drift_per_atom(t_ps: np.ndarray, e_tot: np.ndarray, n_atoms: int) -> float:
    """Slope of a least-squares line through E_tot(t), in meV/atom/ps."""
    if len(t_ps) < 2:
        return float("nan")
    slope = np.polyfit(t_ps, e_tot, 1)[0]
    return 1000 * float(slope) / n_atoms


def run_nve(
    atoms,
    calc,
    *,
    temperature_K: float = 300.0,
    dt_fs: float = 0.5,
    total_ps: float = 10.0,
    log_every: int = 20,
    seed: int = 0,
) -> Dict:
    """One NVE trajectory; returns a summary and the energy time series."""
    atoms = atoms.copy()
    atoms.calc = calc
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)
    ref_bonds = bond_graph(atoms)
    dyn = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
    n_steps = int(round(total_ps * 1000 / dt_fs))
    e0 = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    series = {
        "t_ps": [0.0],
        "e_pot": [atoms.get_potential_energy()],
        "e_kin": [atoms.get_kinetic_energy()],
        "e_tot": [e0],
    }
    event, t_event = None, None
    t0 = time.perf_counter()
    for step in range(log_every, n_steps + 1, log_every):
        dyn.run(log_every)
        e_pot = atoms.get_potential_energy()
        e_kin = atoms.get_kinetic_energy()
        t_ps = step * dt_fs / 1000
        series["t_ps"].append(t_ps)
        series["e_pot"].append(e_pot)
        series["e_kin"].append(e_kin)
        series["e_tot"].append(e_pot + e_kin)
        event = check_event(atoms, ref_bonds, e_pot + e_kin, e0)
        if event is not None:
            t_event = t_ps
            break
    t = np.array(series["t_ps"])
    e = np.array(series["e_tot"])
    stable = event is None
    return {
        "n_atoms": len(atoms),
        "stable": stable,
        "event": event,
        "time_to_event_ps": t_event if not stable else total_ps,
        "simulated_ps": float(t[-1]),
        "drift_meV_per_atom_ps": drift_per_atom(t, e, len(atoms)) if stable else float("nan"),
        "e_tot_rms_meV_per_atom": 1000 * float(np.std(e)) / len(atoms),
        "mean_temperature_K": float(np.mean(series["e_kin"]) / (1.5 * len(atoms) * units.kB)),
        "wall_s": time.perf_counter() - t0,
        "series": {k: [float(x) for x in v] for k, v in series.items()},
    }
