"""Evaluation of trained models (Project Brief, section 5, items 1, 2, 4 and 5).

1. Energy and force errors per state, on the test molecules and the held-out scaffold.
2. Errors in two derived, same-geometry quantities against GFN2-xTB:
      vertical ionisation energy   IE   = E(cation)  - E(singlet)
      singlet-triplet gap          dEST = E(triplet) - E(singlet)
   Every geometry is labelled in all three states, so both are exact differences of labels
   at identical coordinates. These are RAW GFN2 values (IE about 4.8 eV above experiment);
   only model-vs-xTB errors are reported, never comparisons with experiment.
3. Aggregation over seeds: mean and sample standard deviation.

Model A cannot distinguish states, so it predicts IE = dEST = 0 at every geometry; its
derived-quantity error is the full gap. That is reported as is: it is the failure the
study starts from.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Sequence

import numpy as np

from .data import loader, to_graphs
from .state import STATE_NAMES


def predict(model, atoms_list, z_table, r_max: float, batch_size: int = 50):
    """Predicted energies [n] (eV) and a list of force arrays, in the order of atoms_list."""
    graphs = to_graphs(atoms_list, z_table, r_max)
    energies, forces = [], []
    for batch in loader(graphs, batch_size, shuffle=False):
        b = batch.to_dict()
        out = model(b, training=False, compute_force=True)
        e = out["energy"].detach().double().numpy()
        f = out["forces"].detach().double().numpy()
        ptr = b["ptr"].numpy()
        energies.append(e)
        forces += [f[ptr[i] : ptr[i + 1]] for i in range(len(e))]
    return np.concatenate(energies), forces


def per_state_errors(atoms_list, e_pred, f_pred) -> Dict[str, Dict[str, float]]:
    """MAE of energy (meV per structure and meV/atom) and force components (meV/A), RMSE
    of forces, per state and for all states."""
    rows = defaultdict(lambda: defaultdict(list))
    for at, e, f in zip(atoms_list, e_pred, f_pred, strict=True):
        n = len(at)
        de = e - at.info["REF_energy"]
        df = (f - at.arrays["REF_forces"]).ravel()
        for key in (at.info["state"], "all"):
            rows[key]["e"].append(abs(de))
            rows[key]["epa"].append(abs(de) / n)
            rows[key]["f_abs"].append(np.abs(df))
            rows[key]["f_sq"].append(df**2)
    out = {}
    for key in STATE_NAMES + ["all"]:
        if key not in rows:
            continue
        r = rows[key]
        out[key] = {
            "n": len(r["e"]),
            "E_mae_meV": 1000 * float(np.mean(r["e"])),
            "E_mae_meV_per_atom": 1000 * float(np.mean(r["epa"])),
            "F_mae_meV_A": 1000 * float(np.mean(np.concatenate(r["f_abs"]))),
            "F_rmse_meV_A": 1000 * float(np.sqrt(np.mean(np.concatenate(r["f_sq"])))),
        }
    return out


def derived_quantities(atoms_list, e_pred) -> Dict[str, Dict[str, float]]:
    """Vertical IE and singlet-triplet gap errors at identical geometries.

    Structures are grouped by (mol_id, geom_id); a group must hold all three states at the
    same coordinates (checked), otherwise it is skipped and counted.
    """
    groups = defaultdict(dict)
    for i, at in enumerate(atoms_list):
        groups[(at.info["mol_id"], int(at.info["geom_id"]))][at.info["state"]] = i
    ref = {"IE": [], "dEST": []}
    pred = {"IE": [], "dEST": []}
    skipped = 0
    for idx in groups.values():
        if set(idx) != set(STATE_NAMES):
            skipped += 1
            continue
        pos = atoms_list[idx["singlet"]].positions
        if not all(np.allclose(atoms_list[j].positions, pos) for j in idx.values()):
            skipped += 1
            continue
        e_ref = {s: atoms_list[j].info["REF_energy"] for s, j in idx.items()}
        e_hat = {s: e_pred[j] for s, j in idx.items()}
        ref["IE"].append(e_ref["cation"] - e_ref["singlet"])
        pred["IE"].append(e_hat["cation"] - e_hat["singlet"])
        ref["dEST"].append(e_ref["triplet"] - e_ref["singlet"])
        pred["dEST"].append(e_hat["triplet"] - e_hat["singlet"])
    out = {"n_geometries": len(ref["IE"]), "n_skipped": skipped}
    for q in ("IE", "dEST"):
        r, p = np.array(ref[q]), np.array(pred[q])
        err = p - r
        out[q] = {
            "mae_meV": 1000 * float(np.mean(np.abs(err))) if len(err) else float("nan"),
            "rmse_meV": 1000 * float(np.sqrt(np.mean(err**2))) if len(err) else float("nan"),
            "mean_signed_meV": 1000 * float(np.mean(err)) if len(err) else float("nan"),
            "ref_mean_eV": float(np.mean(r)) if len(r) else float("nan"),
            "ref_range_eV": [float(r.min()), float(r.max())] if len(r) else None,
        }
    return out


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    """Mean and sample standard deviation over seeds (std = nan for a single seed)."""
    v = np.asarray(values, dtype=float)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
        "n_seeds": int(len(v)),
    }


def flatten(d: Dict, prefix: str = "") -> Dict[str, float]:
    """{'test': {'cation': {'E_mae': 1}}} -> {'test.cation.E_mae': 1} (numbers only)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out
