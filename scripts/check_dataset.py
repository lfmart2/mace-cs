"""Sanity checks on the finished dataset before any model sees it.

Usage:  python scripts/check_dataset.py --data data
Checks (prints PASS/WARN per item, and the numbers behind it):
  1. Every geometry has exactly three labels (singlet, cation, triplet) at identical coordinates.
  2. No duplicate structure hashes.
  3. No atoms closer than 0.75 A (a sign of a broken geometry).
  4. Force outliers: count of structures with any |F| > 20 eV/A.
  5. Vertical gaps at the same geometry: raw GFN2 IE (cation - singlet) and T1 - S0,
     overall and at the singlet minima. IE should be positive (~10-14 eV raw, about
     4.8 eV above experiment); T1 - S0 at singlet minima should be positive.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    frames = []
    for f in sorted(Path(args.data, "splits").glob("*.extxyz")):
        frames += read(f, index=":")
    print(f"{len(frames)} structures")

    groups = defaultdict(dict)
    for at in frames:
        groups[(at.info["mol_id"], at.info["geom_id"])][at.info["state"]] = at

    bad = [
        k
        for k, g in groups.items()
        if set(g) != {"singlet", "cation", "triplet"}
        or not all(np.allclose(a.positions, g["singlet"].positions) for a in g.values())
    ]
    print(
        ("PASS" if not bad else "WARN"),
        f"1. geometries with 3 matching labels: {len(groups) - len(bad)}/{len(groups)}",
        bad[:5],
    )

    hashes = [at.info["hash"] for at in frames]
    print(
        ("PASS" if len(set(hashes)) == len(hashes) else "WARN"),
        f"2. duplicate hashes: {len(hashes) - len(set(hashes))}",
    )

    dmin = np.array([at.get_all_distances()[np.triu_indices(len(at), 1)].min() for at in frames])
    print(
        ("PASS" if dmin.min() > 0.75 else "WARN"),
        f"3. shortest interatomic distance: {dmin.min():.3f} A",
    )

    fmax = np.array([np.linalg.norm(at.arrays["REF_forces"], axis=1).max() for at in frames])
    n_out = int((fmax > 20).sum())
    print(
        ("PASS" if n_out == 0 else "WARN"),
        f"4. max|F| median {np.median(fmax):.2f}, "
        f"99th pct {np.percentile(fmax, 99):.2f}, max {fmax.max():.2f} eV/A; "
        f"{n_out} structures above 20 eV/A",
    )

    ie, st, st_min = [], [], []
    for g in groups.values():
        if len(g) < 3:
            continue
        e = {s: a.info["REF_energy"] for s, a in g.items()}
        ie.append(e["cation"] - e["singlet"])
        st.append(e["triplet"] - e["singlet"])
        s0 = g["singlet"]
        if s0.info["source"] == "min" and s0.info["source_state"] == "singlet":
            st_min.append(e["triplet"] - e["singlet"])
    ie, st, st_min = map(np.array, (ie, st, st_min))
    ok = ie.min() > 0 and st_min.min() > 0
    print(
        ("PASS" if ok else "WARN"),
        f"5. raw IE {ie.min():.2f}..{ie.max():.2f} eV "
        f"(mean {ie.mean():.2f}); T1-S0 all geometries {st.min():.2f}..{st.max():.2f} eV; "
        f"T1-S0 at singlet minima {st_min.min():.2f}..{st_min.max():.2f} eV",
    )


if __name__ == "__main__":
    main()
