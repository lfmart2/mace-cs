"""Sample and label every molecule in data/molecules.json, then merge into split files.

Usage (repo root, env mace-cs):
    python scripts/build_dataset.py --data data --workers 3 --threads 3     # sample + label
    python scripts/build_dataset.py --data data --merge                       # merge only

Stage 1 writes one file per molecule, data/labels/<mol_id>.extxyz, plus
data/labels/<mol_id>.quarantine.jsonl. It is resumable: a molecule whose files already exist
is skipped, so the run can be stopped (Ctrl+C, laptop asleep) and started again.
Stage 2 (--merge, also run automatically at the end of stage 1) writes
    data/splits/{train,val,test,heldout_scaffold}.extxyz
    (exact duplicate structures, same hash, are removed and listed in the manifest)
    data/quarantine.jsonl      every failure, with molecule, stage, state and reason
    data/manifest.json         counts, file SHA-256 hashes, versions, recipe, wall time
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def label_one(args):
    """Worker: sample and label one molecule, write its two files, return a summary."""
    mol, label_dir, seed = args
    from ase.io import write

    from dataset.sampling import sample_and_label

    t0 = time.perf_counter()
    out = sample_and_label(mol["smiles"], mol["mol_id"], seed=seed)
    for at in out.labelled:
        at.info["split"] = mol["split"]
    tmp = label_dir / f"{mol['mol_id']}.extxyz.tmp"
    write(tmp, out.labelled, format="extxyz")
    with open(label_dir / f"{mol['mol_id']}.quarantine.jsonl", "w") as fh:
        for q in out.quarantined:
            fh.write(json.dumps(q) + "\n")
    tmp.rename(label_dir / f"{mol['mol_id']}.extxyz")  # written last: marks "done"
    return mol["mol_id"], len(out.labelled), len(out.quarantined), time.perf_counter() - t0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(data: Path, molecules: list[dict], wall_s: float | None) -> None:
    from ase.io import read, write

    from dataset.sampling import RECIPE
    from dataset.xtb_pipeline import XTB_SETTINGS

    label_dir, split_dir = data / "labels", data / "splits"
    split_dir.mkdir(exist_ok=True)
    by_split, quarantined, missing = {}, [], []
    seen_hashes, duplicates = set(), []
    for mol in molecules:
        f = label_dir / f"{mol['mol_id']}.extxyz"
        if not f.exists():
            missing.append(mol["mol_id"])
            continue
        frames = read(f, index=":") if f.stat().st_size else []
        # Rigid molecules give the same MMFF conformer twice. Exact duplicates (same hash)
        # are removed here, keeping the first, and listed in the manifest.
        kept = []
        for at in frames:
            if at.info["hash"] in seen_hashes:
                duplicates.append(
                    {
                        "mol_id": mol["mol_id"],
                        "geom_id": int(at.info["geom_id"]),
                        "state": at.info["state"],
                        "source": at.info["source"],
                        "hash": at.info["hash"],
                    }
                )
            else:
                seen_hashes.add(at.info["hash"])
                kept.append(at)
        frames = kept
        by_split.setdefault(mol["split"], []).extend(frames)
        q = label_dir / f"{mol['mol_id']}.quarantine.jsonl"
        quarantined += [json.loads(line) for line in q.read_text().splitlines() if line]
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_molecules": len(molecules),
        "missing_molecules": missing,
        "n_quarantined": len(quarantined),
        "n_duplicates_removed": len(duplicates),
        "duplicates_removed": duplicates,
        "splits": {},
        "molecules_json_sha256": sha256(data / "molecules.json"),
        "xtb_settings": XTB_SETTINGS,
        "recipe": RECIPE,
        "versions": {p: version(p) for p in ("tblite", "ase", "rdkit", "numpy")},
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
        },
        "stage1_wall_s": wall_s,
    }
    for split, frames in by_split.items():
        path = split_dir / f"{split}.extxyz"
        write(path, frames, format="extxyz")
        states = {}
        for at in frames:
            states[at.info["state"]] = states.get(at.info["state"], 0) + 1
        manifest["splits"][split] = {
            "n_structures": len(frames),
            "per_state": states,
            "n_molecules": len({a.info["mol_id"] for a in frames}),
            "sha256": sha256(path),
        }
    with open(data / "quarantine.jsonl", "w") as fh:
        for q in quarantined:
            fh.write(json.dumps(q) + "\n")
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in ("splits", "n_quarantined", "n_duplicates_removed", "missing_molecules")
            },
            indent=1,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3, help="OpenMP threads per worker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N molecules")
    ap.add_argument("--merge", action="store_true", help="skip stage 1, only merge")
    args = ap.parse_args()

    data = Path(args.data)
    molecules = json.loads((data / "molecules.json").read_text())["molecules"]
    if args.limit:
        molecules = molecules[: args.limit]
    wall = None
    if not args.merge:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)  # inherited by the workers
        label_dir = data / "labels"
        label_dir.mkdir(parents=True, exist_ok=True)
        todo = [m for m in molecules if not (label_dir / f"{m['mol_id']}.extxyz").exists()]
        print(
            f"{len(molecules) - len(todo)} done already, {len(todo)} to run, "
            f"{args.workers} workers x {args.threads} threads"
        )
        t0 = time.perf_counter()
        jobs = [(m, label_dir, args.seed) for m in todo]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(label_one, j) for j in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                mol_id, n_ok, n_q, dt = fut.result()
                print(
                    f"[{i}/{len(todo)}] {mol_id}: {n_ok} labelled, {n_q} quarantined, {dt:.0f} s",
                    flush=True,
                )
        wall = time.perf_counter() - t0
    merge(data, molecules, wall)


if __name__ == "__main__":
    main()
