"""Build the fixed molecule list and splits (Project Brief section 4, items 1 and 5).

Usage (repo root, env mace-cs):   python scripts/build_molecule_list.py --out data
Writes data/molecules.json: every molecule with its id, SMILES, core, substituents and split,
plus the rejected candidates with reasons and a SHA-256 hash of each split's SMILES list.
Run once; afterwards every model reads this file and the splits never change.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.fragments import (HELDOUT_CORES, SUBSTITUENTS, TRAIN_CORES,  # noqa: E402
                               enumerate_family, list_hash, passes_filters, select,
                               split_by_molecule)

N_TRAIN_FAMILY = 180   # -> 144 train / 18 val / 18 test
N_HELDOUT = 20         # new scaffold, never trained on
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    rejected = []

    def keep(cands):
        ok = []
        for d in cands:
            good, why = passes_filters(d["smiles"])
            (ok.append(d) if good else rejected.append({**d, "reason": why}))
        return ok

    family = keep(enumerate_family(TRAIN_CORES, SUBSTITUENTS))
    heldout = keep(enumerate_family(HELDOUT_CORES, SUBSTITUENTS, all_pairs=True))

    splits = split_by_molecule(select(family, N_TRAIN_FAMILY, SEED), seed=SEED)
    splits["heldout_scaffold"] = select(heldout, N_HELDOUT, SEED)

    molecules = []
    for split, items in splits.items():
        for i, d in enumerate(items):
            molecules.append({"mol_id": f"{split}_{i:03d}", "split": split, **d})

    record = {
        "seed": SEED,
        "n_candidates": {"family": len(family), "heldout": len(heldout)},
        "split_hashes": {k: list_hash([d["smiles"] for d in v]) for k, v in splits.items()},
        "molecules": molecules,
        "rejected": rejected,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "molecules.json").write_text(json.dumps(record, indent=1))

    print({k: len(v) for k, v in splits.items()}, "rejected:", len(rejected))
    print("cores in train:", dict(Counter(d["core"] for d in splits["train"])))
    print("split hashes:", {k: v[:12] for k, v in record["split_hashes"].items()})


if __name__ == "__main__":
    main()
