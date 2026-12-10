"""Evaluate every finished run and summarise the ablation (Project Brief, section 5).

For each finished run (runs/<model>_L1_s<seed>/results.json exists), the best model is
rebuilt from its run directory and evaluated on the test molecules and the held-out
scaffold:
  * energy and force errors per state;
  * vertical IE and singlet-triplet gap errors at identical geometries (vs GFN2-xTB);
then results are averaged over seeds (mean +- sample std) together with the parameter
count, training time and peak memory of each model.

Usage (WSL2, ~/mace-cs; safe to run while the queue trains, it uses 2 threads):
    python scripts/evaluate.py                       # all finished runs
    python scripts/evaluate.py --runs runs/pilot_C_L1_s0   # one specific run
Outputs: results/eval/<run>.json (one per run), results/summary.json, results/summary.md
Runs already evaluated are reused unless --force.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: F401,E402

from models.data import read_split, z_table_from  # noqa: E402
from models.evaluation import (  # noqa: E402
    derived_quantities,
    flatten,
    mean_std,
    per_state_errors,
    predict,
)
from models.factory import KINDS  # noqa: E402
from models.io import load_run  # noqa: E402

ORDER = ["A", "builtin", "B", "C"]
LABEL = {"A": "A (no state)", "builtin": "Built-in (MACE)", "B": "B (one-hot)", "C": "C (FiLM)"}


def evaluate_run(run_dir: Path, data_dir: str, splits, cache, z_cache):
    model, cfg = load_run(run_dir)
    r_max = cfg["model_config"]["r_max"]
    res = json.loads((run_dir / "results.json").read_text())
    out = {
        "run": run_dir.name,
        "model": cfg["args"]["model"],
        "seed": cfg["args"]["seed"],
        "n_params": cfg["n_params"],
        "train_hours": res["train_hours"],
        "epochs_done": res["epochs_done"],
        "peak_rss_mb": res["peak_rss_mb"],
        "split_sha256": cfg["split_sha256"],
        "splits": {},
    }
    for split in splits:
        if split not in cache:
            cache[split] = read_split(data_dir, split)
        atoms = cache[split]
        t0 = time.perf_counter()
        e, f = predict(model, atoms, z_cache, r_max)
        out["splits"][split] = {
            "per_state": per_state_errors(atoms, e, f),
            "derived": derived_quantities(atoms, e),
            "eval_s": time.perf_counter() - t0,
        }
    return out


def fmt(ms, digits=1):
    if ms["n_seeds"] > 1:
        return f"{ms['mean']:.{digits}f} ± {ms['std']:.{digits}f}"
    return f"{ms['mean']:.{digits}f}"


def summarise(evals, splits):
    by_model = defaultdict(list)
    for ev in evals:
        by_model[ev["model"]].append(ev)
    summary = {}
    for model, runs in by_model.items():
        flat = [flatten(r) for r in runs]
        keys = set.intersection(*(set(f) for f in flat))
        summary[model] = {
            "seeds": sorted(r["seed"] for r in runs),
            **{k: mean_std([f[k] for f in flat]) for k in sorted(keys) if k != "seed"},
        }
    models = [m for m in ORDER if m in summary]

    lines = [
        "# Ablation summary",
        "",
        "GFN2-xTB reference labels. Mean ± sample std over seeds (n shown). Errors are "
        "model vs xTB; IE values are raw GFN2 (about 4.8 eV above experiment) and are "
        "never compared with experiment here.",
        "",
        "## Cost",
        "",
        "| Model | Seeds | Parameters | Training h | Peak memory MB |",
        "|---|---|---|---|---|",
    ]
    for m in models:
        s = summary[m]
        lines.append(
            f"| {LABEL[m]} | {len(s['seeds'])} | {int(s['n_params']['mean']):,} | "
            f"{fmt(s['train_hours'])} | {fmt(s['peak_rss_mb'], 0)} |"
        )
    for split in splits:
        lines += [
            "",
            f"## {split}: energy MAE (meV/atom) / force MAE (meV/Å) per state",
            "",
            "| Model | singlet E | cation E | triplet E | singlet F | cation F | triplet F |",
            "|---|---|---|---|---|---|---|",
        ]
        for m in models:
            s = summary[m]
            p = f"splits.{split}.per_state"
            cells = [
                fmt(s[f"{p}.{st}.E_mae_meV_per_atom"], 2) for st in ("singlet", "cation", "triplet")
            ]
            cells += [fmt(s[f"{p}.{st}.F_mae_meV_A"]) for st in ("singlet", "cation", "triplet")]
            lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        lines += [
            "",
            f"## {split}: same-geometry gaps, MAE vs xTB (meV)",
            "",
            "| Model | vertical IE | S–T gap | geometries |",
            "|---|---|---|---|",
        ]
        for m in models:
            s = summary[m]
            p = f"splits.{split}.derived"
            lines.append(
                f"| {LABEL[m]} | {fmt(s[f'{p}.IE.mae_meV'], 0)} | "
                f"{fmt(s[f'{p}.dEST.mae_meV'], 0)} | {int(s[f'{p}.n_geometries']['mean'])} |"
            )
    return summary, "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="run directories (default: runs/{A,builtin,B,C}_L1_s*, pilot excluded)",
    )
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", nargs="+", default=["test", "heldout_scaffold"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="re-evaluate runs already done")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.runs is None:
        run_dirs = sorted(p for k in KINDS for p in Path("runs").glob(f"{k}_L1_s*") if p.is_dir())
    else:
        run_dirs = [Path(r) for r in args.runs]
    out_dir = Path(args.out)
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)

    cache, evals = {}, []
    z_table = None
    for run_dir in run_dirs:
        if not (run_dir / "results.json").exists():
            print(f"skip {run_dir}: not finished")
            continue
        path = out_dir / "eval" / f"{run_dir.name}.json"
        if path.exists() and not args.force:
            evals.append(json.loads(path.read_text()))
            print(f"reuse {path}")
            continue
        if z_table is None:
            z_table = z_table_from(read_split(args.data, "train"))
        t0 = time.perf_counter()
        ev = evaluate_run(run_dir, args.data, args.splits, cache, z_table)
        path.write_text(json.dumps(ev, indent=1))
        evals.append(ev)
        print(f"evaluated {run_dir} in {time.perf_counter() - t0:.0f} s -> {path}")

    if not evals:
        sys.exit("no finished runs to summarise")
    if len({json.dumps(e["split_sha256"], sort_keys=True) for e in evals}) > 1:
        print("WARNING: runs were trained on different data files (split hashes differ)")
    summary, md = summarise(evals, args.splits)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
