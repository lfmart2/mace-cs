"""Train one model of the ablation (A, builtin, B or C) with one seed.

Usage (WSL2, from ~/mace-cs):
    python scripts/train.py --model C --seed 0 --epochs 40 --max_L 1 --channels 64 \
        --threads 8 --run_dir runs/C_s0

The same command, re-run, resumes from <run_dir>/last.pt. All settings, the training-set
statistics, package versions, CPU, RAM, timings and parameter count go to
<run_dir>/config.json and <run_dir>/results.json. Every model must be trained with the same
--epochs, --batch_size, --dtype, size flags and data (Project Brief, section 3).
"""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: F401,E402  (before e3nn.o3)

from models.data import (  # noqa: E402
    loader,
    make_offset,
    read_split,
    to_graphs,
    training_statistics,
    z_table_from,
)
from models.factory import KINDS, ModelConfig, build_model, count_parameters  # noqa: E402
from models.training import Trainer, environment_record, evaluate, peak_rss_mb  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    return x.tolist() if isinstance(x, np.ndarray) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", choices=KINDS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--run_dir", default=None, help="default runs/<model>_L<L>_c<ch>_s<seed>")
    ap.add_argument("--epochs", type=int, default=40, help="shared training budget")
    ap.add_argument(
        "--max_hours",
        type=float,
        default=None,
        help="safety cap on training time (the run stops early and says so)",
    )
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--max_L", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--w_energy", type=float, default=1.0)
    ap.add_argument("--w_forces", type=float, default=10.0)
    ap.add_argument(
        "--offset",
        choices=["molecule", "element"],
        default="molecule",
        help="form of the fixed state offset for builtin/B/C (models/state.py)",
    )
    ap.add_argument(
        "--stage_two_start",
        type=int,
        default=30,
        help="epoch after which stage two starts (MACE --swa recipe); -1 disables",
    )
    ap.add_argument("--stage_two_lr", type=float, default=1e-3)
    ap.add_argument("--stage_two_w_energy", type=float, default=100.0)
    ap.add_argument("--stage_two_w_forces", type=float, default=10.0)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N training structures")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = ModelConfig(channels=args.channels, max_L=args.max_L)
    run_dir = Path(args.run_dir or f"runs/{args.model}_L{args.max_L}_c{args.channels}_s{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    atoms = {s: read_split(args.data, s) for s in ("train", "val", "test", "heldout_scaffold")}
    if args.limit:
        atoms["train"] = atoms["train"][: args.limit]
    z_table = z_table_from(atoms["train"])
    graphs = {s: to_graphs(a, z_table, cfg.r_max) for s, a in atoms.items()}
    stats = training_statistics(atoms["train"], z_table, graphs["train"])
    print(
        f"data loaded in {time.perf_counter() - t0:.0f} s: "
        + ", ".join(f"{s} {len(g)}" for s, g in graphs.items())
    )

    offset, shift = make_offset(stats, args.model, args.offset)
    print(
        f"energy offset ({'blind' if args.model == 'A' else args.offset}): "
        f"state constants {offset.state_constant.tolist()} eV, train residual MAE "
        f"{stats['offset_residual_mae_eV']['blind' if args.model == 'A' else args.offset]:.2f} eV"
    )
    model = build_model(
        args.model,
        cfg,
        stats["z_list"],
        offset,
        avg_num_neighbors=stats["avg_num_neighbors"],
        scale=stats["force_rms"],
        shift=shift,
    )
    n_params = count_parameters(model)
    print(f"model {args.model}: {n_params:,} trainable parameters")

    config = {
        "args": vars(args),
        "model_config": asdict(cfg),
        "n_params": n_params,
        "stats": jsonable(stats),
        "split_sha256": {s: sha256(Path(args.data) / "splits" / f"{s}.extxyz") for s in atoms},
        "environment": environment_record(args.threads),
    }
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        # Resuming: the budget (--epochs, --max_hours) and --threads may change, nothing else.
        old = json.loads(cfg_path.read_text())
        free = {"epochs", "max_hours", "threads"}
        changed = [
            k for k in config["args"] if k not in free and old["args"].get(k) != config["args"][k]
        ]
        if changed or old["split_sha256"] != config["split_sha256"]:
            sys.exit(
                f"{cfg_path} exists with different settings ({changed}) or data; "
                "use a new --run_dir"
            )
    cfg_path.write_text(json.dumps(config, indent=1))

    train_loader = loader(graphs["train"], args.batch_size, shuffle=True, seed=args.seed)
    eval_loaders = {s: loader(g, 50, shuffle=False) for s, g in graphs.items() if s != "train"}
    stage_two = (
        None
        if args.stage_two_start < 0
        else {
            "start": args.stage_two_start,
            "lr": args.stage_two_lr,
            "w_energy": args.stage_two_w_energy,
            "w_forces": args.stage_two_w_forces,
        }
    )
    trainer = Trainer(
        model,
        train_loader,
        eval_loaders["val"],
        run_dir,
        lr=args.lr,
        w_energy=args.w_energy,
        w_forces=args.w_forces,
        stage_two=stage_two,
    )
    if trainer.try_resume():
        print(f"resumed from {run_dir / 'last.pt'} at epoch {trainer.epoch}")
    trainer.fit(args.epochs, args.max_hours)

    # Final evaluation with the best (lowest validation loss) EMA weights.
    model.load_state_dict(torch.load(run_dir / "best_model.pt", weights_only=False))
    model.eval()
    t1 = time.perf_counter()
    results = {s: evaluate(model, l) for s, l in eval_loaders.items()}  # noqa: E741 (deferred: training under way)
    results_all = {
        "model": args.model,
        "seed": args.seed,
        "n_params": n_params,
        "epochs_done": trainer.epoch,
        "train_hours": trainer.train_seconds / 3600,
        "eval_s": time.perf_counter() - t1,
        "peak_rss_mb": peak_rss_mb(),
        "metrics": results,
    }
    (run_dir / "results.json").write_text(json.dumps(results_all, indent=1))
    for s, r in results.items():
        line = "  ".join(
            f"{st} E {m['E_mae_meV_per_atom']:.2f} meV/at F {m['F_mae_meV_A']:.0f}"
            for st, m in r.items()
            if st != "all"
        )
        print(f"{s:16s} {line}")
    print(
        f"done: {trainer.epoch} epochs, {trainer.train_seconds / 3600:.2f} h training, "
        f"peak memory {peak_rss_mb():.0f} MB -> {run_dir / 'results.json'}"
    )


if __name__ == "__main__":
    main()
