"""Quick timing of training steps, to choose model size and thread count before the
first full run (Project Brief, section 7: the timed first run sets the size for all models).

For every combination of --models x --max_L x --dtype x --threads it builds the model on the
real training statistics, runs 3 warm-up steps and then --steps timed training steps
(forward, forces, backward, optimiser), and extrapolates to one epoch and to --epochs.

Usage (WSL2, ~/mace-cs; about 10-20 minutes with the defaults):
    python scripts/time_models.py --threads 4 8 --max_L 0 1 --dtype float64 float32
Output: a table on screen and runs/timing.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: F401,E402

from models.data import (  # noqa: E402
    loader,
    make_offset,
    read_split,
    to_graphs,
    training_statistics,
    z_table_from,
)
from models.factory import KINDS, ModelConfig, build_model, count_parameters  # noqa: E402
from models.training import environment_record, loss_fn, peak_rss_mb  # noqa: E402


def time_steps(model, batches, n_warm=3):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, amsgrad=True)
    times = []
    for i, b in enumerate(batches):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(b, training=True, compute_force=True)
        loss, _, _ = loss_fn(out, b, 1.0, 10.0)
        loss.backward()
        opt.step()
        if i >= n_warm:
            times.append(time.perf_counter() - t0)
    return float(np.median(times)), float(np.mean(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--max_L", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--channels", nargs="+", type=int, default=[64])
    ap.add_argument("--dtype", nargs="+", default=["float64"], choices=["float32", "float64"])
    ap.add_argument("--threads", nargs="+", type=int, default=[8])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=40, help="for the projection only")
    ap.add_argument("--out", default="runs/timing.json")
    args = ap.parse_args()

    rows = []
    for dtype in args.dtype:
        torch.set_default_dtype(getattr(torch, dtype))
        train = read_split(args.data, "train")
        n_val = len(read_split(args.data, "val"))
        z_table = z_table_from(train)
        sample = [train[i] for i in np.random.default_rng(0).permutation(len(train))[:400]]
        for channels in args.channels:
            for L in args.max_L:
                cfg = ModelConfig(channels=channels, max_L=L)
                graphs = to_graphs(sample, z_table, cfg.r_max)
                stats = training_statistics(sample, z_table, graphs)
                it = iter(loader(graphs, args.batch_size, shuffle=True, seed=0))
                batches = [next(it).to_dict() for _ in range(args.steps + 3)]
                for threads in args.threads:
                    torch.set_num_threads(threads)
                    for kind in args.models:
                        torch.manual_seed(0)
                        offset, shift = make_offset(stats, kind, "molecule")
                        model = build_model(
                            kind,
                            cfg,
                            stats["z_list"],
                            offset,
                            stats["avg_num_neighbors"],
                            stats["force_rms"],
                            shift,
                        )
                        med, mean = time_steps(model, batches)
                        steps_epoch = int(np.ceil(len(train) / args.batch_size))
                        # validation pass ~ forward+forces only, roughly 1/3 of a train step
                        epoch_s = mean * steps_epoch + mean / 3 * n_val / args.batch_size
                        row = {
                            "model": kind,
                            "max_L": L,
                            "channels": channels,
                            "dtype": dtype,
                            "threads": threads,
                            "params": count_parameters(model),
                            "s_per_step_median": med,
                            "s_per_step_mean": mean,
                            "epoch_min": epoch_s / 60,
                            f"hours_for_{args.epochs}_epochs": epoch_s * args.epochs / 3600,
                        }
                        rows.append(row)
                        print(
                            f"{kind:8s} L={L} ch={channels} {dtype} thr={threads:2d}  "
                            f"params {row['params']:>8,}  {med:.3f} s/step  "
                            f"epoch {row['epoch_min']:.1f} min  "
                            f"{args.epochs} epochs {row[f'hours_for_{args.epochs}_epochs']:.1f} h",
                            flush=True,
                        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "rows": rows,
                "n_train": len(train),
                "peak_rss_mb": peak_rss_mb(),
                "environment": environment_record(args.threads[-1]),
            },
            indent=1,
        )
    )
    print(f"peak memory {peak_rss_mb():.0f} MB; written {args.out}")


if __name__ == "__main__":
    main()
