"""One training loop for all four models (same loss, optimiser, schedule and budget).

Why not `mace_run_train`? Models B and C are not available from MACE's command line, and
running A and Built-in through the CLI but B and C through a separate loop would make the
training procedure itself a difference between models. Here all four go through exactly
the same code. The settings mirror mace-torch's CLI defaults where possible (Adam with
AMSGrad, lr 0.01, ReduceLROnPlateau factor 0.8, EMA 0.99, gradient clip 10, batch 10), and
MACE's two-stage schedule ("Stage Two", formerly --swa): after 75% of the epochs the learning
rate drops to 1e-3 and the loss weights energies more than forces (MACE: 1000 vs 100; here
100 vs 10, the same 10:1 ratio). The final model is the best stage-two epoch on validation.

Loss per batch (same as MACE's "weighted" energy/forces loss):
    L = w_E * mean_over_structures( ((E_pred - E_ref) / N_atoms)^2 )
      + w_F * mean_over_force_components( (F_pred - F_ref)^2 )
"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .state import STATE_NAMES, state_index


def loss_fn(out, batch, w_energy: float, w_forces: float):
    n_atoms = (batch["ptr"][1:] - batch["ptr"][:-1]).to(out["energy"].dtype)
    e_term = (((out["energy"] - batch["energy"]) / n_atoms) ** 2).mean()
    f_term = ((out["forces"] - batch["forces"]) ** 2).mean()
    return w_energy * e_term + w_forces * f_term, e_term.detach(), f_term.detach()


def evaluate(model, data_loader) -> Dict:
    """Energy and force errors, overall and per state. Needs autograd for the forces."""
    rows = defaultdict(lambda: {"e_abs": [], "e_abs_pa": [], "f_abs": [], "f_sq": []})
    for batch in data_loader:
        b = batch.to_dict()
        out = model(b, training=False, compute_force=True)
        n_atoms = (b["ptr"][1:] - b["ptr"][:-1]).double()
        e_err = (out["energy"].detach() - b["energy"]).double()
        f_err = (out["forces"].detach() - b["forces"]).double()
        g_state = state_index(b["total_charge"], b["total_spin"])
        n_state = g_state[b["batch"]]
        for s in range(len(STATE_NAMES)):
            for key in (STATE_NAMES[s], "all"):
                gm = g_state == s
                nm = n_state == s
                if not gm.any():
                    continue
                rows[key]["e_abs"].append(e_err[gm].abs())
                rows[key]["e_abs_pa"].append((e_err[gm] / n_atoms[gm]).abs())
                rows[key]["f_abs"].append(f_err[nm].abs().flatten())
                rows[key]["f_sq"].append((f_err[nm] ** 2).flatten())
    result = {}
    for key, r in rows.items():
        cat = {k: torch.cat(v) for k, v in r.items()}
        result[key] = {
            "n": int(cat["e_abs"].numel()),
            "E_mae_meV": 1000 * float(cat["e_abs"].mean()),
            "E_mae_meV_per_atom": 1000 * float(cat["e_abs_pa"].mean()),
            "F_mae_meV_A": 1000 * float(cat["f_abs"].mean()),
            "F_rmse_meV_A": 1000 * float(cat["f_sq"].mean().sqrt()),
        }
    return result


def peak_rss_mb() -> float:
    """Peak resident memory of this process (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def environment_record(threads: int) -> Dict:
    import ase
    import e3nn
    import mace

    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / 2**30
    except ImportError:
        ram_gb = None
    cpu = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mace": getattr(mace, "__version__", "?"),
        "e3nn": e3nn.__version__,
        "ase": ase.__version__,
        "numpy": np.__version__,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "torch_threads": threads,
        "default_dtype": str(torch.get_default_dtype()),
    }


class Trainer:
    """Resumable training: everything needed to continue is saved after every epoch in
    <run_dir>/last.pt, so a laptop that sleeps or a killed process loses at most one epoch."""

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        run_dir: Path,
        *,
        lr=0.01,
        w_energy=1.0,
        w_forces=10.0,
        ema_decay=0.99,
        clip=10.0,
        lr_factor=0.8,
        patience=5,
        stage_two=None,
    ):
        self.model = model
        self.train_loader, self.val_loader = train_loader, val_loader
        self.run_dir = Path(run_dir)
        self.w_energy, self.w_forces, self.clip = w_energy, w_forces, clip
        self.opt = torch.optim.Adam(model.parameters(), lr=lr, amsgrad=True)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, factor=lr_factor, patience=patience
        )
        self.ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
        self.epoch = 0
        self.best_val = math.inf
        self.train_seconds = 0.0
        # Stage two (MACE's --swa recipe): from epoch `start`, lower the learning rate and
        # weight energies more than forces. None disables it.
        # stage_two = {"start": 30, "lr": 1e-3, "w_energy": 100.0, "w_forces": 10.0}
        self.stage_two = stage_two
        self.in_stage_two = False

    # ---- checkpointing
    def save(self, name: str):
        """Write to a temporary file, then rename: a crash or power loss during the write
        leaves the previous checkpoint intact instead of a half-written one."""
        tmp = self.run_dir / (name + ".tmp")
        torch.save(
            {
                "model": self.model.state_dict(),
                "ema": self.ema.state_dict(),
                "opt": self.opt.state_dict(),
                "sched": self.sched.state_dict(),
                "epoch": self.epoch,
                "best_val": self.best_val,
                "train_seconds": self.train_seconds,
                "in_stage_two": self.in_stage_two,
                "w_energy": self.w_energy,
                "w_forces": self.w_forces,
                "torch_rng": torch.get_rng_state(),
                "loader_rng": self.train_loader.generator.get_state()
                if getattr(self.train_loader, "generator", None) is not None
                else None,
            },
            tmp,
        )
        os.replace(tmp, self.run_dir / name)

    def try_resume(self) -> bool:
        path = self.run_dir / "last.pt"
        if not path.exists():
            return False
        ck = torch.load(path, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.epoch, self.best_val = ck["epoch"], ck["best_val"]
        self.train_seconds = ck["train_seconds"]
        self.in_stage_two = ck.get("in_stage_two", False)
        self.w_energy = ck.get("w_energy", self.w_energy)
        self.w_forces = ck.get("w_forces", self.w_forces)
        torch.set_rng_state(ck["torch_rng"])
        if ck["loader_rng"] is not None:
            self.train_loader.generator.set_state(ck["loader_rng"])
        return True

    # ---- one epoch
    def train_epoch(self) -> Dict:
        self.model.train()
        t0 = time.perf_counter()
        tot = e_tot = f_tot = 0.0
        n = 0
        for batch in self.train_loader:
            b = batch.to_dict()
            self.opt.zero_grad(set_to_none=True)
            out = self.model(b, training=True, compute_force=True)
            loss, e_term, f_term = loss_fn(out, b, self.w_energy, self.w_forces)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.opt.step()
            self.ema.update_parameters(self.model)
            tot += float(loss)
            e_tot += float(e_term)
            f_tot += float(f_term)
            n += 1
        dt = time.perf_counter() - t0
        self.train_seconds += dt
        return {"loss": tot / n, "E_mse_per_atom": e_tot / n, "F_mse": f_tot / n, "train_s": dt}

    def enter_stage_two(self, log=print):
        """Switch to stage two. The validation loss changes definition with the weights, so
        the best-model record restarts: the final model is the best stage-two epoch."""
        st = self.stage_two
        for group in self.opt.param_groups:
            group["lr"] = st["lr"]
        self.sched.best = math.inf  # fresh plateau tracking for the new loss
        self.sched.num_bad_epochs = 0
        self.w_energy, self.w_forces = st["w_energy"], st["w_forces"]
        self.best_val = math.inf
        self.in_stage_two = True
        log(
            f"stage two from epoch {self.epoch + 1}: lr {st['lr']}, "
            f"w_energy {st['w_energy']}, w_forces {st['w_forces']}"
        )

    def fit(self, max_epochs: int, max_hours: float | None = None, log=print):
        """Train until max_epochs (the shared budget) or the optional wall-time cap."""
        log_path = self.run_dir / "log.jsonl"
        while self.epoch < max_epochs:
            if max_hours is not None and self.train_seconds / 3600 >= max_hours:
                log(f"stopping: wall-time cap of {max_hours} h reached")
                break
            if (
                self.stage_two is not None
                and not self.in_stage_two
                and self.epoch >= self.stage_two["start"]
            ):
                self.enter_stage_two(log)
            tr = self.train_epoch()
            t0 = time.perf_counter()
            self.ema.module.eval()
            val = evaluate(self.ema.module, self.val_loader)
            val_loss = (
                self.w_energy * (val["all"]["E_mae_meV_per_atom"] / 1000) ** 2
                + self.w_forces * (val["all"]["F_rmse_meV_A"] / 1000) ** 2
            )
            self.sched.step(val_loss)
            self.epoch += 1
            row = {
                "epoch": self.epoch,
                "stage": 2 if self.in_stage_two else 1,
                **tr,
                "val_s": time.perf_counter() - t0,
                "lr": self.opt.param_groups[0]["lr"],
                "val_loss": val_loss,
                "val": val,
                "peak_rss_mb": peak_rss_mb(),
            }
            if val_loss < self.best_val:
                self.best_val = val_loss
                tmp = self.run_dir / "best_model.pt.tmp"
                torch.save(self.ema.module.state_dict(), tmp)
                os.replace(tmp, self.run_dir / "best_model.pt")
                row["best"] = True
            self.save("last.pt")
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            v = val["all"]
            log(
                f"epoch {self.epoch:3d}  loss {tr['loss']:.4f}  "
                f"val E {v['E_mae_meV_per_atom']:.2f} meV/atom  "
                f"F {v['F_mae_meV_A']:.1f} meV/A  lr {row['lr']:.2e}  "
                f"{tr['train_s']:.0f}+{row['val_s']:.0f} s{'  *' if row.get('best') else ''}"
            )
