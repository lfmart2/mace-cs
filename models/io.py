"""Rebuild a trained model from its run directory (config.json + best_model.pt).

Everything needed is in config.json, written by scripts/train.py: the model kind and size,
the element list, the frozen energy offset and the ScaleShift constants. Nothing is
re-fitted, so the rebuilt model is exactly the one that was trained.
"""

from __future__ import annotations

import json
from pathlib import Path

import mace  # noqa: F401  (before e3nn.o3)
import numpy as np
import torch

from .factory import ModelConfig, build_model
from .state import StateOffset


def load_run(run_dir: str | Path, dtype: str | None = None, weights: str = "best_model.pt"):
    """Return (model, config dict). dtype=None keeps the training dtype; "float64" converts
    the trained weights to double precision (used for the NVE tests)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    args, stats = cfg["args"], cfg["stats"]
    train_dtype = getattr(torch, args["dtype"])
    torch.set_default_dtype(train_dtype)

    mode = "blind" if args["model"] == "A" else args.get("offset", "molecule")
    off = stats["offsets"][mode]
    offset = StateOffset(np.array(off["element_table"]), off["state_constant"])
    model = build_model(
        args["model"],
        ModelConfig(**cfg["model_config"]),
        stats["z_list"],
        offset,
        avg_num_neighbors=stats["avg_num_neighbors"],
        scale=stats["force_rms"],
        shift=stats["shift"][mode],
    )
    state = torch.load(run_dir / weights, map_location="cpu", weights_only=False)
    if "model" in state and isinstance(state["model"], dict):  # last.pt layout
        state = state["model"]
    model.load_state_dict(state)
    if dtype is not None and getattr(torch, dtype) != train_dtype:
        torch.set_default_dtype(getattr(torch, dtype))
        model = model.to(getattr(torch, dtype))
    model.eval()
    return model, cfg
