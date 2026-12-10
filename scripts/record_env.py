"""Record package versions, CPU, RAM and OS for the run log.

Usage:  python record_env.py [--out env_record.json]

Writes a JSON file and prints it. Commit the JSON next to each set of results
so every number can be tied to the software and hardware that produced it.
"""

import argparse
import datetime as dt
import importlib
import json
import os
import platform
import subprocess
from importlib import metadata

# distribution name -> import name (used as a fallback when conda packages
# do not register pip metadata)
PACKAGES = {
    "torch": "torch",
    "mace-torch": "mace",
    "e3nn": "e3nn",
    "ase": "ase",
    "rdkit": "rdkit",
    "tblite": "tblite",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "h5py": "h5py",
    "matscipy": "matscipy",
    "torch-ema": "torch_ema",
    "pytest": "pytest",
}


def pkg_versions():
    """Installed version of each package, or None if it is not installed."""
    out = {}
    for dist, module in PACKAGES.items():
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            try:
                out[dist] = getattr(
                    importlib.import_module(module), "__version__", "installed, version unknown"
                )
            except ImportError:
                out[dist] = None
    return out


def cpu_info():
    """CPU model and core counts from /proc/cpuinfo (Linux/WSL2)."""
    info = {"logical_cores": os.cpu_count(), "model": platform.processor() or None}
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        models = [
            line.split(":", 1)[1].strip()
            for line in text.splitlines()
            if line.startswith("model name")
        ]
        if models:
            info["model"] = models[0]
        flags = next((line for line in text.splitlines() if line.startswith("flags")), "")
        info["avx2"] = " avx2" in flags
        info["avx512f"] = " avx512f" in flags
    except OSError:
        pass
    return info


def ram_gb():
    """Total RAM visible to this OS. Under WSL2 this is the VM limit, not the host's."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024**2, 2)
    except OSError:
        return None


def torch_info():
    try:
        import torch
    except ImportError:
        return None
    return {
        "cuda_available": torch.cuda.is_available(),  # should be False here
        "num_threads": torch.get_num_threads(),
        "default_dtype": str(torch.get_default_dtype()),
        "mkldnn": torch.backends.mkldnn.is_available(),
    }


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="env_record.json")
    args = ap.parse_args()
    rel = platform.release()
    record = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "is_wsl": "microsoft" in rel.lower() or "wsl" in rel.lower(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "cpu": cpu_info(),
        "ram_gb": ram_gb(),
        "torch": torch_info(),
        "packages": pkg_versions(),
        "git_commit": git_commit(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    with open(args.out, "w") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
