# Setup log: computational environment

Running record of how the environment was built, written as it happens.
Intended for `docs/setup_log.md` in the public repo and the Methods section of the report.
Times are America/Chicago. Machine-generated details (exact versions) go in
`env_record.json`, which `record_env.py` writes; this log records decisions and commands.

## 2026-11-29: Hardware and operating system (Step 1)

| Item | Value | Source |
|---|---|---|
| Host | Windows laptop, WSL2 | `wsl -l -v` |
| Kernel | 6.18.58.1-microsoft-standard-WSL2 | `uname -r` |
| CPU | 12th Gen Intel Core i5-1235U, 12 logical CPUs (2 performance cores with Hyper-Threading + 8 efficiency cores) | `lscpu` |
| RAM visible to WSL2 | 7.6 GiB (+ 2.0 GiB swap); WSL default, about half of host RAM | `free -h` |
| GPU | none used (CPU-only by design) | — |

Note for the report: the i5-1235U is a 15 W mobile processor with heterogeneous cores and
power-limited sustained clocks. Training times reported in this project should be read
with that in mind, and the thread count is set explicitly rather than left at the default.

## 2026-11-29: WSL2 storage relocation (Step 2a)

Problem: the internal drive (C:) has little free space; the WSL2 virtual disk
(`ext4.vhdx`) lives on C: by default and grows with use. The `~955 GB` reported by `df`
is the virtual disk's maximum size, not real free space.

Rejected option: keeping project files on the Windows drive through `/mnt/d/...`. Access
across the Windows/Linux boundary (9P) is several times slower for Python imports and data
loading.

Adopted: move the whole Ubuntu distribution to the external drive D:, so the Linux home
directory is native ext4 but physically on D: (PowerShell):

```
wsl --shutdown
mkdir D:\WSL
wsl --manage Ubuntu --move D:\WSL\Ubuntu
```

Linux paths are unchanged (`/home/lfmart2`). Consequence: drive D: must be connected
whenever WSL is used. Estimated total footprint for the project: 6 to 8 GB.

## 2026-11-29: Miniforge (Step 2b)

```
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
~/miniforge3/bin/conda init bash
```

Result: conda 26.9.4, mamba 2.9.0, Python at `/home/lfmart2/miniforge3/bin/python`.
Only the conda-forge channel is used. The Windows-side conda installation is separate and
not used.

## 2026-11-29: Project environment `mace-cs` (Step 3)

Project directory: `~/mace-cs`. Conda packages come from `environment.yml`
(python 3.11, numpy, scipy, pandas, matplotlib, h5py, ase, rdkit, tblite-python, pytest,
psutil).

```
mamba env create -f environment.yml
conda activate mace-cs
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mace-torch==0.3.17
```

Design decision: PyTorch is installed in its own pip command from the PyTorch CPU index,
which guarantees the CPU-only build (~200 MB) instead of the CUDA build from PyPI (several
GB including NVIDIA libraries). mace-torch 0.3.17 then accepts the installed torch
(requires torch>=2.5) and pins e3nn==0.4.4.

Why mace-torch 0.3.17: latest release on 2026-11-29. The built-in charge/spin embedding
used as baseline B exists from 0.3.14 onward (see `builtin_charge_spin_notes.md`).

Result (import check, 2026-11-29 12:13): torch 2.15.0+cpu, CUDA available = False,
e3nn 0.4.4, mace-torch 0.3.17; torch, e3nn, mace, ase, rdkit and tblite all import.
PyTorch's default intra-op thread count on this machine is 6.
(`ERROR: Pipe to stdout was broken` from `pip show ... | head -2` is harmless: `head`
closes the pipe after two lines.)

## 2026-11-29: Environment record and lock files (Step 4)

```
python record_env.py                                   # -> env_record.json
conda env export --no-builds > environment.lock.yml    # conda packages, exact versions
pip freeze > pip.lock.txt                              # pip packages, exact versions
conda clean -a -y                                      # freed ~110 MB of installers
```

`env_record.json` (2026-11-29 18:27 UTC):

| Item | Value |
|---|---|
| Python | 3.11.18 (glibc 2.43, WSL2 confirmed) |
| CPU | i5-1235U, 12 logical, AVX2 yes, AVX-512 no |
| RAM | 7.61 GiB |
| PyTorch | 2.15.0+cpu, CUDA off, MKLDNN on, 6 threads by default, default dtype float32 |
| mace-torch / e3nn | 0.3.17 / 0.4.4 |
| ASE / RDKit / tblite | 3.30.0 / 2026.9.3 / 0.8.0 |
| NumPy / SciPy / pandas / h5py | 2.4.6 / 1.17.1 / 3.1.1 / 3.16.0 |
| matscipy / torch-ema / pytest | 1.3.1 / 0.3 / 9.2.0 |

Notes:
- `conda env export` warns that 27 packages came from pip (torch, mace-torch, e3nn and their
  dependencies). This is expected; `pip.lock.txt` is the record for those.
- To rebuild exactly: `mamba env create -f environment.lock.yml`, then
  `pip install -r pip.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu`
  (the `+cpu` torch wheel is only on the PyTorch index).
- PyTorch's default dtype is float32; MACE's trainer sets its own (`--default_dtype`,
  float64 by default). All compared models will use the same dtype, stated in the report.
- Thread count: to be benchmarked (4 / 6 / 10) on a short training run before the ablation.

## 2026-11-29: Known incompatibility: e3nn 0.4.4 with PyTorch >= 2.6 (Step 6)

Symptom: `from e3nn import o3` raises `_pickle.UnpicklingError: Weights only load failed ...
Unsupported global: GLOBAL slice` (from `e3nn/o3/_wigner.py` line 10, `torch.load` of the
packaged `constants.pt`).

Cause: since PyTorch 2.6, `torch.load` defaults to `weights_only=True`; e3nn 0.4.4 (pinned by
mace-torch) predates this. mace-torch works around it by setting
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` when `mace` is imported (`mace/__init__.py` line 5).

Rule for all project code: import `mace` before `e3nn.o3`, or set
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` explicitly. The file being loaded is a constants file
shipped inside the e3nn package, not a downloaded checkpoint, so the relaxed load is acceptable.

## 2026-11-29: Independent check of the built-in charge/spin embedding (Step 6)

`python check_builtin_embedding.py` (tiny untrained ScaleShiftMACE, float64,
2 interactions, 16x0e+16x1o, H/C/N/O; specs: total_charge categorical offset 1,
total_spin = multiplicity categorical; formamide-like test molecule). All five checks pass:

1. `joint_embedding` exists only when `embedding_specs` is given.
2. Energy depends on the state: (0,1) −0.6109, (+1,2) −0.8102, (0,3) −0.8670 eV
   (untrained random weights: only the fact that they differ is meaningful).
3. Energy invariant under a random rotation for all three states (|ΔE| < 1e-8 eV).
4. Analytic force equals central finite difference (h = 1e-5 Å) for one coordinate:
   0.09844146 vs 0.09844146.
5. Every `joint_embedding` parameter receives a non-zero gradient, i.e. it is trained
   from scratch with the rest of the model.

Limits: check 4 tests a single force component; checks run on an untrained model.

Harmless warnings printed during the run (not errors): the expected
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` notice from e3nn; repeated `torch.jit.script is
deprecated` FutureWarnings and TorchScript annotation UserWarnings from e3nn/MACE code
compiled at model construction; "cuequivariance ... not available" (GPU-only acceleration
library, irrelevant on CPU).

## 2026-11-30: Git and GitHub (Step 7)

- `sudo apt install git gh`; `gh auth login` (GitHub.com, HTTPS, browser device code).
- Commit identity: GitHub noreply address (public repo), set with
  `git config --global user.email "$(gh api user --jq '"\(.id)+\(.login)@users.noreply.github.com"')"`.
- Repository layout: `env/` (environment.yml, lock files, env_record.json), `scripts/`
  (record_env.py), `checks/` (check_builtin_embedding.py), `docs/` (this log, source notes).
  `.gitignore` excludes caches, model files, checkpoints, logs and raw data/results.
  The `prefix:` line (local install path) was removed from `environment.lock.yml`.
- The GitHub repo had an initial commit, so the local history was merged in
  (`git config --global pull.rebase false`; `git pull origin main --allow-unrelated-histories`),
  then pushed to https://github.com/lfmart2/mace-cs (2026-11-30, ~09:45 CST).
