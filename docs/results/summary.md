# Ablation summary (3 seeds)

Produced by `scripts/evaluate.py --threads 8` on 2026-12-07 (copy of `results/summary.md`,
which is not tracked). GFN2-xTB reference labels. Mean ± sample standard deviation over
3 seeds. Errors are model vs xTB; IE values are raw GFN2 (about 4.8 eV above experiment)
and are never compared with experiment here.

## Cost

| Model | Seeds | Parameters | Training h | Peak memory MB |
|---|---|---|---|---|
| A (no state) | 3 | 251,088 | 9.8 ± 0.6 | 3705 ± 29 |
| Built-in (MACE) | 3 | 253,248 | 9.7 ± 0.5 | 3722 ± 21 |
| B (one-hot) | 3 | 297,744 | 15.3 ± 1.0 | 3622 ± 31 |
| C (FiLM) | 3 | 256,784 | 9.6 ± 0.3 | 3711 ± 29 |

## test: energy MAE (meV/atom) / force MAE (meV/Å) per state

| Model | singlet E | cation E | triplet E | singlet F | cation F | triplet F |
|---|---|---|---|---|---|---|
| A (no state) | 176.15 ± 3.82 | 299.39 ± 3.79 | 70.86 ± 3.82 | 176.2 ± 1.9 | 137.9 ± 0.2 | 234.1 ± 0.4 |
| Built-in (MACE) | 2.14 ± 0.22 | 6.38 ± 0.52 | 4.20 ± 0.21 | 29.7 ± 0.4 | 51.6 ± 0.9 | 75.3 ± 0.5 |
| B (one-hot) | 2.57 ± 0.22 | 5.79 ± 0.25 | 4.07 ± 0.25 | 28.2 ± 0.5 | 51.6 ± 1.2 | 73.4 ± 2.7 |
| C (FiLM) | 2.15 ± 0.28 | 6.41 ± 0.58 | 4.24 ± 0.29 | 28.2 ± 0.8 | 53.0 ± 0.5 | 74.8 ± 2.1 |

## test: same-geometry gaps, MAE vs xTB (meV)

| Model | vertical IE | S–T gap | geometries |
|---|---|---|---|
| A (no state) | 12467 ± 0 | 2768 ± 0 | 342 |
| Built-in (MACE) | 201 ± 13 | 109 ± 3 | 342 |
| B (one-hot) | 166 ± 13 | 93 ± 8 | 342 |
| C (FiLM) | 204 ± 21 | 112 ± 5 | 342 |

## heldout_scaffold: energy MAE (meV/atom) / force MAE (meV/Å) per state

| Model | singlet E | cation E | triplet E | singlet F | cation F | triplet F |
|---|---|---|---|---|---|---|
| A (no state) | 175.52 ± 7.12 | 173.35 ± 7.12 | 98.95 ± 7.12 | 236.9 ± 8.1 | 117.8 ± 4.1 | 208.4 ± 2.0 |
| Built-in (MACE) | 13.29 ± 2.83 | 10.07 ± 1.53 | 5.50 ± 0.70 | 177.2 ± 4.6 | 110.2 ± 11.4 | 208.3 ± 5.1 |
| B (one-hot) | 12.29 ± 0.81 | 8.28 ± 0.51 | 4.81 ± 0.56 | 166.9 ± 20.4 | 102.2 ± 10.7 | 214.6 ± 18.5 |
| C (FiLM) | 13.03 ± 1.93 | 8.40 ± 2.24 | 5.10 ± 0.60 | 172.2 ± 4.0 | 106.9 ± 7.6 | 217.1 ± 11.5 |

## heldout_scaffold: same-geometry gaps, MAE vs xTB (meV)

| Model | vertical IE | S–T gap | geometries |
|---|---|---|---|
| A (no state) | 11486 ± 0 | 2529 ± 0 | 380 |
| Built-in (MACE) | 776 ± 44 | 580 ± 60 | 380 |
| B (one-hot) | 677 ± 43 | 463 ± 36 | 380 |
| C (FiLM) | 707 ± 29 | 548 ± 86 | 380 |

## NVE stability (seed 0)

`scripts/nve.py`, finished 2026-12-13: 20 molecules (10 test + 10 held-out) × 3 states per
model, 10 ps, 1 fs, 600 K initial velocities, float64. Drift is the median over stable
trajectories of the slope of the total energy.

| Model | Stable (of 60) | Drift singlet | Drift cation | Drift triplet |
|---|---|---|---|---|
| A (no state) | 60 | 0.0028 | 0.0016 | 0.0043 |
| Built-in (MACE) | 60 | 0.0029 | 0.0018 | 0.0032 |
| B (one-hot) | 58 | 0.0031 | 0.0016 | 0.0026 |
| C (FiLM) | 60 | 0.0032 | 0.0020 | 0.0031 |

Drift in meV/atom/ps. B's two events are triplet bond changes (one in held-out molecule 010
at 0.12 ps); not analysed further.

`learning_curves.csv` in this folder holds the per-epoch validation errors of all 12 runs,
exported from `runs/*/log.jsonl`.
