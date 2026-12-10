# mace-cs: per-layer charge and spin conditioning for MACE

**An ablation study of how the electronic state should enter a MACE potential.**

> **Status (November 30, 2026): work in progress.** The environment, dataset and models are
> complete and tested; training is under way. No results are reported yet. Every table marked
> *pending* below will be filled in from the finished runs, and the README will be revised
> when the study ends (target: December 23, 2026).

---

## 1. Purpose

The same molecular geometry has a different potential-energy surface in each electronic
state. For OLED materials, three states matter in particular: the neutral singlet ground
state, the radical cation formed during hole transport, and the triplet that carries most of
the excitation energy in phosphorescent and TADF emitters. A machine-learned interatomic
potential that is told only the atomic positions cannot distinguish them: it must predict one
energy where there are three.

This repository asks a narrow question: **where and how should the total charge and spin
multiplicity enter a MACE model?** It answers it by ablation, training four models under
identical conditions and comparing them on held-out molecules and on a held-out scaffold.

### What is new here, and what is not

- **Not new:** MACE (v0.3.14 and later) already includes a charge and spin embedding
  (`GenericJointEmbedding`, enabled with `embedding_specs`). It adds an invariant state
  embedding to the scalar node features **once, before the first interaction block**. In this
  study it is a baseline, labelled *Built-in*, and it is MACE's work, not mine.
- **New (my contribution):** model **C**, which conditions **every interaction layer** on the
  state through a FiLM-style (feature-wise linear modulation) scale and shift, together with
  the head-to-head comparison of C against plain MACE, a per-node state input, and the
  built-in embedding, under one shared training procedure and one shared energy offset.

A null or negative outcome (for example, "C is no better than Built-in") is a valid result
of this study and will be reported as such.

## 2. Scope and scale

Every claim made from this repository holds only at the following scale:

| Item | Value |
| --- | --- |
| Labels | GFN2-xTB energies and forces (tblite 0.8.0). **These are semi-empirical tight-binding labels, not DFT.** |
| Molecules | 200 OLED-like organic fragments (up to 25 heavy atoms; H, C, N, O, F, S) |
| States | neutral singlet (charge 0, multiplicity 1), radical cation (+1, 2), neutral triplet (0, 3) |
| Structures | 11,400 labels: 3,800 geometries, each labelled in all three states |
| Models | small MACE models (64 channels, 2 interaction layers, L = 1), float32, trained on CPU |
| Seeds | 3 per model |
| Hardware | one laptop (Intel Core i5-1235U, 7.6 GiB RAM visible to WSL2), no GPU |
| Dynamics | short NVE stability tests of the trained models (10 ps), not production MD |

The models are therefore surrogates of GFN2-xTB, and their errors are measured against
GFN2-xTB. Nothing here should be read as a statement about accuracy relative to DFT or to
experiment.

## 3. The four models

All four models share the same data, splits, seeds, precision, thread count, training budget
and MACE hyperparameters; they differ only in how the state enters.

| Label | How the state enters | Role in the ablation |
| --- | --- | --- |
| **A** | Not at all (unmodified `ScaleShiftMACE`) | Lower bound: one geometry, one energy, three targets |
| **Built-in** | MACE's `embedding_specs`: additive, once, at the input | The existing feature to beat |
| **B** | State one-hot appended to the node attributes, reaching every layer additively through learned weights | Simplest per-layer alternative |
| **C** | Learned state embedding that scales and shifts the features of every interaction layer (FiLM) | The modification studied here |

The models form a ladder: no state (A), state once at the input (Built-in), state at every
layer additively (B), and state at every layer multiplicatively and additively (C).

### Model C: FiLM conditioning

Let $s$ be the state descriptor (a one-hot encoding of the total charge concatenated with a
one-hot encoding of the multiplicity). After the product block of interaction layer $t$, each
node feature channel $c$ of irreducible representation $\ell$ is modulated as

$$
h^{(t)}_{i,c\ell m} \;\longrightarrow\; \gamma^{(t)}_{c}(s)\, h^{(t)}_{i,c\ell m} \;+\; \delta_{\ell 0}\, \beta^{(t)}_{c}(s),
$$

where $\gamma^{(t)}$ and $\beta^{(t)}$ are produced by a small multilayer perceptron of $s$
alone. Three properties follow from this form and are tested:

1. **Equivariance is preserved.** $\gamma$ is invariant and shared by all $2\ell + 1$
   components $m$ of a channel, so a rotated vector multiplied by $\gamma$ is still a correctly
   rotated vector. $\beta$ is added only to scalar ($\ell = 0$) channels, because a constant
   added to a vector would not rotate with the molecule.
2. **C starts as plain MACE.** The output layer of each FiLM network is initialised to
   zero, so that $\gamma = 1$ and $\beta = 0$ at the start of training; therefore any state dependence is learned rather than imposed,
   and the implementation can be checked against MACE's own forward pass.
3. **Forces remain conservative.** $\gamma$ and $\beta$ do not depend on positions, so the
   forces $\mathbf{F}_i = -\partial E / \partial \mathbf{r}_i$ are still exact gradients of the
   energy.

### Shared energy offset

The state-aware models (Built-in, B and C) share one fixed reference energy, fitted once by
least squares on the training set and then frozen:

$$
E_{\text{ref}}(\text{molecule}, s) \;=\; \sum_{i} E_0(Z_i) \;+\; \delta_{\text{molecule}}(s), \qquad \delta(\text{singlet}) = 0 .
$$

The state constant $\delta$ is one number per molecule, not per atom, because vertical
ionisation energies and singlet–triplet gaps do not grow with molecular size. The models learn
the remainder. Model A, which cannot see the state, receives per-element $E_0$ fitted on all
states pooled. Because the offset is identical for Built-in, B and C, the built-in model is run
without MACE's optional embedding readout, which would otherwise give it a second, learnable
offset that the other models lack. Differences between models therefore reflect how the state
enters the layers, not which model absorbs the constant part of the inter-state gap.

### Parameter counts (64 channels, 2 layers)

| Model | L = 0 | L = 1 (used) |
| --- | --- | --- |
| A | 171,472 | 251,088 |
| Built-in | 173,632 | 253,248 |
| B | 206,992 | 297,744 |
| C | 176,080 | 256,784 |

B is the largest model, because its three extra node attributes enlarge every
element-dependent weight. Any advantage of B over C must be read with that in mind.

## 4. Data

- **Molecules.** Nine OLED-relevant cores (carbazole, dibenzofuran, dibenzothiophene,
  2,4-diphenyltriazine, phenylpyridine, 9,9-dimethylfluorene, 2-phenylpyrimidine,
  1-phenylbenzimidazole, N-methyldiphenylamine) with ten substituents on two sites, built
  from SMILES with RDKit. 180 are selected at random (seed 0).
- **Held-out scaffold.** 20 phenoxazines (a common TADF donor), absent from the training
  family, test transfer to a new ring system made of familiar elements.
- **Geometries.** Per molecule: MMFF94 conformers, the GFN2-xTB minimum in each state,
  normal-mode displacements at 500 K, and Langevin MD snapshots at 600 K in each state.
  **Every geometry is labelled in all three states**, so vertical ionisation energies and
  singlet–triplet gaps are exact differences at identical coordinates.
- **Splits by molecule** (no molecule appears in two splits):

  | Split | Molecules | Structures |
  | --- | --- | --- |
  | train | 144 | 8,208 |
  | validation | 18 | 1,026 |
  | test | 18 | 1,026 |
  | held-out scaffold | 20 | 1,140 |

- **Provenance.** Each label records its source SMILES, generation method, the state surface
  it was sampled on, and a hash that includes the tblite version. Failed xTB calculations are
  moved to a quarantine file with the reason, never dropped silently (the final run had none).
  Exact duplicate structures are removed and listed in `data/manifest.json`, which also holds
  the SHA-256 hash of every split file.

## 5. Evaluation plan

| Measurement | On | Status |
| --- | --- | --- |
| Energy and force MAE per state | test and held-out scaffold | *pending* |
| Error in vertical ionisation energy and singlet–triplet gap, against GFN2-xTB | test and held-out scaffold | *pending* |
| NVE stability (10 ps, 20 molecules per state): energy drift, time to first unphysical event | seed 0 of each model | *pending* |
| Training time, parameter count, peak memory | all runs | *pending* |

All errors are reported as mean and spread over three seeds.

## 6. Results

*Pending.* This section will contain the comparison tables and learning curves once all twelve
training runs (four models × three seeds) have finished.

## 7. Repository layout

```
mace-cs/
├── env/            environment.yml, lock files, env_record.json (package versions, CPU, RAM)
├── checks/         check_builtin_embedding.py: independent check of MACE's built-in embedding
├── dataset/        SMILES → geometries → GFN2-xTB labels (fragments, sampling, xtb_pipeline)
├── models/         state handling and offset, FiLM model C, model factory, data, training loop
├── scripts/        command-line entry points: dataset build and checks, training, timing, run queue
├── tests/          unit tests for the pipeline and the models
├── data/           molecules.json and manifest.json (splits and hashes); labelled structures are
│                   regenerated, not committed
└── docs/           setup log and notes on MACE's built-in charge/spin embedding
```

Model checkpoints, run logs and raw labels are excluded from version control (`.gitignore`)
and are regenerated by the commands below.

## 8. How to reproduce

Everything runs on CPU under Linux (tested on WSL2 Ubuntu with Miniforge).

### 8.1 Environment

```bash
mamba env create -f env/environment.yml
conda activate mace-cs
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mace-torch==0.3.17          # pins e3nn 0.4.4
python scripts/record_env.py            # writes env/env_record.json
```

Tested versions: Python 3.11, PyTorch 2.15.0 (CPU), mace-torch 0.3.17, e3nn 0.4.4,
ASE 3.30.0, RDKit 2026.09.3, tblite 0.8.0. The exact solve is in the lock files under `env/`.

> In all code, `mace` is imported before `e3nn.o3`, which avoids a known loading issue
> between e3nn 0.4.4 and PyTorch ≥ 2.6.

### 8.2 Tests

```bash
pytest -q tests/        # 61 tests: 28 for the data pipeline, 33 for the models
```

The model tests check, for all four models, rotation and translation invariance of the
energy and equivariance of the forces, permutation invariance, agreement of the forces with
finite differences of the energy, correct handling of batches that mix states, and that the
state-aware models actually distinguish the three states. For model C they also check that the
FiLM layer is equivariant and that C reproduces MACE exactly at initialisation.

### 8.3 Dataset

```bash
python scripts/build_molecule_list.py --out data                 # molecules and splits
python scripts/build_dataset.py --data data --workers 3 --threads 3   # sampling + labelling (~2 h)
python scripts/check_dataset.py --data data                      # sanity checks
```

The split hashes (first 12 characters) should be: train `0aeac5642422`, validation
`70b60c45bec5`, test `672e3e6ed4ea`, held-out `ec22326c058b`. The build is resumable.

### 8.4 Training

One model, one seed:

```bash
python -u scripts/train.py --model C --seed 0 --epochs 40 --max_L 1 --dtype float32 \
    --threads 8 --run_dir runs/C_L1_s0
```

`--model` takes `A`, `builtin`, `B` or `C`. All twelve runs, with identical settings:

```bash
nohup bash scripts/run_queue.sh > runs/queue.log 2>&1 &
```

Each run takes roughly 9–14 hours on the laptop above, and an interrupted run resumes from its
last completed epoch.

### 8.5 Evaluation and NVE tests

*Pending:* scripts to be added.

### 8.6 Docker

A multi-stage `Dockerfile` (CPU only) builds a wheel of `models` and `dataset` in a build
stage, then installs only that wheel, CPU-only PyTorch and the runtime dependencies into a
`python:3.11-slim` runtime stage. A `test` stage adds pytest and tblite and runs the full
suite against the installed wheel (no source tree is copied).

```bash
docker build --target runtime -t mace-cs:runtime .   # lean image for running the code
docker build --target test    -t mace-cs:test .      # runtime + pytest + tblite + tests/
docker run --rm mace-cs:test                         # runs the full test suite
docker images mace-cs                                # image sizes
```

`Dockerfile.single` is a naive single-stage build (full `python:3.11` image, default PyPI
torch, whole repository copied in), kept only as a size baseline.

Measured image sizes (Docker 29.10, linux/amd64, December 10, 2026). *Compressed* is the
content size reported by `docker image ls` (what is pulled or pushed); *unpacked* is the
size of the container's root filesystem (`du -sbx /` inside the container).

| Image | Build | Compressed | Unpacked |
| --- | --- | --- | --- |
| `mace-cs:runtime` | multi-stage, `python:3.11-slim`, CPU torch | 482 MB | 1.60 GB |
| `mace-cs:test` | runtime + pytest + tblite + `tests/` | 494 MB | 1.63 GB |
| `mace-cs:single` | naive single-stage (`Dockerfile.single`), `python:3.11`, PyPI torch (CUDA) | 6.8 GB | 10.44 GB |
| `mace-cs:single-slim-cpu` | single-stage, `python:3.11-slim`, CPU torch (build args above) | 862 MB | 2.02 GB |

The runtime image is 85% smaller unpacked (93% compressed) than the naive build. Most of that
comes from the CPU-only torch wheel and the slim base; against a single-stage build that
already uses both, the multi-stage build is still 21% smaller unpacked (44% compressed).
All 70 tests pass inside `mace-cs:test` with networking disabled
(`docker run --rm --network none mace-cs:test`).

## 9. Limitations

- **Labels are GFN2-xTB.** The models learn a semi-empirical method; their errors are errors
  relative to GFN2-xTB, not to DFT or experiment.
- **Triplet labels** come from GFN2-xTB without spin polarisation (the tblite default).
- **Raw GFN2-xTB ΔSCF ionisation energies are about 4.8 eV too high**; the empirical shift
  applied by the `xtb` program is not used. This does not affect the comparison between
  models, which all see the same labels, but no ionisation energy here is compared with
  experiment.
- **Small scale.** About 11,400 structures from 200 related molecules, small models, three
  seeds, CPU training with a fixed budget of 40 epochs. Conclusions may not transfer to larger
  models, larger data or other chemistry.
- **Training procedure.** B and C cannot be built from MACE's command-line trainer, so all four
  models use one custom training loop that follows the CLI defaults, with two documented
  changes (plateau patience 5 epochs, force weight 10).
- **MD** consists of short NVE stability tests, not production simulations.

## 10. Acknowledgements and tools

Built on [MACE](https://github.com/ACEsuit/mace) (mace-torch), e3nn, ASE, RDKit and tblite.
The built-in charge and spin embedding used as a baseline is part of mace-torch.

Code in this repository was written with the help of an AI coding assistant (Claude, by
Anthropic). Every function is covered by a test or an independent check, and I have reviewed
each one and can explain what it does and why.

## 11. Author

Luis Fernando Martínez Gómez

## License

*To be decided.*
