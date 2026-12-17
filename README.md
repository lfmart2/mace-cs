# mace-cs: per-layer charge and spin conditioning for MACE

**An ablation study of how the electronic state should enter a MACE potential.**

> **Status (December 17, 2026): complete.** The full report (theory, methods, results, every
> deviation from the plan) is [`docs/report/report.pdf`](docs/report/report.pdf), with its
> LaTeX source in the same folder. A separate short report compares two published foundation
> models on the same molecules: [`foundation_check/report/report.pdf`](foundation_check/report/report.pdf).

## Key results

- **Conditioning on the state is essential.** Unmodified MACE (A) misses vertical ionisation
  energies by 12.5 eV and singlet–triplet gaps by 2.8 eV; every state-aware model reaches
  0.1–0.2 eV on test molecules.
- **Per-layer FiLM (C, this work) is no better than MACE's built-in embedding.** The two are
  indistinguishable on every metric (test vertical-IE error 204 ± 21 vs. 201 ± 13 meV). This is
  a null result, reported as such.
- **The simple per-node one-hot (B) has the lowest gap errors** (test IE 166 ± 13 meV, S–T
  93 ± 8 meV), about three standard errors ahead of Built-in. With three seeds this is
  suggestive, not conclusive, and B costs 1.6× the training time and 16% more parameters.
- **Transfer to a new scaffold is the shared weakness:** gap errors grow 3–5× on held-out
  phenoxazines for every state-aware model.
- **Longer training does not change this.** An 80-epoch check (Built-in and C, seed 0)
  improves both models by about 20% and leaves their difference within seed noise; held-out
  errors do not improve, so they are a transfer limit, not under-training.
- **All models run 10 ps NVE stably** (58–60 of 60 trajectories, negligible drift), including
  the state-blind A, so this test confirms smooth surfaces but does not rank the models.
- **The labels, not the architecture, set the accuracy ceiling.** A DFT spot check
  (ωB97X-D3(BJ)/def2-SVP, 38 molecules) finds GFN2-xTB's scatter around DFT, about 250 meV on
  the test families, larger than the models' errors against xTB.
- **Follow-up: published foundation models on the same 38 molecules.** UMA (small, used as
  published) agrees with the DFT reference to 59 meV (IE) and 49 meV (S–T gap); MACE-OMOL-0
  reaches 281 and 262 meV, driven by a few failures of up to 4.3 eV (section 6).

All ablation numbers are errors against GFN2-xTB at the small scale described in section 2.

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
of this study, and it is the outcome for C (section 6).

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
experiment. A separate spot check of the labels themselves against DFT (38 molecules) is in
section 6 and [`dft_check/`](dft_check/); a comparison of two published foundation models with
that DFT reference is in section 6 and [`foundation_check/`](foundation_check/).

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
h^{(t)}_{i,c\ell m} \;\longrightarrow\; \gamma^{(t)}_{c\ell}(s)\, h^{(t)}_{i,c\ell m} \;+\; \delta_{\ell 0}\, \beta^{(t)}_{c}(s),
$$

where $\gamma^{(t)}$ and $\beta^{(t)}$ are produced by a small multilayer perceptron of $s$
alone (7 → 16 → outputs, one per layer). In the first layer FiLM acts on scalar and vector
features ($64\times0e + 64\times1o$); MACE's last layer carries scalars only, so there it acts
on $64\times0e$. Three properties follow from this form and are tested:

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

## 5. Evaluation

| Measurement | On | Runs |
| --- | --- | --- |
| Energy and force MAE per state | test and held-out scaffold | all 12 |
| Error in vertical ionisation energy and singlet–triplet gap, against GFN2-xTB, at identical geometries | test (342 geometries) and held-out scaffold (380) | all 12 |
| NVE stability: 10 ps, 1 fs, 600 K start, 20 molecules × 3 states; drift and first unphysical event | test and held-out scaffold | seed 0 of each model |
| Training time, parameter count, peak memory, learning curves | — | all 12 |

Results are mean ± sample standard deviation over three seeds. Every model was trained for
40 epochs with MACE's two-stage schedule (Stage Two from epoch 31: learning rate 10⁻³,
energy:force loss weights 100:10).

## 6. Results

Full tables: [`docs/results/summary.md`](docs/results/summary.md). Per-epoch validation
errors: [`docs/results/learning_curves.csv`](docs/results/learning_curves.csv).

### Gap errors against GFN2-xTB (meV)

| Model | Test IE | Test S–T | Held-out IE | Held-out S–T |
| --- | --- | --- | --- | --- |
| A (no state) | 12,467 | 2,768 | 11,486 | 2,529 |
| Built-in (MACE) | 201 ± 13 | 109 ± 3 | 776 ± 44 | 580 ± 60 |
| **B (one-hot)** | **166 ± 13** | **93 ± 8** | **677 ± 43** | **463 ± 36** |
| C (FiLM, this work) | 204 ± 21 | 112 ± 5 | 707 ± 29 | 548 ± 86 |

![Gap errors of the state-aware models](docs/figures/gaps.png)

Raw GFN2 vertical IEs are about 12 eV and S–T gaps about 2.7 eV, so the state-aware models
reproduce them to about 1.5% and 4% on test molecules. Welch's *t* for C vs. Built-in is
0.2 (test IE) and 0.9 (test S–T); for B vs. Built-in it is 2.8–3.3 across the four columns.

### Per-state energies and forces (test set)

| Model | E singlet | E cation | E triplet | F singlet | F cation | F triplet |
| --- | --- | --- | --- | --- | --- | --- |
| A (no state) | 176.2 ± 3.8 | 299.4 ± 3.8 | 70.9 ± 3.8 | 176.2 ± 1.9 | 137.9 ± 0.2 | 234.1 ± 0.4 |
| Built-in | 2.14 ± 0.22 | 6.38 ± 0.52 | 4.20 ± 0.21 | 29.7 ± 0.4 | 51.6 ± 0.9 | 75.3 ± 0.5 |
| B | 2.57 ± 0.22 | 5.79 ± 0.25 | 4.07 ± 0.25 | 28.2 ± 0.5 | 51.6 ± 1.2 | 73.4 ± 2.7 |
| C | 2.15 ± 0.28 | 6.41 ± 0.58 | 4.24 ± 0.29 | 28.2 ± 0.8 | 53.0 ± 0.5 | 74.8 ± 2.1 |

Energies in meV/atom, forces in meV/Å (per Cartesian component). Built-in, B and C overlap
within one to two standard deviations. On the held-out scaffold, energy errors rise by
1.3–6× and force errors by 2–6× for all three (see the full tables).

### Cost

| Model | Parameters | Training time per run (h) | Peak memory (MB) |
| --- | --- | --- | --- |
| A | 251,088 | 9.8 ± 0.6 | 3705 ± 29 |
| Built-in | 253,248 | 9.7 ± 0.5 | 3722 ± 21 |
| B | 297,744 | 15.3 ± 1.0 | 3622 ± 31 |
| C | 256,784 | 9.6 ± 0.3 | 3711 ± 29 |

FiLM adds 5,696 parameters (2.3%) to plain MACE and no measurable training time.

### Learning curves

![Validation errors per epoch](docs/figures/learning.png)

The three state-aware models follow almost the same curve throughout. Stage Two halves the
energy error within one epoch; at epoch 40 it is still falling by about 0.1 meV/atom per
epoch, so **the models are not converged**. The comparison holds at the fixed 40-epoch budget
shared by all models.

### Convergence check (80 epochs, seed 0)

Built-in and C were retrained for 80 epochs (Stage Two over epochs 61–80, all else unchanged).

| Metric (meV) | Built-in 40 ep | Built-in 80 ep | C 40 ep | C 80 ep |
| --- | --- | --- | --- | --- |
| Test vertical IE | 188 | 149 | 227 | 189 |
| Test S–T gap | 111 | 86 | 116 | 95 |
| Held-out vertical IE | 798 | 722 | 683 | 688 |
| Held-out S–T gap | 572 | 591 | 624 | 606 |

Both models improve by the same amount on test molecules, and the seed-0 Built-in − C
difference is unchanged (IE 39 → 40 meV), the same size as seed noise at 40 epochs. The null
result for C therefore holds at 80 epochs (one seed). Held-out gap errors do not improve.
Validation energy was still falling slightly at epoch 80. Details and training logs:
[`docs/results/convergence80/`](docs/results/convergence80/FINDINGS.md).

### NVE stability (seed 0)

| Model | Stable trajectories (of 60) | Median drift, meV/atom/ps (singlet / cation / triplet) |
| --- | --- | --- |
| A | 60 | 0.0028 / 0.0016 / 0.0043 |
| Built-in | 60 | 0.0029 / 0.0018 / 0.0032 |
| B | 58 | 0.0031 / 0.0016 / 0.0026 |
| C | 60 | 0.0032 / 0.0020 / 0.0031 |

Stability does not separate the models, and it is not accuracy: A is stable although its
energies are badly wrong. B's two events are triplet bond changes in one seed and were not
analysed further.

### Label quality: GFN2-xTB against DFT (spot check)

An addition outside the original plan: for the 18 test and 20 held-out molecules, at their
GFN2-xTB singlet minima, single points at ωB97X-D3(BJ)/def2-SVP (PySCF; UKS open shells,
stability-checked) give these xTB − DFT differences (mean shift; scatter after removing it):

| set | vertical IE | S–T gap |
| --- | --- | --- |
| test (18) | +4.36 eV; 260 meV; r 0.85 | −0.70 eV; 244 meV; r 0.55 |
| held-out (20) | +4.79 eV; 85 meV; r 0.96 | −0.61 eV; 93 meV; r 0.81 |

On the test set, the scatter of xTB around DFT is larger than the models' gap errors against
xTB, so at this scale the reference method, not the conditioning scheme, limits accuracy
relative to DFT. On the phenoxazine scaffold xTB tracks DFT more closely, so the models'
larger held-out errors reflect transfer to a new scaffold rather than worse labels. The
models are still trained and evaluated against GFN2-xTB only. Details, figure and files:
[`dft_check/`](dft_check/).

### Follow-up: foundation models against the same DFT reference

A second addition, written up as a separate report
([`foundation_check/report/report.pdf`](foundation_check/report/report.pdf)). Two published
potentials that take charge and spin as input, both trained on OMol25
(ωB97M-V/def2-TZVPD), were used as published, without fine-tuning, for single points of the same
38 molecules in the same three states and geometries:

| Predictor (errors vs. DFT, meV) | IE MAE | IE scatter | S–T MAE | S–T scatter |
| --- | --- | --- | --- | --- |
| UMA small (`uma-s-1p2p1`, task `omol`) | 59 | 29 | 49 | 44 |
| MACE-OMOL-0 extra-large | 281 | 395 | 262 | 279 |
| GFN2-xTB (the ablation's labels) | 4,588 | 254 | 654 | 170 |

*Scatter* is the error left after removing the mean offset. UMA agrees with the reference closely
and uniformly. MACE-OMOL-0, which uses the same built-in embedding as the ablation's Built-in
model, is accurate on most molecules but misses the IE of four dibenzofuran and
dibenzothiophene derivatives by 0.7–4.3 eV and two S–T gaps by 1.4–2.3 eV. Both are far closer
to DFT than raw xTB in absolute terms. Caveats: OMol25's functional and basis differ from the
reference, overlap between OMol25 and these fragments was not checked, and the set is 38
molecules at one geometry each. Licences: MACE-OMOL-0 is academic non-commercial (ASL); UMA is
under the FAIR Chemistry License v1. Tables, figures and files:
[`foundation_check/`](foundation_check/).

### Interpretation

State conditioning is necessary; *where* it enters matters less than expected at this scale.
Injecting the state at every layer through FiLM gave no measurable gain over MACE's single
input-level embedding, plausibly because with two interaction layers the input signal already
reaches every later feature. B is the only model in which the state enters the
element-dependent weights, so it can learn element-specific responses to ionisation or
excitation; that is a hypothesis consistent with its lower gap errors, not a tested mechanism.

## 7. Repository layout

```
mace-cs/
├── env/            environment.yml, lock files, env_record.json (package versions, CPU, RAM)
├── checks/         check_builtin_embedding.py: independent check of MACE's built-in embedding
├── dataset/        SMILES → geometries → GFN2-xTB labels (fragments, sampling, xtb_pipeline)
├── models/         state handling and offset, FiLM model C, model factory, data, training loop
├── scripts/        command-line entry points: dataset build and checks, training, timing, run queue
├── tests/          unit tests for the pipeline, the models and the evaluation (70 tests, run in CI)
├── dft_check/      spot check of the GFN2-xTB labels against DFT (PySCF scripts, results, 12 tests)
├── foundation_check/  UMA and MACE-OMOL-0 on the DFT-check molecules (scripts, results, 13 tests,
│                   separate report in report/)
├── data/           molecules.json and manifest.json (splits and hashes); labelled structures are
│                   regenerated, not committed
├── docs/           code guide, walkthrough notebooks, decisions log, setup log, notes on MACE's
│   │               built-in charge/spin embedding
│   ├── report/     final ablation report (PDF, LaTeX source, figures)
│   ├── results/    summary tables and learning curves of the final runs; convergence80/ for
│   │               the 80-epoch check
│   └── figures/    figures used in this README
├── .github/        CI: ruff check, ruff format --check, pytest
└── Dockerfile      multi-stage CPU image (Dockerfile.single: naive size baseline)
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
pip install -e . --no-deps              # makes `models` and `dataset` importable
python scripts/record_env.py            # writes env/env_record.json
```

Tested versions: Python 3.11, PyTorch 2.15.0 (CPU), mace-torch 0.3.17, e3nn 0.4.4,
ASE 3.30.0, RDKit 2026.09.3, tblite 0.8.0. The exact solve is in the lock files under `env/`.

> In all code, `mace` is imported before `e3nn.o3`, which avoids a known loading issue
> between e3nn 0.4.4 and PyTorch ≥ 2.6.

### 8.2 Tests

```bash
pytest -q tests/        # 70 tests: data pipeline, models and evaluation (the CI run)
pytest -q dft_check/    # 12 tests: needs pip install pyscf pyscf-dispersion
pytest -q foundation_check/   # 11 unit tests + 2 integration tests that skip unless the model is installed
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

```bash
python scripts/evaluate.py --threads 8          # all runs -> results/eval/*.json, results/summary.md
# NVE stability, seed 0 of each model (about 19 min per stable 10 ps trajectory on 8 threads)
for m in C A builtin B; do
    python -u scripts/nve.py --run runs/${m}_L1_s0 --n_test 10 --n_heldout 10 --threads 8
done
```

Both scripts skip work that is already done, so an interrupted run is resumed by repeating
the same command.

### 8.6 DFT check and foundation-model comparison

The DFT single points ran with PySCF on a remote 4-core machine; every raw result is stored, so
the tables can be rebuilt without rerunning DFT. Commands are in
[`dft_check/README.md`](dft_check/README.md) and
[`foundation_check/README.md`](foundation_check/README.md); UMA needs its own environment
([`foundation_check/UMA_SETUP_GUIDE.md`](foundation_check/UMA_SETUP_GUIDE.md)).

### 8.7 Docker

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
- **Label error relative to DFT** (spot check, 38 molecules, ωB97X-D3(BJ)/def2-SVP, minima
  only): xTB places the triplet 0.4–1.1 eV too low depending on the core family, and its
  ionisation energies are 4.0–4.8 eV too high; a single constant correction cannot remove
  either.
- **Raw GFN2-xTB ΔSCF ionisation energies are about 4.8 eV too high**; the empirical shift
  applied by the `xtb` program is not used. This does not affect the comparison between
  models, which all see the same labels, but no ionisation energy here is compared with
  experiment.
- **Small scale.** About 11,400 structures from 200 related molecules, small models, three
  seeds, CPU training with a fixed budget of 40 epochs. Conclusions may not transfer to larger
  models, larger data or other chemistry.
- **Training procedure.** B and C cannot be built from MACE's command-line trainer, so all four
  models use one custom training loop that follows the CLI defaults, with documented changes
  (plateau patience 5 epochs, energy:force weights 1:10, Stage Two weights 100:10).
- **Not converged.** Validation errors were still falling at epoch 40, and slowly at epoch 80.
  Absolute errors are budget-specific; the 80-epoch check (one seed) did not change the
  comparison.
- **Statistical power.** Three seeds per model; differences of about three standard errors
  (B vs. Built-in) are suggestive only.
- **Parameter imbalance.** B has 16–18% more parameters than the other models.
- **MD** consists of short NVE stability tests on one seed per model, not production
  simulations; they measure smoothness, not accuracy.

Every deviation from the original plan (pilot run, Stage Two, power loss, dataset size, NVE
protocol, convergence check, DFT check, foundation-model comparison) is recorded with its date and reason in [`docs/DECISIONS_LOG.md`](docs/DECISIONS_LOG.md).

## 10. Documentation

- [`docs/report/report.pdf`](docs/report/report.pdf): the full ablation report (version 1.0);
  [`foundation_check/report/report.pdf`](foundation_check/report/report.pdf): the separate
  foundation-model report (version 1.0).
- [`docs/code_guide.md`](docs/code_guide.md): every function in `dataset/`, `models/`,
  `scripts/` and `dft_check/`: what it does, inputs and outputs with shapes and units, why it is written that
  way, which test checks it, and how to debug it.
- [`docs/walkthrough_C_film.ipynb`](docs/walkthrough_C_film.ipynb): model C step by step on
  carbazole, from xTB labels to FiLM scales and shifts, symmetry checks and a short NVE run.
- [`docs/walkthrough_dft_pyscf.ipynb`](docs/walkthrough_dft_pyscf.ipynb): the DFT check step by
  step in PySCF, from water to three states of a test molecule, the stability analysis, and the
  findings table rebuilt from the stored results.
- [`docs/DECISIONS_LOG.md`](docs/DECISIONS_LOG.md): every design decision and deviation, with
  date, reason and evidence.
- [`docs/setup_log.md`](docs/setup_log.md) and
  [`docs/builtin_charge_spin_notes.md`](docs/builtin_charge_spin_notes.md): environment set-up
  and where MACE's built-in embedding enters the model (with source line references).

## 11. Acknowledgements and tools

Built on [MACE](https://github.com/ACEsuit/mace) (mace-torch), e3nn, ASE, RDKit and tblite.
The built-in charge and spin embedding used as a baseline is part of mace-torch. The DFT check
uses [PySCF](https://pyscf.org) with pyscf-dispersion. The foundation-model comparison uses
MACE-OMOL-0 ([ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations), Academic
Software License) and UMA ([fairchem](https://github.com/facebookresearch/fairchem), FAIR
Chemistry License v1), both trained on OMol25 (Levine et al., 2025); this work used UMA
(Wood et al., 2025).

Code in this repository was written with the help of an AI coding assistant (Claude, by
Anthropic). Every function is covered by a test or an independent check, and I have reviewed
each one and can explain what it does and why.

## 12. Author

Luis Fernando Martínez Gómez

## License

Released under the [MIT License](LICENSE).
