# Code guide: every function in `dataset/`, `models/`, `scripts/` and `dft_check/`

Project: MACE charge–spin conditioning ablation (github.com/lfmart2/mace-cs).
Written 2026-12-11 from the project-file copies of the code (the versions pushed to GitHub on 2026-12-10, commit 2927761).
Updated 2026-12-16: section 20 (`dft_check/`, the PySCF DFT spot check), `run_convergence.sh` in section 15,
and the DFT tests in section 16. Companion notebook for section 20: `docs/walkthrough_dft_pyscf.ipynb`.
Labels are GFN2-xTB throughout; nothing here is DFT.

## 0. How to use this guide

This guide is the reference: one entry per function, in the order data flows through the
project. The companion notebook `docs/walkthrough_C_film.ipynb` is the hands-on part: it
runs the real functions of model C on carbazole and prints every intermediate tensor. The
suggested route is:

1. Read sections 1 and 2 (the map and the conventions) once.
2. Work through the notebook, keeping section 8 (model C) of this guide open beside it.
3. Use the remaining sections as a lookup when you read, change or debug a file.

Every entry has the same six parts:

| Part | Meaning |
|---|---|
| **Does** | What the function does, in plain words. |
| **In / Out** | Arguments and return values, with shapes and units. |
| **Why** | Why it is written this way; `DL n` points to row n of `models/DECISIONS_LOG.md`. |
| **Checked by** | The unit test or independent check that verifies it (`tests/...::test_name`). |
| **If it breaks** | Typical failures and how to locate them. |

Line numbers (`L42`) refer to the files as of 2026-12-10 and will drift as code changes;
search for the function name if they no longer match.

Shape notation used everywhere:

| Symbol | Meaning |
|---|---|
| `N` | atoms in one molecule |
| `n_nodes` | atoms in a batch (sum of `N` over the molecules in it) |
| `G` | molecules (graphs) in a batch |
| `n_edges` | directed atom pairs closer than `r_max` = 5 Å in the batch |
| `n_el` | elements in the fixed table = 6 (H, C, N, O, F, S) |
| `C` | channels per irrep = 64 in the production runs |

---

## 1. The map: how data flows through the project

```
SMILES ──fragments.py──► molecules.json (180 family + 20 phenoxazine, fixed splits)
   │
   ▼ sampling.py + xtb_pipeline.py   (per molecule, all on GFN2-xTB)
 20 geometries ──► each labelled as singlet / cation / triplet  ──► data/labels/<mol>.extxyz
   │                                                      failures ──► *.quarantine.jsonl
   ▼ scripts/build_dataset.py --merge
 data/splits/{train,val,test,heldout_scaffold}.extxyz  + manifest.json + quarantine.jsonl
   │
   ▼ models/data.py           ase.Atoms ──► MACE AtomicData graphs; training statistics
   ▼ models/state.py          fixed energy offset (per-element E0 + per-state constant)
   ▼ models/factory.py        build A / builtin / B / C around the same offset
   ▼ models/training.py       one training loop for all four (Stage Two from epoch 30)
 runs/<model>_L1_s<seed>/{config.json, best_model.pt, last.pt, log.jsonl, results.json}
   │
   ├─▼ models/io.py + models/evaluation.py + scripts/evaluate.py
   │    per-state E/F errors, same-geometry IE and S–T gap errors, mean ± std over seeds
   │    ──► results/eval/*.json, results/summary.{json,md}
   └─▼ models/md.py + scripts/nve.py
        10 ps NVE stability tests ──► results/nve/<run>/*.json

Label check, outside the models (section 20; PySCF, not used for training):
 data/splits/{test,heldout_scaffold}.extxyz
   ▼ dft_check/export_dft_inputs.py   xTB singlet minima ──► xyz/<mol>.xyz + xtb_reference.json
   ▼ dft_check/dft_single_points.py   ωB97X-D3(BJ)/def2-SVP, 3 states ──► <mol>_<state>.json
   ▼ dft_check/stability_check.py     UKS internal stability ──► <mol>_<state>_stability.json
   ▼ dft_check/compare_dft_xtb.py     xTB − DFT gap statistics ──► summary.{md,json}, per_molecule.csv, parity.pdf
```

What happens to one molecule inside a model's forward pass (model C):

```
batch dict ─► state_index(total_charge, total_spin) ─► graph_state [G] ─► node_state [n_nodes]
          ─► StateOffset ─► e_off [G]   (fixed; no positions involved, so no force)
          ─► FiLMScaleShiftMACE:
               node_attrs [n_nodes, 6] ─► node_embedding ─► h0 [n_nodes, 64]   (64x0e)
               positions ─► edge vectors ─► Y_lm(edges) [n_edges, 16], radial [n_edges, 8]
               state_features ─► cond [G, 7] ─► cond[batch] [n_nodes, 7]
               layer 1: interaction ─► product ─► h1 [n_nodes, 256] (64x0e+64x1o) ─► FiLM_1
               layer 2: interaction ─► product ─► h2 [n_nodes, 64]  (64x0e)        ─► FiLM_2
               readouts ─► per-atom energies ─► scale·x + shift ─► sum per molecule ─► E_inter [G]
               forces = −∂E_inter/∂positions (autograd)  [n_nodes, 3]
          ─► energy = E_inter + e_off  [G]
```

---

## 2. Conventions that hold everywhere

**Units.** Energies in eV, forces in eV/Å, positions in Å, time in ASE units inside ASE and
in fs/ps in our arguments. Reported errors are converted to meV, meV/atom or meV/Å.

**States.** Two parallel definitions that must agree:

| index | name | total_charge | total_spin (= multiplicity 2S+1) |
|---|---|---|---|
| 0 | singlet | 0 | 1 |
| 1 | cation | +1 | 2 |
| 2 | triplet | 0 | 3 |

`dataset/xtb_pipeline.py::STATES` is a dict name → (charge, multiplicity); `models/state.py::STATES`
is a tuple of (name, charge, multiplicity) whose position is the index. MACE 0.3.17 reads
`total_spin` as the multiplicity, not S (see `setup/builtin_charge_spin_notes.md`, section 4).

**Keys in extxyz files** (set by `label_structure`, read by MACE's `config_from_atoms`):
`info["REF_energy"]`, `arrays["REF_forces"]`, `info["total_charge"]`, `info["total_spin"]`,
plus provenance `mol_id`, `smiles`, `state`, `geom_id`, `source`, `source_state`, `hash`,
`split`, `conf_id`, `xtb_wall_s`.

**Element table.** Always `(1, 6, 7, 8, 9, 16)` = H, C, N, O, F, S, in that order (DL 6).
`node_attrs` is a one-hot over this table, `[n_nodes, 6]` (model B: `[n_nodes, 9]`).

**A MACE batch** (`batch.to_dict()`) is a dict of tensors. The keys used here:
`positions [n_nodes,3]`, `node_attrs [n_nodes,6]`, `edge_index [2,n_edges]` (row 0 sender,
row 1 receiver), `shifts [n_edges,3]` (zero, no periodicity), `batch [n_nodes]` (which
molecule each atom belongs to), `ptr [G+1]` (atom index where each molecule starts),
`energy [G]`, `forces [n_nodes,3]`, `total_charge [G]`, `total_spin [G]`.

**Import order.** `import mace` must come before `from e3nn import o3` (e3nn 0.4.4 with torch
≥ 2.6; `setup/SETUP_LOG.md`). Every module does this; keep it when you add files.

**dtype.** Production training was float32 (`run_queue.sh`); `scripts/train.py` defaults to
float64; NVE converts trained weights to float64. `torch.set_default_dtype` is global, so a
function that changes it (`load_run`) changes it for everything after.

**Seeds.** Seeds are explicit arguments everywhere (molecule selection 0, sampling 0, model
seeds 0/1/2, NVE seed 0). Nothing relies on hidden global randomness except
`torch.manual_seed`/`np.random.seed` set at the top of `scripts/train.py`.

---

## 3. `dataset/xtb_pipeline.py`: SMILES → structure → GFN2-xTB label

Module constants: `STATES` (above) and `XTB_SETTINGS` = GFN2-xTB, accuracy 1.0, electronic
temperature 300 K, 250 SCF iterations. The settings enter every hash, so labels made with
different settings can never be mixed silently.

### `class XTBFailure(RuntimeError)` — L51
- **Does:** a named exception for "xTB did not give a usable result".
- **Why:** callers catch exactly this (plus `ValueError`) and quarantine the case; any other
  exception is a bug and should crash loudly.

### `smiles_to_mol(smiles)` — L58
- **Does:** parses SMILES with RDKit and adds explicit hydrogens.
- **In / Out:** `str` → `rdkit.Chem.Mol` with all H atoms.
- **Why:** RDKit keeps H implicit; 3D embedding and xTB need every atom.
- **Checked by:** `test_xtb_pipeline.py::test_carbazole_structure_has_all_atoms`, `::test_bad_smiles_raises`.
- **If it breaks:** `ValueError: RDKit could not parse` means an invalid SMILES (check aromatic
  lowercase letters and ring-closure digits in a viewer).

### `embed_conformers(mol, n_conformers=1, seed=42, mmff_max_iters=2000)` — L70
- **Does:** ETKDGv3 3D embedding, then MMFF94 relaxation of every conformer, in place on `mol`.
- **In / Out:** Mol with H → list of conformer ids (ints). Coordinates live in `mol`.
- **Why:** ETKDG gives a sensible shape; MMFF removes strain before xTB. A fixed seed makes
  conformers reproducible. Non-converged MMFF is an error, not a warning.
- **Checked by:** `::test_embedding_is_reproducible`, `::test_structure_failure_is_quarantined`.
- **If it breaks:** "ETKDG embedding failed" (rare; try another seed for a diagnosis);
  "no MMFF94 parameters" (unusual element or charge state, e.g. the Ir(ppy)3 demo case).
  Rigid molecules can return two identical conformers; duplicates are removed at merge.

### `conformer_to_atoms(mol, conf_id)` — L94
- **Does:** copies element symbols and coordinates of one conformer into `ase.Atoms`.
- **In / Out:** Mol, int → `Atoms` with `N` atoms, positions `[N,3]` Å.
- **Checked by:** `::test_carbazole_structure_has_all_atoms` (carbazole has 22 atoms with explicit H).

### `check_spin_parity(atoms, charge, multiplicity)` — L104
- **Does:** raises `ValueError` if the state is impossible: electrons = ΣZ − charge; unpaired
  = multiplicity − 1 must have the same parity as the electron count.
- **Why:** catches a wrong state before an xTB call that would fail obscurely.
- **Checked by:** `::test_spin_parity` (formaldehyde: singlet/triplet allowed, doublet neutral rejected).

### `make_calculator(charge, multiplicity, settings=None)` — L117
- **Does:** returns a tblite `TBLite` ASE calculator for one state with the project settings.
- **Why:** one place builds every xTB calculator, so relaxations, Hessians, MD and single
  points all use identical settings. tblite is imported inside so the structure code runs
  without it.
- **If it breaks:** `ModuleNotFoundError: tblite` means the conda env is not active.

### `xtb_single_point(atoms, charge, multiplicity, settings=None)` — L125
- **Does:** GFN2-xTB energy and forces for one structure in one state, on a copy of `atoms`.
- **In / Out:** `Atoms` → `(energy: float eV, forces: ndarray [N,3] eV/Å)`.
- **Why:** SCF non-convergence and non-finite values become `XTBFailure` so they can be
  quarantined rather than lost.
- **Checked by:** `::test_forces_are_minus_energy_gradient` (finite differences, all three
  states), `::test_rotation` (energy invariant, forces rotate), `::test_states_give_different_energies`.
- **If it breaks:** an `XTBFailure` with an SCF message: inspect the geometry (shortest
  distance, `atoms.get_all_distances()`); try `settings={"max_iterations": 500}` once to
  diagnose, but do not change the project settings without logging it.

### `structure_hash(atoms, charge, multiplicity, settings=None)` — L145
- **Does:** SHA-256 of a JSON of atomic numbers, positions rounded to 1e-6 Å, charge,
  multiplicity, xTB settings and the tblite version.
- **Out:** 64-character hex string.
- **Why:** traceability (project rule: keep source hashes) and exact-duplicate detection.
- **Checked by:** `::test_hash_is_deterministic_and_sensitive`.
- **Note:** a tblite upgrade changes every hash by design.

### `@dataclass Outcome` — L167
- **Does:** container with `labelled: list[Atoms]` and `quarantined: list[dict]`.
- **Why:** every step appends to the same object; nothing is returned "in passing" and lost.

### `label_structure(atoms, mol_id, smiles, state, conf_id, outcome, settings=None, extra=None)` — L173
- **Does:** labels one structure in one state; on success appends a copy with `REF_energy`,
  `REF_forces`, `total_charge`, `total_spin` and provenance; on failure appends a quarantine
  record with reason and coordinates.
- **Out:** nothing (mutates `outcome`).
- **Checked by:** `::test_label_record_has_mace_keys`, `::test_scf_failure_is_quarantined_not_dropped`.
- **If it breaks:** look at `outcome.quarantined[-1]["reason"]`; the record carries the
  positions, so the case can be rerun alone with `xtb_single_point`.

### `run_smiles(smiles, mol_id, n_conformers=1, seed=42, states=..., settings=None, outcome=None)` — L206
- **Does:** the whole chain for one molecule without geometry sampling: SMILES → conformers
  → labels in every state. Used by the day-5 demo, superseded for the dataset by `sample_and_label`.
- **Checked by:** `::test_run_smiles_counts`.

---

## 4. `dataset/fragments.py`: the molecule list and splits

Constants: `TRAIN_CORES` (9 cores, attachment points `[*:1]`, `[*:2]`), `HELDOUT_CORES`
(phenoxazine), `SUBSTITUENTS` (10 groups), `N_SITES`/`N_SITE_SUBS` (ring N takes only
carbon-bonded groups), `ALLOWED_ELEMENTS`, `MAX_HEAVY_ATOMS = 25`.
Rationale for the set is in `dataset/STEP2_dataset.md` (dataset decisions are not in the
models decision log).

### `attach(core, sub1, sub2)` — L67
- **Does:** joins two substituents to a core with RDKit `molzip` (atoms with the same dummy
  label are bonded), removes explicit H, returns canonical SMILES.
- **Why:** canonical SMILES makes symmetric duplicates identical strings, so they dedupe.
- **Checked by:** `test_fragments.py::test_attach_gives_known_molecules`.
- **If it breaks:** a substituent string without `[*:1]` gives a disconnected product; check
  the output SMILES for a `.`.

### `enumerate_family(cores, subs, all_pairs=False)` — L80
- **Does:** every (H,H), mono-substituted and symmetric di-substituted variant of each core
  (or every pair if `all_pairs`), applying the ring-N rule; unique by SMILES.
- **Out:** list of dicts `{smiles, core, sub1, sub2}`.
- **Why:** `all_pairs=True` only for phenoxazine, to reach 20 held-out molecules.
- **Checked by:** `::test_enumeration_unique_and_valid`, `::test_ring_nitrogen_only_gets_carbon_groups`.

### `passes_filters(smiles)` — L109
- **Does:** ≤ 25 heavy atoms, only H/C/N/O/F/S, even electron count, MMFF94 parameters.
- **Out:** `(ok: bool, reason: str)`. Rejected candidates are stored with their reason.
- **Checked by:** `::test_filters`.

### `select(items, n, seed)` — L132
- **Does:** sorts by SMILES, draws `n` with `random.Random(seed)`, returns sorted.
- **Why:** sorting before sampling makes the result independent of enumeration order.
- **Checked by:** `::test_select_and_split_are_reproducible_and_disjoint`.

### `split_by_molecule(items, fractions=(0.8,0.1,0.1), seed=0)` — L140
- **Does:** one seeded shuffle, cut into train/val/test (144/18/18 for 180 molecules).
- **Why:** splitting by molecule keeps all geometries of a molecule in one set, so test
  error measures transfer to unseen molecules.
- **Checked by:** same test as `select`; `::test_heldout_scaffold_not_in_training_family`.

### `list_hash(smiles)` — L156
- **Does:** SHA-256 of the sorted SMILES joined by newlines.
- **Checked by:** `::test_list_hash_order_independent`. Expected split hashes are in STEP2.

---

## 5. `dataset/sampling.py`: geometries on three surfaces

`RECIPE`: 2 MMFF conformers; per state 1 minimum, 2 normal-mode samples at 500 K, 3 MD
snapshots at 600 K (300 steps × 0.5 fs); BFGS fmax 0.05 eV/Å, ≤ 400 steps. That is
2 + 3 × 6 = 20 geometries, each labelled in 3 states = 60 labels per molecule.

### `relax(atoms, charge, mult, fmax=0.05, steps=400)` — L40
- **Does:** BFGS minimisation of the xTB energy in one state; returns a new `Atoms`
  without a calculator.
- **Checked by:** `test_sampling.py::test_relax_reaches_a_minimum` (max |F| < 0.05).
- **If it breaks:** "not converged in 400 steps" usually means a floppy molecule or a state
  in which the structure rearranges; it is quarantined with stage "relax".

### `numerical_hessian(atoms, charge, mult, h=0.005)` — L59
- **Does:** `3N × 3N` Hessian in eV/Å² by central differences of analytic xTB forces:
  `H[i,j] = −(F_j(x_i+h) − F_j(x_i−h)) / 2h`, then symmetrised.
- **Cost:** 6N single points (the dominant cost of the dataset build).
- **Checked by:** `::test_hessian_symmetric_and_matches_ase_vibrations` (independent check
  against ASE `Vibrations` frequencies).

### `normal_modes(atoms, hessian)` — L83
- **Does:** mass-weights (`H_ij/√(m_i m_j)`), diagonalises, drops the 6 eigenvalues closest
  to zero (translations and rotations; all molecules are non-linear), returns
  `omega [3N−6]` (ASE units; negative sign marks an imaginary mode) and `modes [3N−6, N, 3]`
  (unit vectors in mass-weighted coordinates).
- **Checked by:** same test (shape `(6,)` and `(6,4,3)` for CH₂O, all ω > 0 at a minimum).

### `normal_mode_sample(atoms, omega, modes, T, rng, omega_floor_cm=100.0)` — L102
- **Does:** draws each mass-weighted mode coordinate `q_k ~ N(0, kT/ω_k²)` (classical
  harmonic Boltzmann distribution), with ω floored at 100 cm⁻¹, and displaces
  `Δx = Σ_k q_k e_k / √m`.
- **Why:** each mode then carries kT/2 potential energy on average; the floor stops soft or
  imaginary modes from producing huge displacements.
- **Checked by:** `::test_normal_mode_sampling_has_harmonic_energy`.
- **Unit trap:** ASE angular frequency ↔ ħω in eV via `S = ħ·1e10/√(e·amu)`; the floor is
  converted with this factor. If displacements look absurd, print `w` in cm⁻¹ first.

### `md_snapshots(atoms, charge, mult, T, n_steps, n_frames, timestep_fs, seed)` — L124
- **Does:** Langevin NVT MD in one state (friction 0.01/fs, centre of mass fixed), returns
  `n_frames` frames at steps `n_steps/n_frames, 2·n_steps/n_frames, …`.
- **Checked by:** `::test_md_reproducible_and_finite` (same seed → same frames).

### `sample_and_label(smiles, mol_id, seed=0, recipe=None, outcome=None)` — L152
- **Does:** the whole recipe for one molecule. The inner `quarantine(stage, reason, state)`
  (L165) records any failed stage; the rest of the molecule continues. All geometries are
  labelled in all three states with `source`, `source_state`, `geom_id`.
- **Checked by:** `::test_sample_and_label_counts_and_provenance`.
- **If it breaks:** count records per `source` in `outcome.labelled`; a missing block of
  6 geometries points at a failed relaxation for one state (see `outcome.quarantined`).

---

## 6. Dataset scripts (`scripts/`)

### `scripts/run_day5.py::main` — L37
Day-5 demonstration: carbazole, CBP and 2-phenylpyridine in three states at MMFF geometries,
plus Ir(ppy)₃, which is meant to fail at the structure stage and show the quarantine.
Writes `data/day5/{labelled.extxyz, quarantine.jsonl, summary.csv}`. Not part of the dataset.

### `scripts/build_molecule_list.py::main` (+ inner `keep`) — L24, L31
Enumerates, filters (`keep` splits candidates into kept and rejected-with-reason), selects
180 family molecules with seed 0, splits 144/18/18, adds 20 phenoxazines, and writes
`data/molecules.json` with split hashes and rejected candidates. Run once; the splits never change.

### `scripts/build_dataset.py`
- **`label_one(args)` — L30:** worker process for one molecule: `sample_and_label`, writes
  `<mol_id>.extxyz` through a `.tmp` file renamed last (the rename marks "done"), and the
  molecule's quarantine file. Returns `(mol_id, n_labelled, n_quarantined, seconds)`.
- **`sha256(path)` — L49:** file hash for the manifest.
- **`merge(data, molecules, wall_s)` — L53:** reads every molecule file, removes exact
  duplicate structures (same hash; rigid molecules give the same MMFF conformer twice) and
  lists them, writes `data/splits/*.extxyz`, `data/quarantine.jsonl` and `data/manifest.json`
  (counts per split and state, file hashes, versions, recipe, wall time).
- **`main()` — L112:** resumable parallel stage 1 (`ProcessPoolExecutor`, molecules whose
  file exists are skipped) then `merge`. `--merge` runs only the merge.
- **If it breaks:** a crashed worker leaves only a `.tmp` file; delete it and rerun the same
  command. `OMP_NUM_THREADS` is set per worker from `--threads`; workers × threads should not
  exceed the logical CPUs.

### `scripts/check_dataset.py::main` — L21
Five checks printed as PASS/WARN: each geometry has three labels at identical coordinates;
no duplicate hashes; shortest distance > 0.75 Å; force outliers (|F| > 20 eV/Å); raw IE
positive (~10–14 eV) and T1–S0 positive at singlet minima.

---

## 7. `models/state.py`: states and the fixed energy offset

### Constants — L33
`STATES = (("singlet",0,1), ("cation",1,2), ("triplet",0,3))`, `STATE_NAMES`, `N_STATES = 3`,
`OFFSET_MODES = ("blind", "molecule", "element")`.

### `state_index(total_charge, total_spin)` — L41
- **Does:** maps per-molecule (charge, multiplicity) to 0/1/2.
- **In / Out:** two float tensors `[G]` → long tensor `[G]`.
- **Why:** unknown states raise instead of silently becoming state 0 (an anion or a quartet
  would otherwise be trained as a singlet).
- **Checked by:** `test_models.py::test_state_index_maps_and_rejects_unknown`.
- **If it breaks:** `ValueError: unknown (charge, multiplicity)` prints the first offending
  pairs; check that the extxyz `total_spin` is the multiplicity, not S.

### `fit_offsets(element_counts, energies, states, mode)` — L61
- **Does:** least-squares fit of the fixed offset on the training set.
- **In:** `element_counts [n_struct, n_el]`, `energies [n_struct]` eV, `states [n_struct]`.
- **Out:** `(element_table [n_rows, n_el], state_constant [3])`; `n_rows = 3` for "element", else 1.
- **The three forms:**
  - blind (model A): `E ≈ Σ_atoms e[Z]`
  - molecule (default for Built-in, B, C): `E ≈ Σ_atoms e[Z] + δ[state]`, `δ[singlet] = 0`
  - element (Brief's original form): `E ≈ Σ_atoms e[state, Z]`
- **Why (DL 3):** vertical IE and S–T gap are intensive (one value per molecule), so one
  constant per molecule fits them; the per-element form makes the gap grow with molecule
  size and missed cation energies by 12.4 eV vs 3.5 eV in the cloud test. Full data:
  δ_cation = 12.40 eV, δ_triplet = 2.98 eV, residual MAE 1.02 eV. `lstsq` returns the
  minimum-norm solution, so an absent element gets 0 instead of an error.
- **Checked by:** `::test_fit_offsets_recovers_known_tables` (all three modes recover planted tables exactly).

### `class StateOffset(torch.nn.Module)` — L107
- **`__init__(element_table, state_constant=(0,0,0))` — L117:** stores both as **buffers**
  (saved with the model, never trained, not counted as parameters).
- **`state_aware` (property) — L125:** True if the table has 3 rows or any δ ≠ 0. Used by
  `build_model` to refuse a state-aware offset for A and a blind one for the others.
- **`forward(node_attrs, node_state, graph_state, batch, num_graphs)` — L128:**
  `per_node = Σ_el node_attrs · table[row]` (`[n_nodes]`), summed per molecule with
  `index_add` (`[G]`), plus `δ[graph_state]` once per molecule. Out: `[G]` eV.
- **Checked by:** `::test_state_offset_picks_state_and_element` (also checks δ is added once
  per molecule, not per atom), `::test_offset_is_identical_across_state_aware_models`.
- **Physics note:** the offset depends on composition and state only, not positions, so it
  contributes nothing to forces.

---

## 8. `models/film.py`: model C (the project's own modification)

The equations (DL 2). For layer t = 1, 2, with node features `h_t` after MACE's
interaction and product blocks and the molecule's state s:

```
c(s)            = onehot(charge + 1, 3) ⊕ onehot(multiplicity, 4)            ∈ R^7
[a_t(s), b_t(s)] = W2_t · SiLU(W1_t · c(s) + b1_t) + b2_t                   (7 → 16 → n_γ + n_β)
γ_t(s)          = 1 + a_t(s)          one number per channel and irrep block
β_t(s)          = b_t(s)              one number per scalar (0e) channel only
h_t[c, m]       ← γ_t,c(s) · h_t[c, m] + β_t,c(s) · [l = 0]
```

Why equivariance survives: a rotation acts on the `m = −1, 0, 1` components of an l = 1
channel by a 3×3 matrix; multiplying all three by the same invariant γ commutes with that
matrix. A shift on a vector channel would not rotate with the molecule, so β is restricted
to scalars. γ and β do not depend on positions, so forces remain exactly −∂E/∂x.

**What the shapes really are in the production model (64 channels, max_L = 1).** MACE keeps
only scalars after the last layer, so the two FiLM layers differ (verified by building the model):

| | features h_t | dim | n_γ | n_β | FiLM net output | FiLM parameters |
|---|---|---|---|---|---|---|
| layer 1 | 64x0e + 64x1o | 256 | 128 | 64 | 192 | 3,392 |
| layer 2 | 64x0e | 64 | 64 | 64 | 128 | 2,304 |

Total 5,696 = 256,784 (C) − 251,088 (A), matching DL 5. **Consequence for the report:**
FiLM modulates vector (1o) channels in layer 1 only; layer 2 is scalar-only FiLM. The
DL 2/24 wording "FiLM acts on vector channels too" is true but should say "in the first layer".

### `state_features(total_charge, total_spin)` — L43
- **Does:** per-molecule 7-vector `onehot(charge+1, 3) ⊕ onehot(mult, 4)` (index 0 of the
  multiplicity one-hot is unused).
- **In / Out:** `[G]`, `[G]` → `[G, 7]` in the default dtype.
- **Why:** same encoding as the Built-in `embedding_specs` (charge offset 1, multiplicity as
  index), so Built-in and C see the state in the same form.
- **Checked by:** `test_models.py::test_state_features_encoding`
  (singlet `[0,1,0, 0,1,0,0]`, cation `[0,0,1, 0,0,1,0]`, triplet `[0,1,0, 0,0,0,1]`).
- **If it breaks:** "outside the FiLM encoding range" means charge ∉ {−1,0,1} or multiplicity ∉ {1,2,3}.

### `class FiLM(torch.nn.Module)` — L58
- **`__init__(irreps, in_dim=7, hidden=16)` — L65:** walks the e3nn layout. e3nn stores a
  block `mul × ir` as `mul` consecutive chunks of `2l+1` numbers, so for `64x0e+64x1o` the
  first 64 positions are scalars and positions 64–255 are 64 vectors of 3. It builds two
  index buffers: `gamma_index [irreps.dim]` (for every feature position, which γ it uses;
  the three components of a vector share one) and `beta_positions [n_β]` (positions of the
  0e channels). Then the network `Linear(7,16) → SiLU → Linear(16, n_γ+n_β)` with the
  **last layer's weight and bias zeroed**, so γ = 1, β = 0 at step 0 and C starts as plain MACE.
- **`forward(h, cond)` — L90:** `h [n_nodes, dim]`, `cond [n_nodes, 7]` →
  `out = net(cond) [n_nodes, n_γ+n_β]`; `gamma = 1 + out[:, :n_γ]`; `beta = out[:, n_γ:]`;
  `h * gamma[:, gamma_index]` (gather expands γ to every position); `shift` is zero except
  at `beta_positions`. Out `[n_nodes, dim]`.
- **Checked by:** `::test_film_is_identity_at_init` (exact equality at init),
  `::test_film_layer_equivariant_and_shifts_scalars_only` (random weights: `f(D h) = D f(h)`
  with a random Wigner-D matrix; with h = 0 the output is non-zero only on scalars).
- **If it breaks:** an equivariance failure after a change almost always means
  `gamma_index` no longer gives the same γ to all `2l+1` components, or β reached an l > 0
  position. Print `film.gamma_index[60:70]` and `film.beta_positions[-3:]` to check
  (the notebook does this).

### `class FiLMScaleShiftMACE(ScaleShiftMACE)` — L101
- **`__init__(film_hidden=16, **kwargs)` — L111:** builds a normal `ScaleShiftMACE`, refuses
  `embedding_specs` or ZBL (so C cannot accidentally also use the built-in embedding), and
  adds one `FiLM` per product block using that block's output irreps.
- **`forward(data, training=False, compute_force=True, ...)` — L119:** a copy of MACE 0.3.17's
  `ScaleShiftMACE.forward` reduced to the options used here, with one added line per layer:
  `node_feats = film(node_feats, cond)`. Step by step:
  1. `prepare_graph` → edge vectors `[n_edges,3]` and lengths `[n_edges,1]`; positions get
     `requires_grad` so forces can be taken.
  2. `e0` per molecule from MACE's own E0 (zero in this project; the offset lives in `StateOffset`).
  3. `node_embedding(node_attrs)` → `[n_nodes, 64]`; `spherical_harmonics(vectors)` →
     `[n_edges, 16]` (l ≤ 3); `radial_embedding` → `[n_edges, 8]` Bessel × cutoff.
  4. `cond = state_features(...)[batch]` → `[n_nodes, 7]` (graph → node broadcast).
  5. For each layer: `interaction` (message passing, returns features and skip connection
     `sc`), `product` (the symmetric tensor product of correlation order 3, plus `sc`), `film`.
  6. `readout` per layer → per-atom energy contributions; summed over layers;
     `scale_shift` applies `scale · x + shift` (scale = training force RMS, shift = mean
     per-atom residual after the offset); summed per molecule → `inter_e [G]`.
  7. `get_outputs` differentiates `inter_e` with respect to positions → `forces [n_nodes,3]`.
  Returns a dict with `energy`, `node_energy`, `interaction_energy`, `forces`, `node_feats`
  (both layers concatenated, `[n_nodes, 256+64]`) and unused entries (`virials`, `stress`, ...).
- **Why a copied forward instead of a hook:** MACE's forward has no insertion point between
  product and readout; copying it keeps the change to one visible line, and a test proves the
  copy is faithful.
- **Checked by:** `::test_film_model_equals_mace_at_identity` (with FiLM at identity, energies
  and forces equal MACE's own forward on a two-molecule batch in all three states), plus all
  whole-model tests in section 9, run with randomised FiLM weights.
- **If it breaks after a MACE upgrade:** the copied forward can drift from MACE's. Rerun
  `test_film_model_equals_mace_at_identity` first; if it fails, diff L119–192 against the new
  `mace/modules/models.py::ScaleShiftMACE.forward`. Keep mace-torch pinned at 0.3.17 for this project.

---

## 9. `models/factory.py`: the four models from one function

| kind | how the state enters | offset |
|---|---|---|
| A | not at all (plain `ScaleShiftMACE`) | blind |
| builtin | MACE's `embedding_specs` (charge, multiplicity, categorical, 16-dim each), added once to the scalar features before layer 1; no embedding readout | molecule |
| B | state one-hot (3) appended to `node_attrs` → reaches every element-dependent weight | molecule |
| C | FiLM after each layer (section 8) | molecule |

`BUILTIN_EMBEDDING_SPECS` (L32) is the same specification as `setup/check_builtin_embedding.py`.
Built-in is MACE's own feature and B is a simple input-level baseline; only C is Fernando's modification.

### `@dataclass ModelConfig` — L45 and `hidden_irreps()` — L60
- **Does:** all size settings shared by every model: 64 channels, max_L 1, 2 interactions,
  r_max 5 Å, 8 Bessel functions, polynomial cutoff 5, max_ell 3, correlation 3, readout MLP
  16x0e, radial MLP [64,64,64], FiLM hidden 16 (DL 1, 8). `hidden_irreps()` turns
  channels/max_L into e3nn irreps, e.g. `64x0e+64x1o`.

### `class StateConditioned(torch.nn.Module)` — L67
- **`__init__(kind, backbone, offset, config, z_list)` — L74:** stores the backbone, the
  offset and metadata.
- **`forward(data, training=False, compute_force=True)` — L83:**
  1. `graph_state = state_index(...)` `[G]`, `node_state = graph_state[batch]` `[n_nodes]`.
  2. `e_off = offset(...)` `[G]`, computed from the original 6-column `node_attrs`.
  3. Model B only: copies the dict (the caller's batch is not modified) and appends
     `onehot(node_state, 3)`, giving `node_attrs [n_nodes, 9]`.
  4. Calls the backbone; `energy = backbone energy + e_off`; also returns `offset_energy`.
- **Why:** one wrapper guarantees the offset is identical for Built-in, B and C (Brief
  section 3, fairness decision 1).
- **Checked by:** every test parametrised over `KINDS` in `test_models.py`:
  `test_rotation_invariance_and_force_equivariance`, `test_permutation_invariance`,
  `test_forces_match_finite_differences`, `test_state_dependence` (A gives one energy for all
  states; the others differ beyond the offset), `test_mixed_state_batch_equals_single`
  (checks the graph → node broadcast), `test_state_parameters_get_gradients`.

### `build_model(kind, config, z_list, offset, avg_num_neighbors, scale, shift)` — L102
- **Does:** validates (known kind; offset table width = number of elements; A must get a
  blind offset and the others a state-aware one), builds the common MACE arguments with
  MACE's E0 set to zero (the offset is counted once, in `StateOffset`), then the backbone
  for the kind, and wraps it in `StateConditioned`.
- **In:** `avg_num_neighbors` (normalises message sums), `scale` = training force RMS,
  `shift` = mean per-atom residual after the offset; all from `training_statistics`.
- **Checked by:** `::test_offset_is_identical_across_state_aware_models` (also checks the
  wrong offset raises and that MACE's internal E0 is zero).
- **If it breaks:** "model C needs a state-aware offset" means `make_offset` was called with
  the wrong kind or mode.

### `count_parameters(model)` — L136
Trainable parameters only (the offset buffers are excluded). Production values (DL 5):
A 251,088; Built-in 253,248; B 297,744; C 256,784. Checked by `::test_parameter_counts_reported`
(A < Built-in, A < C < B).

### `config_to_dict(config)` — L141
`dataclasses.asdict` wrapper, for JSON.

---

## 10. `models/data.py`: extxyz → graphs, and training statistics

All statistics come from the training split only (val/test never influence a model).

### `read_split(data_dir, split)` — L27
`ase.io.read(data/splits/<split>.extxyz, index=":")` → list of `Atoms` with labels in `info`/`arrays`.

### `ELEMENTS` and `z_table_from(atoms_list)` — L35, L37
Returns MACE's `AtomicNumberTable((1,6,7,8,9,16))`. Raises if a structure has another element;
warns if a table element never occurs (its fitted offset would be 0). Why: one fixed one-hot
for every model and split (DL 6).

### `to_graphs(atoms_list, z_table, r_max)` — L49
- **Does:** `Atoms` → MACE `Configuration` (reads `REF_energy`, `REF_forces`, `total_charge`,
  `total_spin` with MACE's default `KeySpecification`) → `AtomicData` graph with edges for
  every pair within `r_max` (5 Å).
- **If it breaks:** a model trained to zero error but predicting nonsense usually means a
  key was not read (e.g. energy stored as `energy` instead of `REF_energy`); check
  `graph.energy` and `graph.total_spin` on one graph (the notebook shows how).

### `loader(graphs, batch_size, shuffle, seed=0)` — L56
MACE's PyG-style `DataLoader` with its own seeded `torch.Generator`, so the shuffle order is
reproducible and can be saved in checkpoints. Each item is a `Batch`; `.to_dict()` gives the
dict the models take.

### `state_of(at)` — L62
State index of one `Atoms` from `info["total_charge"]`, `info["total_spin"]`.

### `training_statistics(train_atoms, z_table, train_graphs)` — L66
- **Does:** for every offset mode, fits the offset, the ScaleShift `shift` (mean per-atom
  residual after the offset) and the residual MAE; also `force_rms` (the ScaleShift `scale`),
  `avg_num_neighbors` (mean in-degree over all atoms) and `n_train`.
- **Out:** dict `{z_list, offsets{mode:{element_table, state_constant}}, shift{mode},
  offset_residual_mae_eV{mode}, force_rms, avg_num_neighbors, n_train}`. Saved in `config.json`.
- **Checked by:** `test_models.py::test_training_statistics_on_synthetic_data` (recovers a
  planted per-state element table; shift is 0 when the fit is exact).

### `make_offset(stats, kind, mode)` — L99
Returns `(StateOffset, shift)`: model A always gets "blind"; the others get `mode`
("molecule" in production), identical for all three. Raises if a state-aware model is asked
for "blind".

---

## 11. `models/training.py`: one loop for all four models

Why a custom loop (DL 4): B and C cannot be built from `mace_run_train`, and training two
models through the CLI and two through other code would make the procedure itself a
difference. Settings mirror MACE's CLI: Adam with AMSGrad, lr 0.01, ReduceLROnPlateau
(factor 0.8, patience 5, our choice), EMA 0.99, gradient clip 10, batch 10; loss weights
energy 1 : forces 10 (CLI 1 : 100). Stage Two from epoch 30 of 40: lr 1e-3, weights
100 : 10 (DL 11).

### `loss_fn(out, batch, w_energy, w_forces)` — L35
```
L = w_E · mean_molecules( ((E_pred − E_ref) / N)^2 ) + w_F · mean_components( (F_pred − F_ref)^2 )
```
Out: `(loss, e_term, f_term)`; the two terms are detached for logging. Per-atom energy
errors keep large molecules from dominating.

### `evaluate(model, data_loader)` — L42
- **Does:** energy MAE (meV and meV/atom) and force MAE/RMSE (meV/Å), per state and "all".
- **Note:** needs autograd for forces, so it must not run inside `torch.no_grad()`.
- **Checked by:** the independent re-implementation `evaluation.per_state_errors`; the two
  agree to 1e-6 meV/atom on the real runs (DL 12).

### `peak_rss_mb()` — L76 and `environment_record(threads)` — L81
Peak resident memory (Linux `ru_maxrss` is KiB → MB) and a dict of package versions, CPU
model, logical CPUs, RAM, threads and dtype, written to `config.json` (project rule: record
versions, CPU and RAM).

### `class Trainer` — L105
- **`__init__(...)` — L109:** optimiser, scheduler, EMA copy (`AveragedModel` with
  `get_ema_multi_avg_fn(0.99)`), counters and the Stage Two settings.
- **`save(name)` — L130:** writes model, EMA, optimiser, scheduler, epoch, best validation
  loss, time, Stage Two state and both RNG states to `name.tmp`, then `os.replace` (atomic:
  a power cut leaves the previous checkpoint intact; DL 9).
- **`try_resume()` — L146:** loads `last.pt` if present and restores everything, including
  the shuffle generator, so a resumed run continues the same data order.
- **`train_epoch()` — L166:** for each batch: zero grads → forward with forces → loss →
  backward (this differentiates through the force computation, i.e. second derivatives) →
  clip → step → EMA update. Returns mean loss, mean energy and force terms, seconds.
- **`enter_stage_two(log)` — L186:** sets lr 1e-3 and weights 100 : 10, resets the plateau
  tracker and `best_val` (the validation loss changes definition with the weights, so the
  best model is chosen among Stage Two epochs only).
- **`fit(max_epochs, max_hours=None, log)` — L200:** per epoch: switch to Stage Two if due,
  train, evaluate the **EMA** model on validation, `val_loss = w_E·(E MAE/atom)² + w_F·(F RMSE)²`
  (eV units), scheduler step, save `best_model.pt` (EMA weights) if improved, save `last.pt`,
  append a row to `log.jsonl`, print one line (`*` marks a new best).
- **Checked by:** no unit test for the loop itself; checked by the cloud test of the stage
  switch and resume (DL 11) and by the pilot resume after the power cut (DL 10).
- **If it breaks:**
  - loss `nan`: run with `--limit 50 --epochs 1` and print `loss_fn` terms per batch; check
    for a structure with huge forces (`check_dataset.py` item 4).
  - resume does nothing: `last.pt` is read from `--run_dir`; a different directory starts fresh.
  - memory: peak 3.7 GB per run at batch 10; lower `--batch_size` only for debugging, never
    for a compared run.

---

## 12. `models/io.py`

### `load_run(run_dir, dtype=None, weights="best_model.pt")` — L21
- **Does:** rebuilds a trained model from `config.json` (kind, size, element list, frozen
  offset, scale, shift) and loads `best_model.pt` (or the `model` entry of `last.pt`).
  Nothing is re-fitted. `dtype="float64"` converts float32 weights for MD.
- **Out:** `(model in eval mode, config dict)`.
- **Side effect:** sets `torch.set_default_dtype` globally.
- **Checked by:** `test_eval.py::test_load_run_reproduces_trained_model` (save as `train.py`
  does, reload, identical predictions to 1e-10).
- **If it breaks:** `Missing key(s) in state_dict` means `ModelConfig` in `config.json` does
  not match the code (e.g. a field added since training); `Unexpected key(s)` with `films.`
  means a C checkpoint is being loaded as another kind.

---

## 13. `models/evaluation.py`

### `predict(model, atoms_list, z_table, r_max, batch_size=50)` — L28
Energies `[n]` eV and a list of `[N_i, 3]` force arrays, in input order (`shuffle=False`;
`ptr` splits the batch's forces per molecule).

### `per_state_errors(atoms_list, e_pred, f_pred)` — L43
Per state and "all": `n`, energy MAE (meV, meV/atom), force MAE and RMSE (meV/Å, over
components). Uses `info["state"]`. Checked by `test_eval.py::test_per_state_errors_known_values`.

### `derived_quantities(atoms_list, e_pred)` — L69
- **Does:** groups structures by `(mol_id, geom_id)`; for groups with all three states at
  identical coordinates computes `IE = E_cation − E_singlet` and `ΔE_ST = E_triplet − E_singlet`
  for reference and prediction; reports MAE, RMSE and mean signed error (meV), the reference
  mean and range, and counts of used and skipped groups.
- **Why:** same-geometry differences are exact label differences; the raw GFN2 IE is about
  4.8 eV above experiment, so only model-vs-xTB errors are reported (DL 12). Model A predicts
  0 for both, so its error is the full gap, reported as is.
- **Checked by:** `::test_derived_quantities_exact_and_state_blind`, `::test_derived_quantities_skips_incomplete_or_moved_groups`.

### `mean_std(values)` — L107 and `flatten(d, prefix="")` — L114
Mean and sample standard deviation (ddof = 1; nan for one seed), and nested dict → dotted
keys with numbers only, used to average every metric over seeds. Checked by `::test_mean_std_and_flatten`.

---

## 14. `models/md.py`: NVE stability tests

### `class StateModelCalculator(Calculator)` — L42
- **`__init__(model, z_table, r_max, charge, multiplicity)` — L50:** fixes the state once.
- **`calculate(...)` — L55:** copies the atoms, writes `total_charge`/`total_spin` into
  `info`, builds one graph and one-graph batch, runs the model, stores `energy` (float eV)
  and `forces` (`[N,3]` eV/Å, float64). Rebuilds the graph each step, so neighbour lists
  follow the motion.
- **Checked by:** `test_eval.py::test_calculator_matches_model_and_finite_differences`
  (same numbers as `predict`; forces match finite differences of the calculator's energy;
  three states give three energies).

### `bond_graph(atoms, factor=1.25)` — L66
Boolean `[N,N]` adjacency: bonded if `d_ij < 1.25 (r_cov,i + r_cov,j)` (ASE covalent radii).

### `check_event(atoms, ref_bonds, e_tot, e0, min_dist=0.6, max_de=1.0)` — L75
First unphysical event in a frame, in this order: `nan`, `close_contact` (< 0.6 Å),
`bond_change` (adjacency differs from the start), `energy_blowup` (|E_tot − E_tot(0)| > 1 eV);
else `None`. Checked by `::test_events_bond_break_and_close_contact`.

### `drift_per_atom(t_ps, e_tot, n_atoms)` — L91
Slope of a straight-line fit of E_tot(t), in meV/atom/ps. Checked by `::test_drift_fit`.

### `run_nve(atoms, calc, temperature_K=300, dt_fs=0.5, total_ps=10, log_every=20, seed=0)` — L99
- **Does:** Maxwell–Boltzmann velocities (seeded), removes centre-of-mass momentum and
  rotation, velocity Verlet; every `log_every` steps records energies and checks events;
  stops at the first event.
- **Out:** dict with `stable`, `event`, `time_to_event_ps`, `simulated_ps`,
  `drift_meV_per_atom_ps` (stable runs only), `e_tot_rms_meV_per_atom`,
  `mean_temperature_K`, `wall_s` and the time series.
- **Defaults vs protocol:** the function defaults (300 K, 0.5 fs) are the original values;
  the protocol used (600 K initial, 1 fs, 10 ps; DL 16–17) is passed in by `scripts/nve.py`.
- **Checked by:** `::test_nve_harness_conserves_energy_with_emt` (independent check with ASE
  EMT on a Cu₁₃ cluster: stable, small drift, mean T ≈ half the initial T).
- **Small bias to state in the report:** `mean_temperature_K` divides by 3N degrees of freedom
  (`1.5 N k_B`), while 6 are removed (momentum and rotation), so it reads low by a factor
  (3N−6)/3N: about 7% for a 30-atom molecule, 4% for 50 atoms.

---

## 15. Model scripts (`scripts/`)

### `train.py`
- **`sha256(path)` — L32**, **`jsonable(x)` — L36** (numpy arrays → lists for JSON).
- **`main()` — L42:** parse flags → set threads, dtype, seeds → read the four splits →
  `z_table_from` → `to_graphs` → `training_statistics` → `make_offset` → `build_model` →
  write `config.json` (args, size, stats, split hashes, environment). If `config.json`
  already exists, only `--epochs`, `--max_hours`, `--threads` may differ, otherwise it stops
  (protects against resuming with different settings). Then `Trainer`, `try_resume`, `fit`,
  reload `best_model.pt`, evaluate val/test/held-out, write `results.json`.
- **Trap:** `--dtype` defaults to float64; the production runs used float32 through
  `run_queue.sh`. Pass `--dtype float32` for anything you want to compare with them.
- **Debug run:** `python -u scripts/train.py --model C --limit 50 --epochs 2 --dtype float32 --run_dir runs/debug_C`.

### `run_convergence.sh`
Convergence check (DL 28): Built-in and C, seed 0, 80 epochs with Stage Two from epoch 61
(`--stage_two_start 60`), everything else as `run_queue.sh`. Writes new directories
`runs/conv80_<model>_L1_s0`, so the main runs are never touched; resumable and skips finished
runs like the queue. Results: `models/convergence80/FINDINGS.md` in the project files.

### `run_queue.sh`
Runs the 12 production runs in order (seed 0 of C, A, Built-in, B; then seeds 1, 2) with
identical settings; skips runs with `results.json`; resumes runs with `last.pt`; stops at the
first failure. Restart = run the same `nohup` line.

### `time_models.py`
- **`time_steps(model, batches, n_warm=3)` — L29:** times full training steps (forward,
  forces, backward, optimiser) after 3 warm-up steps; returns median and mean seconds.
- **`main()` — L44:** for every combination of model × max_L × channels × dtype × threads,
  builds the model on statistics of 400 training structures and extrapolates to one epoch
  (validation estimated as 1/3 of a training step per batch, a rough heuristic) and to 40
  epochs. Writes `runs/timing.json` (DL 7).

### `evaluate.py`
- **`evaluate_run(run_dir, data_dir, splits, cache, z_cache)` — L39:** `load_run`, then
  `predict`, `per_state_errors`, `derived_quantities` on each split.
- **`fmt(ms, digits)` — L59:** "mean ± std" (or just the mean for one seed).
- **`summarise(evals, splits)` — L65:** groups by model, averages every flattened metric
  with `mean_std`, writes the Markdown tables (cost, per-state E/F, same-geometry gaps).
- **`main()` — L108:** finds `runs/{A,builtin,B,C}_L1_s*` (the pilot `pilot_C_L1_s0` does not
  match), evaluates or reuses `results/eval/<run>.json`, warns if split hashes differ, writes
  `results/summary.{json,md}`.

### `nve.py`
- **`start_geometries(atoms_list)` — L39:** `{mol_id: {state: Atoms}}` for the xTB minimum of
  each state labelled in that state (`source == "min"` and `source_state == state`); keeps
  molecules with all three.
- **`main()` — L49:** `load_run(dtype="float64")`; picks `--n_test` and `--n_heldout`
  molecules from one fixed seeded permutation per split (raising the numbers later only adds
  molecules; DL 25); for each molecule and state runs `run_nve` with velocity seed
  `seed + state index`, writes one JSON per trajectory (resumable), then a summary per state
  and split.

---

## 16. Test map

Run everything from the repository root with the env active: `pytest -q` (about 70 tests,
a few minutes; the xTB tests are the slowest). Run one file or one test with
`pytest -q tests/test_models.py::test_film_is_identity_at_init`. Add `-x` to stop at the
first failure and `--pdb` to drop into the debugger there.

| File | What it protects |
|---|---|
| `tests/test_xtb_pipeline.py` | structures, spin parity, xTB forces = −∇E, rotation, hashes, quarantine |
| `tests/test_fragments.py` | enumeration, ring-N rule, filters, reproducible disjoint splits, held-out scaffold separation |
| `tests/test_sampling.py` | relaxation, Hessian vs ASE Vibrations, harmonic sampling energy, MD reproducibility, provenance counts |
| `tests/test_models.py` | states, offsets, FiLM identity and equivariance, C = MACE at identity, invariance, equivariance, permutation, finite-difference forces, state dependence, mixed batches, gradients reach state parameters, parameter order, identical offsets |
| `tests/test_eval.py` | error metrics, same-geometry gaps, seed statistics, drift, MD events, NVE harness (EMT), calculator, `load_run` round trip |
| `dft_check/test_dft_check.py` | 12 tests: export selection and XYZ round trip, open-shell guess electron counts, water IE within 12.0–13.2 eV (independent physical check), singlet-orbital guess reaches the same triplet as the default guess, the no-dispersion variant differs only by the D3 energy, statistics on known numbers, ranks with ties, flags, end-to-end comparison, stability replacement. Needs PySCF and pyscf-dispersion, so it is **not** in the CI run; run it with `cd dft_check && OPENBLAS_NUM_THREADS=1 pytest -q test_dft_check.py` (about 10 s). |

Small test models use 8 channels, max_ell 2, correlation 2 and float64, so tolerances can be
1e-9; the checks do not depend on size. Model C is always tested with **randomised** FiLM
weights, otherwise its symmetry tests would only test MACE.

---

## 17. Debugging playbook

**Start small.** Almost every problem reproduces on one molecule or one batch. The notebook
shows how to build a batch from a single `Atoms` and call each piece separately.

**Print shapes, not values.** A one-liner that helps everywhere:
```python
for k, v in batch.items():
    print(k, tuple(v.shape) if hasattr(v, "shape") else v)
```

**Use the debugger.** Put `breakpoint()` on the line before the failure, run the script
normally, then `p tensor.shape`, `n` (next line), `s` (step into), `c` (continue). In
pytest use `--pdb`.

**Symmetry check in four lines** (after any change to a model):
```python
R = scipy.spatial.transform.Rotation.random(random_state=0).as_matrix()
e, f = energy_forces(model, [at])
rot = at.copy()
rot.positions = at.positions @ R.T
e_r, f_r = energy_forces(model, [rot])
print(abs(e_r - e).max(), abs(f_r - f @ R.T).max())  # both ~1e-12 in float64
```

**Forces = −∇E check:** finite differences with h = 1e-5 Å in float64 (see
`test_forces_match_finite_differences`); in float32 use h ≈ 1e-3 and expect ~1e-3 agreement.

**Common errors and where they come from:**

| Message | Likely cause | Where to look |
|---|---|---|
| `unknown (charge, multiplicity) in batch` | a structure with another state, or `total_spin` stored as S | `state_index`; the extxyz header |
| `elements [...] not in (1, 6, 7, 8, 9, 16)` | new molecule with Cl, Br, Si ... | `ELEMENTS` in `models/data.py` (changing it changes every model) |
| `charge or multiplicity outside the FiLM encoding range` | anion or quartet passed to C | `N_CHARGE_CLASSES`, `N_MULT_CLASSES` in `film.py` |
| `model X needs a state-blind/state-aware offset` | wrong kind/mode pair | `make_offset` call |
| `config.json exists with different settings` | resuming with other flags | use a new `--run_dir` |
| `Missing key(s) in state_dict` | config and code disagree | `ModelConfig` fields vs `config.json` |
| `RuntimeError: element 0 of tensors does not require grad` | evaluation under `torch.no_grad()` | remove it; forces need autograd |
| `e3nn` import error or segfault at import | `e3nn.o3` imported before `mace` | import order |
| results differ between two machines by ~1e-6 | float32 and thread count | expected; compare in float64 |

---

## 18. How to make common changes safely

| Change | Files to touch | Tests to rerun | Log it? |
|---|---|---|---|
| FiLM hidden width | `ModelConfig.film_hidden` or `--film_hidden` (add the flag to `train.py`) | `test_models.py` | yes (DL) |
| FiLM only on scalars, or only in layer 1 | `FiLM.__init__` (γ index) or `FiLMScaleShiftMACE.__init__` | FiLM tests + whole-model tests | yes |
| Add a fourth state (e.g. anion) | `STATES` in both `state.py` and `xtb_pipeline.py`, `N_CHARGE_CLASSES`/`N_MULT_CLASSES`, `BUILTIN_EMBEDDING_SPECS`, data | everything; new labels needed | yes |
| Different offset form | `--offset element` already exists | `test_fit_offsets_recovers_known_tables` | yes |
| New model kind | `KINDS`, a branch in `build_model`, `ORDER`/`LABEL` in `evaluate.py`, `RUNS` in `run_queue.sh` | add the kind to the parametrised tests | yes |
| Upgrade mace-torch | `environment.yml` | `test_film_model_equals_mace_at_identity` first | yes |

Project rules that apply to every change: same splits, seeds and budget for every compared
model; a test or independent check before results count; a row in `DECISIONS_LOG.md`.

---

## 19. Things noticed while writing this guide

None of these changes a reported number; they are worth knowing and, where marked, stating.

1. **FiLM on vectors happens in layer 1 only** (section 8). Worth stating in the report's
   Methods so that "FiLM also acts on vector channels" is precise.
2. **NVE mean temperature reads 4–7% low** because it uses 3N instead of 3N−6 degrees of
   freedom (section 14). The same for every model, so the comparison is unaffected; mention
   it beside the temperatures or correct it in the summary.
3. **Two definitions in the validation loss:** energy enters as MAE per atom squared, forces
   as RMSE squared (`Trainer.fit`). It only selects the best epoch and is the same for all
   models; it is not the training loss.
4. **Defaults that differ from the production settings:** `train.py --dtype` (float64 vs
   float32 used), `run_nve` (300 K / 0.5 fs vs 600 K / 1 fs passed by `nve.py`). Always
   use `run_queue.sh` / `nve.py` settings when reproducing.
5. **`load_run` changes the global default dtype**; in a notebook, call
   `torch.set_default_dtype(...)` again afterwards if you build other models.

---

## 20. `dft_check/`: the DFT spot check of the xTB labels (PySCF)

**What it is.** A check of the reference labels, not of the models (DL 29, 29a, 30, 30a in the
project's decisions log; findings in `dft_check/FINDINGS.md`). For all 18 test molecules and all
20 held-out phenoxazines, at each molecule's GFN2-xTB singlet minimum, it computes the vertical
IE and S–T gap with one DFT method and compares them with the xTB values at the same geometry.
The models stay trained on, and compared against, xTB; nothing here is "DFT accuracy".

**Method in one line.** ωB97X-D3(BJ)/def2-SVP, density fitting with def2-universal-jkfit, RKS
for the singlet, UKS for the cation and triplet (ΔSCF: two separate SCF solutions, energy
difference), open shells started from the singlet orbitals, internal stability analysis of
every open-shell solution.

**The physics in four equations** (energies are total SCF energies at one fixed geometry R):

```
IE_vert(R) = E_UKS[N−1 electrons, M = 2](R) − E_RKS[N electrons, M = 1](R)
ΔE_ST(R)   = E_UKS[N electrons, M = 3](R)   − E_RKS[N electrons, M = 1](R)
⟨S²⟩_exact = S(S+1) = 0.75 (doublet), 2.00 (triplet);  spin contamination = ⟨S²⟩ − ⟨S²⟩_exact
error      = xTB − DFT;  shift = mean(error);  scatter = mean|error − shift|
```

**Running environment.** The production run was on a 4-core JupyterHub server with PySCF 2.13.
Locally, `pip install pyscf pyscf-dispersion` in the `mace-cs` environment is enough (tested in
the cloud with PySCF 2.15.1 beside torch 2.15 and mace-torch 0.3.17). Always set
`OPENBLAS_NUM_THREADS=1` **before** NumPy is imported: PySCF parallelises with OpenMP, and a
second BLAS thread pool inside it made the run 2.7× slower.

Repository layout: the four scripts and the test file sit directly in `dft_check/`; stored
results are in `dft_check/results/` (`dft/`, `stability/`, `xtb_reference.json`, `comparison/`,
`comparison_before_stability/`, logs).

### 20.1 `export_dft_inputs.py` (runs in `mace-cs`, seconds)

#### `sha256(path)` — L34
File hash of the source split, stored in `xtb_reference.json` so the comparison traces to the data.

#### `select_singlet_minima(frames)` — L38
- **Does:** keeps records with `source == "min"` and `source_state == "singlet"`, groups them by
  molecule, and returns one entry per molecule with symbols, positions and the xTB energy of
  each of the three states.
- **In / Out:** list of `Atoms` from a split file → `{mol_id: {mol_id, smiles, geom_id, symbols,
  positions [N][3] Å, xtb_energy_eV {singlet, cation, triplet}}}`.
- **Why:** the singlet minimum is one well-defined geometry per molecule that every model also
  saw labelled in all three states; checking that the three records share coordinates (to 1e-8 Å)
  guarantees the xTB gaps are true same-geometry differences.
- **Checked by:** `test_dft_check.py::test_select_singlet_minima_picks_min_records_and_gaps`,
  `::test_select_singlet_minima_rejects_mismatched_geometry`.
- **If it breaks:** "no singlet-minimum label for [...]" means a relaxation of that molecule was
  quarantined during the dataset build; look it up in `data/quarantine.jsonl`.

#### `write_xyz(path, entry, split)` — L73
Plain XYZ; the comment line is JSON (`mol_id`, `smiles`, `geom_id`, `xtb_energy_eV`, `split`),
coordinates with 10 decimals. Checked by `::test_xyz_round_trip` (with `read_xyz`).

#### `main()` — L82
For each `--splits` file: select, write `<out>/xyz/<mol_id>.xyz`, collect xTB IE and S–T gap
per molecule; write `<out>/xtb_reference.json` with the source hashes.

### 20.2 `dft_single_points.py` (runs with PySCF; minutes per molecule)

Constants: `HARTREE_TO_EV = 27.211386245988` (CODATA 2018, same as ASE), `STATES` as in the
dataset (name → charge, multiplicity).

#### `read_xyz(path)` — L45
- **Out:** `(symbols: list[str], coords [N,3] Å, meta: dict)`; the comment line is parsed as
  JSON, `mol_id` defaults to the file name. Raises if the atom count does not match line 1.

#### `build_molecule(symbols, coords, charge, mult, basis, verbose=3)` — L64
PySCF `gto.M(...)` in Å. **Unit and convention trap:** PySCF's `spin` is 2S = number of unpaired
electrons = multiplicity − 1, not the multiplicity (MACE's `total_spin` *is* the multiplicity).
`mol.nelectron` = ΣZ − charge; `mol.nao_nr()` = number of basis functions (231 for the 21-atom
test_009 in def2-SVP).

#### `make_scf(mol, xc, dispersion, density_fit)` — L77
- **Does:** `dft.RKS` if `mol.spin == 0`, else `dft.UKS`; functional `wb97x-d3bj`; `conv_tol = 1e-9` Eh;
  density fitting with `def2-universal-jkfit` (approximates the four-centre Coulomb and exchange
  integrals with three-centre ones; much faster, errors far below the effects measured here).
- **The functional name:** in PySCF `"wb97x-d3bj"` is ωB97X-V's exchange–correlation part
  without its VV10 non-local term, plus D3(BJ) from `pyscf-dispersion`. `"wb97x-d"` is not
  supported. With `dispersion=False` the same functional runs as `xc = "wb97x-v"`, `nlc = False`.
- **Why the no-dispersion variant is safe:** D3(BJ) depends only on the geometry, not on charge
  or spin, so it is the same number in all three states and cancels exactly in the IE and S–T gap.
- **Checked by:** `::test_no_dispersion_variant_differs_only_by_d3_energy`.

#### `open_shell_guess(singlet_mo, n_electrons, mult)` — L92
- **Does:** builds a UKS starting density from the converged singlet orbitals C (`[n_ao, n_mo]`):
  `n_α = (n_el + n_unpaired)/2`, `n_β = n_el − n_α`, `D_σ = C · diag(occ_σ) · Cᵀ`. For the cation
  the singlet HOMO is emptied in β; for the triplet the β HOMO electron moves to the α LUMO.
- **Out:** `ndarray [2, n_ao, n_ao]` (α and β densities).
- **Why:** PySCF's default atomic (minao) guess made a triplet oscillate for more than 18 minutes
  in the cloud test; the singlet orbitals are already the right shape.
- **Checked by:** `::test_open_shell_guess_has_right_electron_counts` (tr(D_σ S) = n_σ for the
  water triplet 6/4 and cation 5/4), `::test_singlet_orbital_guess_reaches_same_triplet_as_default_guess`.
- **Caveat:** a good guess finds *a* solution quickly, not necessarily the lowest one; that is
  what the stability check is for (20.3).

#### `run_state(symbols, coords, state, basis, xc, dispersion, density_fit, use_gpu, verbose=3, singlet_mo=None, diis_cycles=50)` — L112
- **Does:** one SCF. DIIS for at most 50 cycles; if not converged, the second-order (Newton)
  solver continues from the last density for up to 50 more. Computes ⟨S²⟩ for open shells.
- **Out:** dict with `energy_Eh`, `energy_eV`, `dispersion_Eh`, `converged`, `guess`,
  `diis_cycles`, `second_order_fallback`, `s2`, `s2_exact`, `spin_contamination`, `n_ao`,
  `n_electrons`, `wall_s`, and `_mo_coeff` (singlet only, kept in memory for the open-shell
  guess, never written to JSON).
- **Checked by:** `::test_water_vertical_ie_is_physical` (independent check: water's experimental
  vertical IE is 12.6 eV; this method lands within 12.0–13.2 eV, ⟨S²⟩ within 0.05).
- **Production facts:** 114/114 converged; 4 triplets needed the Newton fallback; about 80 s per
  state for a 21-atom molecule on 4 cores.

#### `environment(use_gpu)` — L182 and `gpu_available()` — L212
Records PySCF/NumPy/Python versions, host, CPU, OpenMP threads, GPU and whether
`pyscf-dispersion` is importable (project rule: record versions). `gpu_available` returns True
only if CuPy and GPU4PySCF import and a GPU is visible; the run used the CPU.

#### `main()` — L222
For each XYZ: works out which states are still missing (`<mol_id>_<state>.json` absent), always
(re)computes the singlet first if an open shell is missing (its orbitals are the guess), runs the
states, writes each JSON through a `.tmp` file renamed last (a partial file never counts as done).
Resumable: rerun the same command. Refuses to run `wb97x-d3bj` without `pyscf-dispersion`
unless `--no-dispersion` is given.

### 20.3 `stability_check.py`

#### `check(symbols, coords, state, singlet_mo, basis, xc, max_rounds)` — L27
- **Does:** reconverges the open shell exactly as `run_state` does (same guess, DIIS then Newton),
  then up to `max_rounds` times: PySCF's internal stability analysis (`mf.stability(return_status=True)`
  looks for an orbital rotation, within UKS, that lowers the energy); if unstable, restarts the
  SCF from the rotated orbitals.
- **Out:** `E_initial_Eh`, `E_final_Eh`, `lowering_meV`, `stable_per_round`, `stable_at_end`,
  `converged`, `s2_final`.
- **Why:** an SCF can converge to a saddle point. Here 14 of 38 UKS triplets were saddle
  points, lowered by 8–285 meV; all 38 cations were stable. The final numbers use the stable
  energies.
- **Checked by:** `compare_dft_xtb.apply_stability` refuses a stability file whose
  `E_initial_Eh` does not reproduce the main run (all matched to 6e-10 Eh); the cloud test on
  test_009's triplet found the same 20 meV lowering as the production run.

#### `main()` — L58
For each XYZ and each requested open-shell state: singlet first (guess), then `check`, one
`<mol_id>_<state>_stability.json` per state, resumable. Much slower than the single points
(each stability analysis solves an eigenvalue problem over orbital rotations): about 20 h for
all 76 open shells on 4 cores.

### 20.4 `compare_dft_xtb.py` (NumPy only; seconds)

#### `load_dft(results)` — L40
`{mol_id: {state: record}}` from every JSON in the results folder.

#### `apply_stability(dft, stability, tol_Eh=1e-5)` — L48
Replaces each open-shell energy by `E_final_Eh`, keeps the old value as
`energy_Eh_first_solution`, updates ⟨S²⟩; raises `ValueError` if `E_initial_Eh` differs from the
main result by more than `tol_Eh` (not the same calculation). Returns notes for states lowered
by more than 0.05 meV. Checked by `::test_apply_stability_replaces_energy_and_checks_identity`.

#### `rankdata(x)` — L79
Average ranks with ties sharing the mean rank, as `scipy.stats.rankdata`; written out so the
script needs only NumPy on the server. Checked by `::test_rankdata_ties`.

#### `stats(xtb, dft)` — L91
Over molecules, for `error = xtb − dft` (eV in, meV out): `MSE` (mean signed = the shift), `MAE`,
`RMSE`, `MAE_shift_removed` (= mean |error − shift|, the scatter around a constant offset),
Pearson r and Spearman ρ (Pearson r of the ranks), the latter only for n ≥ 3 and non-constant
data. Checked by `::test_stats_on_known_numbers`.

#### `build_table(reference, dft, s2_tol)` — L112
One row per molecule with all three DFT states: xTB and DFT IE and S–T gap, ⟨S²⟩ of cation and
triplet, stability lowerings, and `flags` (SCF not converged, still unstable, |⟨S²⟩ − exact| >
`s2_tol` = 0.1). Flagged molecules are kept and listed, never dropped. Checked by
`::test_build_table_flags_spin_contamination_and_skips_incomplete`.

#### `summarise(rows)` — L147
`stats` for IE and S–T for every combination of {all, unflagged} × {test, heldout_scaffold, any}.

#### `fmt(v, nd)` — L163, `write_markdown(path, rows, summary, method)` — L167, `parity_plot(path, rows)` — L205
Formatting, the Markdown summary and per-molecule table, and the two-panel parity plot (xTB vs
DFT with the line DFT + mean shift).

#### `main()` — L234
Load → optional `apply_stability` → table → summary → `per_molecule.csv`, `summary.json`,
`summary.md`, `parity.pdf`. Checked end to end by `::test_compare_end_to_end`. To reproduce the
final tables from the stored results:
```bash
python dft_check/compare_dft_xtb.py --reference dft_check/results/xtb_reference.json \
    --results dft_check/results/dft --stability dft_check/results/stability --out /tmp/cmp
```

### 20.5 Debugging the DFT runs

| Symptom | Likely cause | What to do |
|---|---|---|
| Very slow, CPU at 100% on all cores but little progress | nested OpenMP + OpenBLAS threads | set `OPENBLAS_NUM_THREADS=1` before starting Python |
| `SCF not converged` after 50 DIIS cycles | hard open shell (seen for 4 triplets) | the Newton fallback runs automatically; check `second_order_fallback` in the JSON |
| ⟨S²⟩ far above 0.75 or 2.0 | spin contamination, or a broken-symmetry solution | the comparison flags > 0.1; run `stability_check.py` for that state |
| Triplet energy changes after the stability check | the first solution was a saddle point | expected for 1 in 3 triplets here; use `--stability` in the comparison |
| `ValueError: E_initial ... does not match` | stability run used other geometry, basis or settings | rerun `stability_check.py` with the same XYZ and defaults |
| `pyscf-dispersion is not installed` | package missing | `pip install pyscf-dispersion`, or `--no-dispersion` (identical gaps) |
| `KeyError`/unknown functional for `wb97x-d` | not available in PySCF | use the default `wb97x-d3bj` |
| Energies differ from the stored JSON by ~1e-8 Eh | different machine or BLAS | expected; the gaps change by far less than 1 meV |

### 20.6 What the numbers mean (summary of FINDINGS.md)

xTB − DFT, stable solutions: vertical IE shift +4.36 eV (test) and +4.79 eV (held-out), scatter
260 and 85 meV, r 0.85 and 0.96; S–T gap shift −0.70 and −0.61 eV, scatter 244 and 93 meV,
r 0.55 and 0.81. The models' errors against xTB on the test set (IE 166–204, S–T 93–112 meV) are
smaller than the xTB–DFT scatter, so the labels, not the conditioning scheme, bound accuracy
against DFT; and because xTB tracks DFT *better* on the held-out phenoxazines, the models'
larger held-out errors come from transfer to a new scaffold, not from worse labels. Scope:
38 minima, one functional, a small basis without diffuse functions (DFT IEs probably 0.1–0.3 eV
low), ΔSCF triplets.
