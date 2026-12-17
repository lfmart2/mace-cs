# Foundation-model comparison on the DFT-check molecules

> **Status (December 17, 2026): complete.** Full write-up: [`report/report.pdf`](report/report.pdf)
> (version 1.0, 6 pages; LaTeX source and `figs.py` in [`report/`](report/)). Findings and caveats:
> [`FINDINGS.md`](FINDINGS.md). Full tables: [`results/comparison/summary.md`](results/comparison/summary.md).

A follow-up study, separate from the ablation (decisions log row 32). It does not change any
model or any result of the ablation. It asks one question: on the 38 molecules of the DFT spot
check (`dft_check/`), how close do published foundation MLIPs that take the total charge and
spin as input get to the DFT vertical gaps, compared with the GFN2-xTB labels our models were
trained on?

- **Models (used as published, no fine-tuning):**
  - MACE-OMOL-0, extra-large (ACEsuit; Academic Software License, academic non-commercial use).
    Uses the same built-in charge/spin embedding as the "Built-in" model of the ablation.
  - UMA small `uma-s-1p2p1`, task `omol` (Meta FAIR Chemistry; FAIR Chemistry License v1).
- **Both were trained on OMol25 (ωB97M-V/def2-TZVPD).** The reference here is
  ωB97X-D3(BJ)/def2-SVP, so part of every difference is the level of theory, not model error.
- **Molecules and geometries:** the 18 test and 20 held-out-scaffold molecules of `dft_check/`,
  each at its GFN2-xTB singlet minimum (`dft_check/inputs_all/xyz`). Same geometry for every
  state and every method.
- **Quantities:** vertical IE = E(cation, doublet) − E(singlet) and S–T gap =
  E(triplet) − E(singlet), each from single points.
- **Reference:** the stability-corrected DFT energies (`dft_check/results/dft` +
  `dft_check/results/stability`), loaded with the same code that made the DFT-check tables.

## Results

All 38 molecules, errors = model − DFT in meV. *Scatter* is the MAE left after removing the mean
signed error (MSE).

| Predictor | Vertical IE: MSE / MAE / max | Scatter | Pearson r | S–T gap: MSE / MAE / max | Scatter | Pearson r |
|---|---|---|---|---|---|---|
| **UMA** (small, `omol`) | −59 / **59** / 120 | 29 | 1.000 | −38 / **49** / 272 | 44 | 0.971 |
| **MACE-OMOL-0** (extra-large) | −209 / **281** / 4339 | 395 | 0.625 | −196 / **262** / 2323 | 279 | 0.422 |
| GFN2-xTB (training labels of the ablation) | +4588 / 4588 / 5063 | 254 | 0.933 | −654 / 654 / 1744 | 170 | 0.660 |

By split (MAE, meV):

| Predictor | IE test (18) | IE held-out (20) | S–T test (18) | S–T held-out (20) |
|---|---|---|---|---|
| UMA | 87 | 34 | 37 | 61 |
| MACE-OMOL-0 | 525 (median 81) | 61 | 283 | 244 |
| GFN2-xTB | 4363 | 4790 | 704 | 608 |

![Predicted against DFT vertical gaps](figures/parity.png)

*Predicted against DFT vertical gaps for the 38 molecules. GFN2-xTB is drawn after removing its
mean offset (+4.59 eV IE, −0.65 eV S–T); the foundation models are drawn as predicted.*

![Signed error per molecule](figures/errors.png)

*Signed error per molecule (T: test, H: held-out phenoxazine). Errors beyond ±1 eV are drawn at
the axis limit and labelled with their value.*

What the numbers say:

1. **UMA agrees closely and uniformly with the reference.** Every IE is 18–120 meV low; after
   that offset the scatter is 29 meV and the ordering is almost perfectly preserved. The two
   largest S–T errors (−272 and −239 meV) are N-(2-pyridyl)phenoxazines.
2. **MACE-OMOL-0 is accurate for most molecules but fails badly on a few.** IEs of four
   dibenzofuran and dibenzothiophene derivatives are 0.7–4.3 eV too low (test_009,
   4-fluorodibenzofuran: −4.34 eV), and two S–T gaps are 1.4–2.3 eV too low. These errors are
   smooth under small displacements, so they are systematic, not numerical noise. On the
   phenoxazines its S–T gaps are about 0.2 eV low and weakly correlated (r 0.36).
3. **Both are far closer to DFT than raw GFN2-xTB in absolute terms.** Only UMA also beats
   xTB's shift-corrected scatter on every metric.
4. **For the ablation:** a published model trained on DFT-level data comes within about 0.1 eV of
   the reference without seeing our data. This supports the DFT spot check's conclusion that
   the reference labels, not the conditioning architecture, set the ceiling for absolute accuracy
   here. It does not change any result of the ablation.
5. **Cost:** all 114 single points took 113 s (MACE-OMOL-0) and 79 s (UMA) on the laptop, against
   4.4 h of SCF time plus about 20 h of stability analysis for the DFT reference.

**Caveats.** OMol25's level of theory (ωB97M-V/def2-TZVPD) differs from the reference
(ωB97X-D3(BJ)/def2-SVP), so part of every difference is the method, not model error; this
measures agreement with one DFT method, not accuracy against experiment. Overlap between OMol25
and these fragments was not checked. 38 molecules, one geometry each, vertical gaps only (no
forces, adiabatic gaps or MD). UMA ran in single precision with fairchem's `batch` inference
settings, MACE-OMOL-0 in double precision.

## Files

| file | role |
|---|---|
| `predict_gaps.py` | single points in three states with `--backend mace-omol` or `--backend uma`; one JSON per molecule, resumable |
| `compare_foundation.py` | statistics against DFT for xTB and each model, tables, parity plot |
| `test_foundation_check.py` | 11 unit tests (NumPy + ASE) + 2 integration tests that run when the model is installed (gaps in a sensible range, permutation and rotation invariance) |
| `FINDINGS.md` | main numbers, observations and caveats |
| `report/` | separate short report, version 1.0 (LaTeX source, `figs.py`, figures, PDF) |
| `figures/` | PNG copies of the report figures, shown above |
| `UMA_SETUP_GUIDE.md` | step-by-step setup of the separate UMA environment and the Hugging Face access |
| `results/` | per-molecule JSONs for each model and the comparison tables |

UMA needs its own environment (fairchem-core 2.26 requires torch 2.13 and e3nn ≥ 0.5; the
ablation environment has torch 2.15 and e3nn 0.4.4). MACE-OMOL-0 runs in the ablation
environment. Neither is needed to rebuild the tables from the stored predictions:

```bash
python foundation_check/compare_foundation.py \
    --reference dft_check/results/xtb_reference.json \
    --dft-results dft_check/results/dft --stability dft_check/results/stability \
    --pred MACE-OMOL-0=foundation_check/results/mace-omol \
    --pred UMA=foundation_check/results/uma \
    --out foundation_check/results/comparison
```

The tests are not part of the CI run (which covers `tests/` only); run them with
`pytest -q foundation_check/`.

## Licences

MACE-OMOL-0 is distributed under the Academic Software License (academic, non-commercial use
only). UMA is distributed under the FAIR Chemistry License v1, which requires its use to be
acknowledged: this study used UMA (Wood et al., 2025, arXiv:2506.23971) and the OMol25 dataset
(Levine et al., 2025, arXiv:2505.08762). Please cite both, and MACE-OMOL-0
([ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations)), if you use these
models. Neither checkpoint is redistributed here; only predicted energies are stored in
`results/`. The code in this folder is under the repository's MIT licence.
