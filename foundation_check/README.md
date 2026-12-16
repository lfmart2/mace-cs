# Foundation-model comparison on the DFT-check molecules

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

| file | role |
|---|---|
| `predict_gaps.py` | single points in three states with `--backend mace-omol` or `--backend uma`; one JSON per molecule, resumable |
| `compare_foundation.py` | statistics against DFT for xTB and each model, tables, parity plot |
| `test_foundation_check.py` | 12 unit tests (NumPy + ASE) + 2 integration tests that run when the model is installed (gaps in a sensible range, permutation and rotation invariance) |
| `FINDINGS.md` | main numbers, observations and caveats |
| `report/` | separate short report (LaTeX source, `figs.py`, figures, PDF) |
| `UMA_SETUP_GUIDE.md` | step-by-step setup of the separate UMA environment and the Hugging Face access |
| `results/` | per-molecule JSONs for each model and the comparison tables |

UMA needs its own environment (fairchem-core 2.26 requires torch 2.13 and e3nn ≥ 0.5; the
ablation environment has torch 2.15 and e3nn 0.4.4). MACE-OMOL-0 runs in the ablation
environment.

To reproduce the tables from the stored results:

```bash
python foundation_check/compare_foundation.py \
    --reference dft_check/results/xtb_reference.json \
    --dft-results dft_check/results/dft --stability dft_check/results/stability \
    --pred MACE-OMOL-0=foundation_check/results/mace-omol \
    --pred UMA=foundation_check/results/uma \
    --out foundation_check/results/comparison
```

If you use these models, cite them: MACE-OMOL-0 / OMol25 (Levine et al., 2025) and UMA
(Wood et al., 2025). The UMA licence requires acknowledging its use in publications.
