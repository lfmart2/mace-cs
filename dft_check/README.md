# DFT spot check of the GFN2-xTB labels

> **Status (December 17, 2026): complete.** Summarised in section 5.9 of the ablation report
> ([`docs/report/report.pdf`](../docs/report/report.pdf)); full tables in
> [`results/comparison/summary.md`](results/comparison/summary.md); a step-by-step notebook is
> [`docs/walkthrough_dft_pyscf.ipynb`](../docs/walkthrough_dft_pyscf.ipynb).

An addition to the ablation, outside the original plan (decisions log rows 29, 29a, 30, 30a).
The models in this repository are trained on GFN2-xTB and compared against GFN2-xTB. This folder
measures how far those reference labels are from one DFT method. **It does not change any model
or any model result.**

- **Molecules:** all 18 test molecules and all 20 held-out-scaffold (phenoxazine) molecules,
  each at its GFN2-xTB singlet minimum.
- **Method:** single points in the three states at ωB97X-D3(BJ)/def2-SVP (PySCF, density
  fitting), RKS for the singlet and UKS for the cation and triplet. Every open-shell solution
  went through an internal stability analysis: 14 of 38 triplets were lowered by 8–285 meV, and
  the final numbers use the stable solutions.
- **Compared:** the vertical ionisation energy and the singlet–triplet gap, GFN2-xTB against DFT,
  at identical geometries.
- **Compute:** ChemCompute JupyterHub, 4 CPU cores.

Main numbers (xTB − DFT; mean shift, then the scatter after removing that shift):

| set | vertical IE | S–T gap |
|---|---|---|
| test (18) | +4.36 eV, 260 meV, r 0.85 | −0.70 eV, 244 meV, r 0.55 |
| held-out (20) | +4.79 eV, 85 meV, r 0.96 | −0.61 eV, 93 meV, r 0.81 |

![GFN2-xTB against DFT vertical gaps](figures/parity.png)

*GFN2-xTB against DFT for the 38 molecules (stability-corrected DFT). Dashed line: DFT plus the
mean xTB offset.*

What it means: on the test families the scatter of xTB around DFT (about 250 meV) is larger than
the ablation models' gap errors against xTB, so the reference method, not the conditioning
scheme, limits accuracy relative to DFT at this scale. On the phenoxazines xTB tracks DFT more
closely, so the models' larger held-out errors reflect transfer to a new scaffold, not worse
labels. The models stay trained and evaluated against GFN2-xTB only.

Interpretation and caveats are in [FINDINGS.md](FINDINGS.md), and the step-by-step procedure is in
[DFT_CHECK_GUIDE.md](DFT_CHECK_GUIDE.md).

| file | role |
|---|---|
| `export_dft_inputs.py` | writes the xTB singlet-minimum geometries and xTB gaps from `data/splits/*.extxyz` |
| `dft_single_points.py` | DFT single points in three states, resumable, one JSON per state |
| `stability_check.py` | internal stability analysis of the open-shell solutions |
| `compare_dft_xtb.py` | statistics and tables (`--stability` uses the stable energies) |
| `test_dft_check.py` | 12 tests (needs PySCF and pyscf-dispersion; not part of the CI test run) |
| `results/` | raw DFT (`dft/`, 114 JSONs) and stability (`stability/`, 76 JSONs) results, `xtb_reference.json`; final tables in `comparison/`, the same tables before the stability correction in `comparison_before_stability/` (kept for the record) |
| `figures/` | PNG copy of the parity plot, shown above |
| `inputs_all/` | the 38 xTB singlet-minimum geometries used for every DFT and foundation-model single point |

To reproduce the final tables from the stored results:

```bash
python dft_check/compare_dft_xtb.py --reference dft_check/results/xtb_reference.json \
    --results dft_check/results/dft --stability dft_check/results/stability --out /tmp/cmp
```
