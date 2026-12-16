# Findings: foundation MLIPs on the DFT-check molecules

Decisions log row 32. These are the published checkpoints MACE-OMOL-0 (extra-large) and UMA small
(`uma-s-1p2p1`, task `omol`), used as is. Both were trained on OMol25 (ωB97M-V/def2-TZVPD). The
reference is ωB97X-D3(BJ)/def2-SVP with stability-corrected open-shell solutions (`dft_check/`).
There are 38 molecules (18 test, 20 held-out phenoxazines), each at its GFN2-xTB singlet minimum,
with single points in three states. Errors are model − DFT. Numbers come from
`results/comparison/summary.md`.

## Main numbers (all 38 molecules)

| predictor | vertical IE: MSE / MAE / max (meV) | IE r | S–T: MSE / MAE / max (meV) | S–T r |
|---|---|---|---|---|
| UMA | −59 / 59 / 120 | 1.000 | −38 / 49 / 272 | 0.971 |
| MACE-OMOL-0 | −209 / 281 / 4339 | 0.625 | −196 / 262 / 2323 | 0.422 |
| GFN2-xTB | +4588 / 4588 / 5063 (scatter after shift 254) | 0.933 | −654 / 654 / 1744 (scatter 170) | 0.660 |

By split (MAE, meV): UMA IE 87 test / 34 held-out, S–T 37 / 61. MACE-OMOL-0 IE 525 / 61,
S–T 283 / 244 (median IE error on test only 81 meV).

## Observations

1. **UMA reproduces the reference gaps closely and uniformly.** Every IE error is negative
   (−18 to −120 meV). After that shift is removed the scatter is 29 meV (IE) and 44 meV (S–T), with
   Pearson r 1.000 and 0.971. The largest S–T errors (−272 and −239 meV) are both N-(2-pyridyl)
   phenoxazines (heldout_scaffold_010, _012). An offset of this size is plausible from the
   different functional and basis alone, so at this level UMA and the reference cannot be told
   apart cleanly. That is a statement about agreement with one DFT method, not about accuracy
   against experiment.
2. **MACE-OMOL-0 is good on most molecules but fails badly on a few.** On the held-out
   phenoxazines its IE is close to DFT (MAE 61 meV, r 0.99), but its S–T gaps are about 0.2 eV
   too low and barely correlated (r 0.36). On the test set, four dibenzofuran or dibenzothiophene
   derivatives get IEs far too low: test_009 (4-fluorodibenzofuran) by 4.34 eV, test_016
   (CF₃-dibenzothiophene) by 2.33 eV, test_011 (CF₃-dibenzofuran) by 0.86 eV, and test_014
   (dimethoxydibenzofuran) by 0.74 eV. Two S–T gaps are far too low: test_000 by 2.32 eV and
   test_002 (the dipyridyl-phenylpyrimidine that is also xTB's worst case) by 1.38 eV. These
   errors are systematic. For the three largest IE outliers, random 0.01 Å displacements changed
   the predicted IE by at most 0.11 eV (cloud check, `predict_gaps` on rattled copies). An informal cloud probe also gave the
   test_009 quartet cation below the neutral singlet, which is unphysical. That probe is not part
   of the protocol.
3. **Both foundation models are far closer to DFT than raw GFN2-xTB on absolute gaps** (IE MAE
   59 and 281 meV against 4.6 eV). Only UMA also beats xTB's *shift-corrected* scatter on every metric. MACE-OMOL-0 is
   worse than shift-corrected xTB on the test set because of its outliers.
4. **What it means for the ablation.** The ablation models are trained on and compared with
   GFN2-xTB, so their gaps inherit the xTB offsets (IE about +4.6 eV, S–T about −0.65 eV
   against this reference). A published model trained on a large DFT-level dataset (UMA) gets
   within about 0.1 eV of the DFT reference without seeing any of our data. This supports the
   conclusion of the DFT spot check: the reference labels, not the conditioning architecture,
   set the ceiling for absolute accuracy here. It does not change any result of the ablation.

## Caveats

- **Level of theory.** OMol25 is ωB97M-V/def2-TZVPD; the reference is ωB97X-D3(BJ)/def2-SVP.
  Part of every difference is the method, not model error, and the two cannot be separated with
  these data.
- **Possible training overlap.** OMol25 is very large and covers small organic and OLED-like
  molecules. These fragments, or close analogues, may be in it, so this is not a clean
  out-of-distribution test. The overlap was not checked.
- **Scale.** 38 molecules, one geometry each (the xTB singlet minimum), vertical gaps only. There
  are no forces, no relaxed (adiabatic) gaps and no MD. The ranking of the two foundation models
  holds for this set only.
- **Inference settings.** UMA ran with fairchem's "batch" settings (FP32, no compilation, experts
  not merged). The default compiles the model with torch.compile, which needs a C++ compiler the
  laptop does not have. MACE-OMOL-0 ran in float64.
- **Licences.** MACE-OMOL-0 is under the Academic Software License (academic non-commercial use).
  UMA is under the FAIR Chemistry License v1, which requires acknowledging its use in publications.

## Compute

Laptop (i5-1235U, WSL2, 8 threads): MACE-OMOL-0 113 s and UMA 79 s for all 114 single points,
excluding model loading. MACE-OMOL-0 laptop energies are identical to an independent cloud run.
Environments: MACE-OMOL-0 in `mace-cs` (torch 2.15.0+cpu, mace-torch 0.3.17, e3nn 0.4.4). UMA in
`uma` (torch 2.13.0, fairchem-core 2.26.0, e3nn 0.6.0).
