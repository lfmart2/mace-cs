# DFT spot check of the GFN2-xTB labels: findings (2026-12-14, stability-corrected 2026-12-15)

DECISIONS_LOG rows 29 and 29a. Run by Fernando on ChemCompute JupyterHub (Emory access,
permission of Prof. F. Evangelista), PySCF 2.13.0, 4 CPU cores, `OPENBLAS_NUM_THREADS=1`,
4.4 h of SCF time in total. Raw results: `results/` (dft/: 114 JSONs; stability/: 76 JSONs; comparison/: final tables; logs).

**Method.** ωB97X-D3(BJ)/def2-SVP, density fitting, RKS singlet, UKS cation and triplet (ΔSCF),
at the GFN2-xTB singlet minimum of each molecule: all 18 test molecules and all 20
held-out-scaffold (phenoxazine) molecules. Source split files are traced by SHA-256 in
`xtb_reference.json`.

**Quality of the DFT runs.** 114/114 SCFs converged. 4 triplets (test_000, 011, 014, 016) needed
the Newton fallback after 50 DIIS cycles. **Stability analysis** (`stability_check.py`, all 76
open-shell solutions, ChemCompute, 2026-12-15): all 38 cations were stable. **14 of 38 triplets
were not the lowest UKS solution**. Following the instability lowered them by 8–285 meV
(largest: test_016 285, heldout_008 264, test_006 148, test_017 132, heldout_007 119,
test_002 105 meV). After one round all 76 solutions are stable, and every first solution matched
the main run to 6e-10 Eh. **All numbers below use the stable energies** (`compare_dft_xtb.py
--stability`). ⟨S²⟩ is within 0.1 of the exact value everywhere except the stable test_000
triplet (2.105). That molecule is flagged and kept; the statistics without it barely change.
Lesson for the methods text: ΔSCF triplets from UKS need a stability check; one in three here
had converged to a higher solution.

## Results (xTB − DFT, same geometry, stable open-shell solutions)

| set | quantity | n | mean shift (eV) | MAE after removing shift (meV) | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|
| test | vertical IE | 18 | +4.36 | 260 | 0.85 | 0.88 |
| test | S–T gap | 18 | −0.70 | 244 | 0.55 | 0.72 |
| test, without test_002 | S–T gap | 17 | −0.64 | 196 | 0.72 | – |
| test, without flagged test_000 | S–T gap | 17 | −0.69 | 242 | 0.57 | 0.73 |
| held-out (phenoxazine) | vertical IE | 20 | +4.79 | 85 | 0.96 | 0.94 |
| held-out (phenoxazine) | S–T gap | 20 | −0.61 | 93 | 0.81 | 0.66 |

Before the stability correction the S–T rows read: test −0.75 eV / 258 meV / r 0.49, held-out
−0.64 eV / 119 meV / r 0.84. The conclusions below are unchanged.

Mean shift by core family (IE / S–T, eV): pyrimidine +4.01 / −1.09 (n 4), phenylpyridine
+4.25 / −0.78 (5), dibenzothiophene +4.33 / −0.80 (2), fluorene +4.62 / −0.38 (2), dibenzofuran
+4.63 / −0.40 (4), phenoxazine +4.79 / −0.61 (20), diphenylamine +4.81 / −0.45 (1).
Largest single outlier: test_002 (2,4-di(2-pyridyl)-6-phenylpyrimidine), S–T xTB 2.08 eV vs DFT
3.83 eV (−1.75 eV).

## What this means (for the report)

1. **Vertical IE.** Raw GFN2-xTB ΔSCF IEs lie 4.4–4.8 eV above DFT, as expected for xTB without
   its empirical IP shift. The ordering is largely kept (r 0.85 on test, 0.96 on held-out).
2. **S–T gap.** xTB places the triplet 0.4–1.1 eV too low relative to DFT, depending on the core
   family. N-heteroaryl cores are the worst, and di-2-pyridyl test_002 is off by 1.75 eV. On the
   test set the xTB S–T gap correlates only moderately with DFT (r 0.55). This is consistent with
   the stated limitation that the triplet labels have no spin polarization. The cause was not
   isolated.
3. **The labels, not the architecture, limit accuracy on the test set.** After removing the
   shift, xTB still scatters 260 meV (IE) and 244 meV (S–T) around DFT. The models' errors
   against xTB are smaller: 166–204 meV (IE) and 93–112 meV (S–T), 3-seed means for Built-in,
   B and C. The differences between Built-in, B and C are tens of meV. So the models reproduce
   xTB more closely than xTB reproduces DFT. Ranking the conditioning schemes is meaningful
   against the xTB reference only. Caveat: the model errors are over 342 test geometries,
   including distorted ones; the xTB–DFT numbers are for 18 minima.
4. **Held-out degradation is not a label problem.** On phenoxazine, xTB tracks DFT better than on
   the test families (85 / 93 meV scatter). The models' 3–5× larger held-out gap errors
   (IE 677–776, S–T 463–580 meV vs xTB) therefore come from transfer to a new scaffold, not
   from worse labels there.
5. **A single constant correction cannot turn these labels into DFT values.** The offsets depend
   on the chemistry (IE +4.0 to +4.8 eV, S–T −0.4 to −1.1 eV across families). The natural next
   step is Δ-learning or retraining on higher-level labels. This is future work, not done here.

**Scope.** 38 molecules, one functional, one small basis without diffuse functions (DFT IEs
probably ~0.1–0.3 eV low), ΔSCF triplets, minima only. This checks the reference labels, not
the models. The models remain trained on, and compared against, GFN2-xTB. Never write "DFT
accuracy" or "near-DFT".
