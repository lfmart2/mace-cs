# Foundation MLIPs and GFN2-xTB vs DFT (ωB97X-D3(BJ)/def2-SVP) vertical gaps

Same geometry (GFN2-xTB singlet minimum) for all three states and all methods. Errors are predictor − DFT. The foundation models were trained on OMol25 (ωB97M-V/def2-TZVPD), not on the reference method.

| predictor | set | quantity | n | DFT mean (eV) | pred. mean (eV) | MSE (meV) | MAE (meV) | median AE (meV) | max AE (meV) | RMSE (meV) | MAE, shift removed (meV) | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xTB | heldout_scaffold | vertical IE | 20 | 6.81 | 11.60 | 4790 | 4790 | 4769 | 5063 | 4791 | 85 | 0.963 | 0.944 |
| xTB | heldout_scaffold | S–T gap | 20 | 3.48 | 2.87 | -608 | 608 | 597 | 883 | 619 | 93 | 0.808 | 0.657 |
| xTB | test | vertical IE | 18 | 8.27 | 12.63 | 4363 | 4363 | 4365 | 4917 | 4376 | 260 | 0.852 | 0.880 |
| xTB | test | S–T gap | 18 | 3.82 | 3.12 | -704 | 704 | 702 | 1744 | 777 | 244 | 0.551 | 0.723 |
| xTB | all | vertical IE | 38 | 7.50 | 12.09 | 4588 | 4588 | 4696 | 5063 | 4599 | 254 | 0.933 | 0.942 |
| xTB | all | S–T gap | 38 | 3.64 | 2.99 | -654 | 654 | 632 | 1744 | 699 | 170 | 0.660 | 0.745 |
| MACE-OMOL-0 | heldout_scaffold | vertical IE | 20 | 6.81 | 6.87 | 59 | 61 | 57 | 163 | 74 | 34 | 0.991 | 0.971 |
| MACE-OMOL-0 | heldout_scaffold | S–T gap | 20 | 3.48 | 3.28 | -198 | 244 | 230 | 609 | 307 | 198 | 0.362 | 0.332 |
| MACE-OMOL-0 | test | vertical IE | 18 | 8.27 | 7.77 | -506 | 525 | 81 | 4339 | 1196 | 695 | 0.414 | 0.703 |
| MACE-OMOL-0 | test | S–T gap | 18 | 3.82 | 3.63 | -194 | 283 | 90 | 2323 | 643 | 368 | 0.283 | 0.719 |
| MACE-OMOL-0 | all | vertical IE | 38 | 7.50 | 7.29 | -209 | 281 | 58 | 4339 | 825 | 395 | 0.625 | 0.779 |
| MACE-OMOL-0 | all | S–T gap | 38 | 3.64 | 3.44 | -196 | 262 | 123 | 2323 | 495 | 279 | 0.422 | 0.615 |
| UMA | heldout_scaffold | vertical IE | 20 | 6.81 | 6.78 | -34 | 34 | 31 | 55 | 35 | 9 | 1.000 | 0.998 |
| UMA | heldout_scaffold | S–T gap | 20 | 3.48 | 3.43 | -43 | 61 | 34 | 272 | 94 | 63 | 0.913 | 0.812 |
| UMA | test | vertical IE | 18 | 8.27 | 8.18 | -87 | 87 | 93 | 120 | 90 | 20 | 0.999 | 0.996 |
| UMA | test | S–T gap | 18 | 3.82 | 3.79 | -32 | 37 | 37 | 112 | 45 | 25 | 0.989 | 0.963 |
| UMA | all | vertical IE | 38 | 7.50 | 7.44 | -59 | 59 | 49 | 120 | 67 | 29 | 1.000 | 0.999 |
| UMA | all | S–T gap | 38 | 3.64 | 3.60 | -38 | 49 | 37 | 272 | 75 | 44 | 0.971 | 0.942 |

## Per molecule (eV)

| mol_id | split | atoms | IE DFT | S–T DFT | IE xTB | S–T xTB | IE MACE-OMOL-0 | S–T MACE-OMOL-0 | IE UMA | S–T UMA |
|---|---|---|---|---|---|---|---|---|---|---|
| heldout_scaffold_000 | heldout_scaffold | 36 | 7.328 | 3.293 | 11.933 | 2.836 | 7.391 | 3.373 | 7.310 | 3.274 |
| heldout_scaffold_001 | heldout_scaffold | 38 | 7.224 | 3.581 | 12.067 | 3.078 | 7.256 | 3.537 | 7.197 | 3.606 |
| heldout_scaffold_002 | heldout_scaffold | 45 | 6.477 | 3.592 | 11.240 | 2.908 | 6.488 | 2.984 | 6.432 | 3.514 |
| heldout_scaffold_003 | heldout_scaffold | 41 | 6.120 | 3.438 | 10.762 | 2.790 | 6.177 | 2.839 | 6.086 | 3.384 |
| heldout_scaffold_004 | heldout_scaffold | 35 | 6.616 | 3.205 | 11.309 | 2.581 | 6.638 | 2.931 | 6.587 | 3.200 |
| heldout_scaffold_005 | heldout_scaffold | 38 | 6.616 | 3.675 | 11.344 | 3.022 | 6.589 | 3.460 | 6.589 | 3.624 |
| heldout_scaffold_006 | heldout_scaffold | 29 | 7.111 | 3.404 | 12.101 | 2.887 | 7.134 | 3.466 | 7.085 | 3.443 |
| heldout_scaffold_007 | heldout_scaffold | 27 | 6.656 | 3.632 | 11.480 | 3.034 | 6.715 | 3.443 | 6.628 | 3.537 |
| heldout_scaffold_008 | heldout_scaffold | 39 | 6.682 | 3.819 | 11.330 | 3.175 | 6.743 | 3.505 | 6.655 | 3.722 |
| heldout_scaffold_009 | heldout_scaffold | 37 | 6.452 | 3.639 | 11.238 | 2.913 | 6.542 | 3.113 | 6.404 | 3.553 |
| heldout_scaffold_010 | heldout_scaffold | 36 | 6.473 | 3.623 | 11.286 | 2.757 | 6.605 | 3.142 | 6.420 | 3.351 |
| heldout_scaffold_011 | heldout_scaffold | 36 | 6.522 | 3.591 | 11.293 | 2.920 | 6.592 | 3.296 | 6.472 | 3.561 |
| heldout_scaffold_012 | heldout_scaffold | 35 | 6.596 | 3.698 | 11.363 | 2.816 | 6.710 | 3.400 | 6.541 | 3.459 |
| heldout_scaffold_013 | heldout_scaffold | 26 | 7.239 | 3.416 | 12.302 | 2.931 | 7.272 | 3.486 | 7.216 | 3.444 |
| heldout_scaffold_014 | heldout_scaffold | 36 | 6.986 | 3.401 | 11.979 | 2.856 | 7.038 | 3.157 | 6.946 | 3.440 |
| heldout_scaffold_015 | heldout_scaffold | 24 | 7.332 | 3.149 | 12.126 | 2.705 | 7.387 | 3.359 | 7.313 | 3.155 |
| heldout_scaffold_016 | heldout_scaffold | 34 | 7.077 | 3.130 | 11.833 | 2.641 | 7.190 | 3.104 | 7.044 | 3.140 |
| heldout_scaffold_017 | heldout_scaffold | 33 | 7.127 | 3.139 | 11.865 | 2.584 | 7.290 | 3.169 | 7.092 | 3.159 |
| heldout_scaffold_018 | heldout_scaffold | 33 | 6.741 | 3.469 | 11.466 | 2.872 | 6.745 | 3.164 | 6.706 | 3.479 |
| heldout_scaffold_019 | heldout_scaffold | 23 | 6.877 | 3.616 | 11.727 | 3.045 | 6.922 | 3.619 | 6.852 | 3.606 |
| test_000 | test | 39 | 7.723 | 3.907 | 11.749 | 2.943 | 7.458 | 1.584 | 7.627 | 3.879 |
| test_001 | test | 30 | 8.336 | 3.520 | 12.957 | 3.140 | 8.333 | 3.533 | 8.258 | 3.507 |
| test_002 | test | 38 | 8.356 | 3.826 | 11.840 | 2.081 | 8.176 | 2.450 | 8.260 | 3.714 |
| test_003 | test | 24 | 8.598 | 3.912 | 12.780 | 3.084 | 8.617 | 3.997 | 8.500 | 3.922 |
| test_004 | test | 37 | 6.803 | 3.528 | 11.429 | 3.143 | 6.846 | 3.453 | 6.770 | 3.493 |
| test_005 | test | 23 | 9.201 | 3.505 | 13.370 | 2.714 | 9.250 | 3.471 | 9.136 | 3.481 |
| test_006 | test | 27 | 7.218 | 3.959 | 12.029 | 3.510 | 7.269 | 4.002 | 7.186 | 3.892 |
| test_007 | test | 30 | 8.000 | 3.427 | 12.097 | 2.527 | 8.011 | 3.273 | 7.909 | 3.387 |
| test_008 | test | 23 | 8.598 | 3.903 | 12.607 | 2.934 | 8.571 | 4.020 | 8.508 | 3.910 |
| test_009 | test | 21 | 8.488 | 4.048 | 13.187 | 3.622 | 4.148 | 3.956 | 8.372 | 4.000 |
| test_010 | test | 27 | 8.082 | 4.056 | 12.357 | 3.320 | 7.999 | 4.200 | 7.987 | 3.997 |
| test_011 | test | 24 | 8.647 | 4.018 | 13.564 | 3.647 | 7.785 | 3.964 | 8.527 | 3.974 |
| test_012 | test | 20 | 8.908 | 3.860 | 13.271 | 3.051 | 8.735 | 3.990 | 8.809 | 3.875 |
| test_013 | test | 22 | 8.810 | 3.539 | 13.128 | 2.871 | 8.812 | 3.684 | 8.735 | 3.527 |
| test_014 | test | 29 | 7.715 | 3.785 | 12.083 | 3.309 | 6.973 | 3.702 | 7.659 | 3.736 |
| test_015 | test | 33 | 8.053 | 3.957 | 12.580 | 3.612 | 7.858 | 3.860 | 7.935 | 3.904 |
| test_016 | test | 24 | 8.390 | 3.983 | 13.028 | 3.342 | 6.058 | 4.022 | 8.281 | 3.942 |
| test_017 | test | 24 | 8.954 | 4.044 | 13.359 | 3.255 | 8.875 | 4.131 | 8.865 | 4.055 |

DFT open-shell energies after stability analysis; 14 lowered.
