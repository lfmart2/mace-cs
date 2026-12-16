# GFN2-xTB vs DFT vertical gaps (wb97x-d3bj/def2-svp)

Same geometry (xTB singlet minimum) for all three states. Errors are xTB − DFT.

| set | quantity | n | DFT mean (eV) | xTB mean (eV) | MSE (meV) | MAE (meV) | RMSE (meV) | MAE, shift removed (meV) | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|---|---|---|---|
| all/heldout_scaffold | vertical IE | 20 | 6.81 | 11.60 | 4790 | 4790 | 4791 | 85 | 0.963 | 0.944 |
| all/heldout_scaffold | S–T gap | 20 | 3.48 | 2.87 | -608 | 608 | 619 | 93 | 0.808 | 0.657 |
| all/test | vertical IE | 18 | 8.27 | 12.63 | 4363 | 4363 | 4376 | 260 | 0.852 | 0.880 |
| all/test | S–T gap | 18 | 3.82 | 3.12 | -704 | 704 | 777 | 244 | 0.551 | 0.723 |
| all/any | vertical IE | 38 | 7.50 | 12.09 | 4588 | 4588 | 4599 | 254 | 0.933 | 0.942 |
| all/any | S–T gap | 38 | 3.64 | 2.99 | -654 | 654 | 699 | 170 | 0.660 | 0.745 |
| unflagged/heldout_scaffold | vertical IE | 20 | 6.81 | 11.60 | 4790 | 4790 | 4791 | 85 | 0.963 | 0.944 |
| unflagged/heldout_scaffold | S–T gap | 20 | 3.48 | 2.87 | -608 | 608 | 619 | 93 | 0.808 | 0.657 |
| unflagged/test | vertical IE | 17 | 8.30 | 12.69 | 4383 | 4383 | 4396 | 257 | 0.847 | 0.870 |
| unflagged/test | S–T gap | 17 | 3.82 | 3.13 | -689 | 689 | 765 | 242 | 0.568 | 0.728 |
| unflagged/any | vertical IE | 37 | 7.50 | 12.10 | 4603 | 4603 | 4614 | 240 | 0.940 | 0.953 |
| unflagged/any | S–T gap | 37 | 3.63 | 2.99 | -645 | 645 | 690 | 165 | 0.673 | 0.745 |

## Per molecule

| mol_id | split | atoms | IE xTB | IE DFT | S–T xTB | S–T DFT | ⟨S²⟩ cation | ⟨S²⟩ triplet | flags |
|---|---|---|---|---|---|---|---|---|---|
| heldout_scaffold_000 | heldout_scaffold | 36 | 11.933 | 7.328 | 2.836 | 3.293 | 0.774 | 2.025 | – |
| heldout_scaffold_001 | heldout_scaffold | 38 | 12.067 | 7.224 | 3.078 | 3.581 | 0.771 | 2.020 | – |
| heldout_scaffold_002 | heldout_scaffold | 45 | 11.240 | 6.477 | 2.908 | 3.592 | 0.776 | 2.041 | – |
| heldout_scaffold_003 | heldout_scaffold | 41 | 10.762 | 6.120 | 2.790 | 3.438 | 0.780 | 2.031 | – |
| heldout_scaffold_004 | heldout_scaffold | 35 | 11.309 | 6.616 | 2.581 | 3.205 | 0.778 | 2.046 | – |
| heldout_scaffold_005 | heldout_scaffold | 38 | 11.344 | 6.616 | 3.022 | 3.675 | 0.776 | 2.044 | – |
| heldout_scaffold_006 | heldout_scaffold | 29 | 12.101 | 7.111 | 2.887 | 3.404 | 0.776 | 2.034 | – |
| heldout_scaffold_007 | heldout_scaffold | 27 | 11.480 | 6.656 | 3.034 | 3.632 | 0.778 | 2.045 | – |
| heldout_scaffold_008 | heldout_scaffold | 39 | 11.330 | 6.682 | 3.175 | 3.819 | 0.770 | 2.022 | – |
| heldout_scaffold_009 | heldout_scaffold | 37 | 11.238 | 6.452 | 2.913 | 3.639 | 0.778 | 2.023 | – |
| heldout_scaffold_010 | heldout_scaffold | 36 | 11.286 | 6.473 | 2.757 | 3.623 | 0.775 | 2.045 | – |
| heldout_scaffold_011 | heldout_scaffold | 36 | 11.293 | 6.522 | 2.920 | 3.591 | 0.777 | 2.047 | – |
| heldout_scaffold_012 | heldout_scaffold | 35 | 11.363 | 6.596 | 2.816 | 3.698 | 0.775 | 2.046 | – |
| heldout_scaffold_013 | heldout_scaffold | 26 | 12.302 | 7.239 | 2.931 | 3.416 | 0.776 | 2.034 | – |
| heldout_scaffold_014 | heldout_scaffold | 36 | 11.979 | 6.986 | 2.856 | 3.401 | 0.778 | 2.034 | – |
| heldout_scaffold_015 | heldout_scaffold | 24 | 12.126 | 7.332 | 2.705 | 3.149 | 0.779 | 2.035 | – |
| heldout_scaffold_016 | heldout_scaffold | 34 | 11.833 | 7.077 | 2.641 | 3.130 | 0.781 | 2.036 | – |
| heldout_scaffold_017 | heldout_scaffold | 33 | 11.865 | 7.127 | 2.584 | 3.139 | 0.779 | 2.032 | – |
| heldout_scaffold_018 | heldout_scaffold | 33 | 11.466 | 6.741 | 2.872 | 3.469 | 0.776 | 2.049 | – |
| heldout_scaffold_019 | heldout_scaffold | 23 | 11.727 | 6.877 | 3.045 | 3.616 | 0.775 | 2.043 | – |
| test_000 | test | 39 | 11.749 | 7.723 | 2.943 | 3.907 | 0.783 | 2.105 | triplet: <S2> 2.105 (exact 2.0) |
| test_001 | test | 30 | 12.957 | 8.336 | 3.140 | 3.520 | 0.803 | 2.053 | – |
| test_002 | test | 38 | 11.840 | 8.356 | 2.081 | 3.826 | 0.801 | 2.082 | – |
| test_003 | test | 24 | 12.780 | 8.598 | 3.084 | 3.912 | 0.807 | 2.049 | – |
| test_004 | test | 37 | 11.429 | 6.803 | 3.143 | 3.528 | 0.796 | 2.049 | – |
| test_005 | test | 23 | 13.370 | 9.201 | 2.714 | 3.505 | 0.814 | 2.063 | – |
| test_006 | test | 27 | 12.029 | 7.218 | 3.510 | 3.959 | 0.792 | 2.053 | – |
| test_007 | test | 30 | 12.097 | 8.000 | 2.527 | 3.427 | 0.806 | 2.063 | – |
| test_008 | test | 23 | 12.607 | 8.598 | 2.934 | 3.903 | 0.798 | 2.052 | – |
| test_009 | test | 21 | 13.187 | 8.488 | 3.622 | 4.048 | 0.796 | 2.062 | – |
| test_010 | test | 27 | 12.357 | 8.082 | 3.320 | 4.056 | 0.788 | 2.044 | – |
| test_011 | test | 24 | 13.564 | 8.647 | 3.647 | 4.018 | 0.792 | 2.058 | – |
| test_012 | test | 20 | 13.271 | 8.908 | 3.051 | 3.860 | 0.795 | 2.049 | – |
| test_013 | test | 22 | 13.128 | 8.810 | 2.871 | 3.539 | 0.807 | 2.055 | – |
| test_014 | test | 29 | 12.083 | 7.715 | 3.309 | 3.785 | 0.772 | 2.020 | – |
| test_015 | test | 33 | 12.580 | 8.053 | 3.612 | 3.957 | 0.792 | 2.051 | – |
| test_016 | test | 24 | 13.028 | 8.390 | 3.342 | 3.983 | 0.787 | 2.081 | – |
| test_017 | test | 24 | 13.359 | 8.954 | 3.255 | 4.044 | 0.796 | 2.046 | – |

Open-shell energies after stability analysis (stability_check.py). States lowered: 14

- heldout_scaffold_002 triplet: lowered 48.2 meV
- heldout_scaffold_005 triplet: lowered 64.8 meV
- heldout_scaffold_007 triplet: lowered 118.7 meV
- heldout_scaffold_008 triplet: lowered 264.4 meV
- heldout_scaffold_011 triplet: lowered 81.5 meV
- heldout_scaffold_019 triplet: lowered 68.3 meV
- test_000 triplet: lowered 60.4 meV
- test_002 triplet: lowered 105.1 meV
- test_005 triplet: lowered 8.1 meV
- test_006 triplet: lowered 148.2 meV
- test_009 triplet: lowered 20.1 meV
- test_010 triplet: lowered 44.1 meV
- test_016 triplet: lowered 285.0 meV
- test_017 triplet: lowered 131.5 meV
