# Convergence check: Built-in and C, seed 0, 80 epochs (DECISIONS_LOG rows 28, 31)

Settings identical to the main ablation (L1, 64 ch, float32, batch 10, 8 threads, same splits and seed) except
`--epochs 80 --stage_two_start 60` (Stage Two over epochs 61-80; main runs 31-40). Run dirs on the laptop:
`runs/conv80_builtin_L1_s0`, `runs/conv80_C_L1_s0`; evaluation in `results/convergence80/` (laptop).
Training logs copied here (`conv80_*_log.jsonl`). One seed per model: this is a check, not a new ranking.

## Training
- Training time: Built-in 18.23 h, C 18.52 h (peak 3.7 GB). One laptop shutdown during C's queue wait; resumed, no epoch lost from the result.
- Epochs 1-30 reproduce the 40-epoch seed-0 runs to <= 0.003 meV/atom (validation energy), so the two schedules differ only after epoch 30.
- Stage-one learning rate stayed at 1e-2 for all 60 stage-one epochs (plateau scheduler never fired).
- Validation (all states), epoch 40 of the 40-ep run -> epoch 80 here: E 3.54 -> 2.82 (Built-in), 3.62 -> 3.11 (C) meV/atom; F 49.0 -> 44.3, 49.3 -> 44.1 meV/A.
  Three-seed spread at epoch 40: Built-in 3.15-3.54, C 3.31-3.62 meV/atom.
- Still not converged: validation E falling 0.04-0.05 meV/atom/epoch over epochs 71-80; best Stage-Two epoch 80 (Built-in) and 79 (C).

## Test / held-out results (seed 0; 40 epochs -> 80 epochs)
| Metric | Built-in 40 | Built-in 80 | C 40 | C 80 |
|---|---|---|---|---|
| test E singlet/cation/triplet (meV/atom) | 1.90/5.79/4.08 | 1.65/4.52/3.21 | 2.45/6.87/4.39 | 2.19/5.62/3.42 |
| test F singlet/cation/triplet (meV/A) | (in results/eval) | 26.4/46.5/68.1 | 28/53/73 | 24.3/48.0/66.5 |
| test vertical IE MAE (meV) | 188 | 149 | 227 | 189 |
| test S-T gap MAE (meV) | 111 | 86 | 116 | 95 |
| held-out E singlet/cation/triplet | 13.62/10.30/5.22 | 15.31/6.61/4.35 | 14.89/5.85/4.67 | 16.83/4.24/3.44 |
| held-out F | (in results/eval) | 170.6/98.6/206.4 | 173/103/214 | 174.1/103.0/204.1 |
| held-out IE MAE (meV) | 798 | 722 | 683 | 688 |
| held-out S-T MAE (meV) | 572 | 591 | 624 | 606 |

3-seed reference (40 epochs): test IE 201 +- 13 (Built-in) vs 204 +- 21 (C); S-T 109 +- 3 vs 112 +- 5.

## Reading
1. Doubling the budget improves both models by about the same amount: test IE -21% (Built-in) / -17% (C), S-T -23% / -18%, test energies 13-22%, validation forces ~10%.
2. The Built-in minus C difference for seed 0 is unchanged: test IE 39 -> 40 meV, S-T 5 -> 9 meV. At 40 epochs the same seed-0 difference (39 meV) coexisted with 3-seed means 3 meV apart, i.e. single-seed differences of this size are within seed noise. No evidence that longer training changes the comparison; the null result for C stands, now also at 80 epochs (one seed).
3. Held-out (out-of-distribution) gap errors do not improve with longer training (IE 798 -> 722 / 683 -> 688; S-T 572 -> 591 / 624 -> 606; held-out singlet energies get worse for both). The held-out degradation is a transfer limit, not under-training.
4. Models are still not fully converged at 80 epochs; the 40-epoch conclusions are budget-specific but the ranking does not appear to depend on the budget.
