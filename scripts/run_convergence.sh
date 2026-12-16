#!/usr/bin/env bash
# Convergence check (DECISIONS_LOG row 28): retrain Built-in and C, seed 0 only, for 80 epochs
# instead of 40, with Stage Two over the last quarter (from epoch 61), to see whether the
# Built-in vs C comparison changes once validation energies stop falling. Everything else
# (data, splits, seed, size, dtype, threads, learning rates, loss weights) is the same as the
# main ablation in run_queue.sh. This is a separate check, not part of the 3-seed table.
#
# New run directories (runs/conv80_*), so the main runs/*_L1_s0 are never touched. Each run
# resumes from its last.pt and finished runs are skipped, so the same command can be restarted.
#
# Usage (WSL2, ~/mace-cs; keep the WSL window open and Windows sleep off):
#   nohup bash scripts/run_convergence.sh > runs/conv80_queue.log 2>&1 &
#   tail -f runs/conv80_queue.log
set -u
export PYTHONWARNINGS=ignore
SETTINGS="--epochs 80 --max_L 1 --dtype float32 --threads 8 --stage_two_start 60 --stage_two_lr 1e-3 --stage_two_w_energy 100 --stage_two_w_forces 10"

RUNS="builtin:0 C:0"

for run in $RUNS; do
    model=${run%%:*}; seed=${run##*:}
    dir=runs/conv80_${model}_L1_s${seed}
    if [ -f "$dir/results.json" ]; then
        echo "$(date '+%F %T')  skip $dir (finished)"
        continue
    fi
    mkdir -p "$dir"
    echo "$(date '+%F %T')  start $dir"
    python -u scripts/train.py --model "$model" --seed "$seed" $SETTINGS --run_dir "$dir" \
        >> "$dir.log" 2>&1
    status=$?
    echo "$(date '+%F %T')  end $dir (exit $status)"
    if [ $status -ne 0 ]; then
        echo "stopping: $dir failed, see $dir.log"
        exit $status
    fi
done
echo "$(date '+%F %T')  convergence runs finished"
