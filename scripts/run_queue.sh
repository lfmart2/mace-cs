#!/usr/bin/env bash
# Train the ablation runs one after another, with identical settings, so the laptop is never idle
# between runs. Each run resumes if its run_dir already has last.pt, and finished runs
# (results.json present) are skipped, so the same command can be restarted at any time.
#
# Usage (WSL2, ~/mace-cs; keep the WSL window open and Windows sleep off):
#   nohup bash scripts/run_queue.sh > runs/queue.log 2>&1 &
#   tail -f runs/queue.log
set -u
export PYTHONWARNINGS=ignore
SETTINGS="--epochs 40 --max_L 1 --dtype float32 --threads 8 --stage_two_start 30 --stage_two_lr 1e-3 --stage_two_w_energy 100 --stage_two_w_forces 10"

# Order: seed 0 of all four first (Dec 13 checkpoint), then seeds 1 and 2.
RUNS="C:0 A:0 builtin:0 B:0  C:1 A:1 builtin:1 B:1  C:2 A:2 builtin:2 B:2"

for run in $RUNS; do
    model=${run%%:*}; seed=${run##*:}
    dir=runs/${model}_L1_s${seed}
    if [ -f "$dir/results.json" ]; then
        echo "$(date '+%F %T')  skip $dir (finished)"
        continue
    fi
    echo "$(date '+%F %T')  start $dir"
    python -u scripts/train.py --model "$model" --seed "$seed" $SETTINGS --run_dir "$dir" \
        > "$dir.log" 2>&1
    status=$?
    echo "$(date '+%F %T')  end $dir (exit $status)"
    if [ $status -ne 0 ]; then
        echo "stopping the queue: $dir failed, see $dir.log"
        exit $status
    fi
done
echo "$(date '+%F %T')  all runs finished"
