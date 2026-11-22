#!/bin/bash
# Full rerun (Spec S7e): E1 -> frontier plots -> pause -> selection -> E2 -> E3 -> E4 -> E5 -> E6
#
# Start:   caffeinate -i bash run_all_experiments.sh
# Safe to stop (Ctrl-C) and start again with the same command: finished runs are skipped and an
# unfinished run resumes from checkpoints/latest.pt.
# After E1 the script writes runs/selection/frontier_report.md and stops while selection.ess_cutoff
# is null. Set it in configs/train.yaml, then start the script again.
# The selection is made once (runs/selection/.selection_made). To redo it with another ess_cutoff, delete that
# file and the E2-E6 run folders built from the old choice, then start this script again.
# A run stops early only if its loss or Q becomes NaN or infinite (stopped_non_finite).
# The script stops only at a real error.

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_DIR="$HOME/Documents/UKM/Research/Code/CQL-DT"
LOG_DIR="runs/logs"
SELECTION_MARKER="runs/selection/.selection_made"

cd "$PROJECT_DIR"
mkdir -p "$LOG_DIR"

run_experiment() {
    local experiment_name="$1"
    echo "=== $(date '+%Y-%m-%d %H:%M') starting ${experiment_name} ==="
    python3 -m scripts.make_run_list --experiment "$experiment_name"
    python3 -m scripts.train --run-list "runs/run_lists/${experiment_name}.csv" 2>&1 \
        | tee -a "${LOG_DIR}/${experiment_name}.log"
    echo "=== $(date '+%Y-%m-%d %H:%M') finished ${experiment_name} ==="
}

# 1. E1 (all 8 alpha values, seeds 0-4)
run_experiment E1
python3 -m scripts.convert_train_logs --experiment E1     # S7f Part 5: 1,000-step train_metrics.csv rows

# 2. Frontier phase, then pause until the cutoff is set
if [ ! -f "$SELECTION_MARKER" ]; then
    CUTOFF=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/train.yaml'))['selection']['ess_cutoff'])")
    if [ "$CUTOFF" = "None" ]; then
        python3 -m scripts.select_settings --phase frontier 2>&1 | tee "${LOG_DIR}/frontier.log"
        echo "Read runs/selection/frontier_report.md and the plots, set selection.ess_cutoff in configs/train.yaml, then start this script again."
        exit 0
    fi
    python3 -m scripts.select_settings --phase select 2>&1 | tee "${LOG_DIR}/selection.log"
    date '+%Y-%m-%d %H:%M' > "$SELECTION_MARKER"
fi

# 3. E2 to E6 (seeds 5-9), each after the previous one has finished
for experiment_name in E2 E3 E4 E5 E6; do
    run_experiment "$experiment_name"
done

echo "All experiments finished: $(date '+%Y-%m-%d %H:%M')"
