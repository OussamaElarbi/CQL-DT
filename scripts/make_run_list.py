"""
Run-list entry point (Spec S7 Part 9.1-9.2): writes runs/run_lists/<experiment>.csv.

    python -m scripts.make_run_list --experiment E1      # 300 runs from the grids
    python -m scripts.make_run_list --experiment E2      # E2-E5 need runs/selection/selected_settings.csv
"""

import argparse

from src.training import load_train_config
from src.training.run_plan import EXPERIMENTS, make_run_list, run_list_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the run list of one experiment.")
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    arguments = parser.parse_args()

    config = load_train_config()
    run_list = make_run_list(arguments.experiment, config)
    path = run_list_path(arguments.experiment, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_list.to_csv(path, index=False)
    print(f"{arguments.experiment}: {len(run_list)} runs ({run_list['run_name'].nunique()} unique names) -> {path}")
