"""
Run-list entry point (Spec S7 Part 9.1-9.2, S7d Part 3, S7e Part 8): writes runs/run_lists/<experiment>.csv.

    python -m scripts.make_run_list --experiment E1      # 480 runs from the grids (8 alpha, seeds 0-4)
    python -m scripts.make_run_list --experiment E2      # E2-E6 (seeds 5-9) need runs/selection/selected_settings.csv

E2-E6 are built from the main selection (never the outcome-only one), one
chosen setting per discount; a discount with no chosen setting is left
out and named on the console.
"""

import argparse

from src.training import load_train_config
from src.training.run_plan import (
    EXPERIMENTS,
    TUNING_EXPERIMENTS,
    format_number,
    make_run_list,
    missing_discounts,
    read_selected_settings,
    run_list_path,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the run list of one experiment.")
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    arguments = parser.parse_args()

    config = load_train_config()
    selected = None
    if arguments.experiment not in TUNING_EXPERIMENTS:
        try:
            selected = read_selected_settings(config, arguments.experiment)
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from error
        missing = missing_discounts(selected, config)
        if missing:
            print(f"{arguments.experiment}: no chosen setting for discount "
                  f"{', '.join(format_number(discount) for discount in missing)}; left out of the run list.")
    run_list = make_run_list(arguments.experiment, config, selected)
    path = run_list_path(arguments.experiment, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_list.to_csv(path, index=False)
    print(f"{arguments.experiment}: {len(run_list)} runs ({run_list['run_name'].nunique()} unique names) -> {path}")
