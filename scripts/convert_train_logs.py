"""
Convert the train_metrics.csv files of one experiment to one row per `every` steps (Spec S7f Part 5, F-D6).

    python -m scripts.convert_train_logs --experiment E1 [--every 1000]

Only runs whose run_summary.json status is final are converted (a running
or paused run still appends rows). Each row is the weighted mean of the
old rows of its bucket (run_logging.convert_train_log). Logging touches no
gradient and no random number, so no run is retrained. Idempotent: a file
already at `every`-step rows is not rewritten.
"""

import argparse

from src.training import load_train_config
from src.training.run_logging import FINAL_STATUSES, convert_train_log, read_run_summary
from src.transitions import project_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge train_metrics.csv rows into fixed-size step buckets.")
    parser.add_argument("--experiment", default="E1")
    parser.add_argument("--every", type=int, default=1000)
    arguments = parser.parse_args()

    config = load_train_config()
    converted = skipped = not_final = 0
    for run_dir in sorted(project_path(config['runs_dir']).glob(f"{arguments.experiment}_*")):
        summary = read_run_summary(run_dir)
        log_path = run_dir / "train_metrics.csv"
        if summary is None or summary['run_settings'].get('experiment') != arguments.experiment:
            continue
        if summary['status'] not in FINAL_STATUSES:
            not_final += 1
            continue
        if log_path.exists() and convert_train_log(log_path, arguments.every):
            converted += 1
        else:
            skipped += 1
    print(f"{arguments.experiment}: {converted} train_metrics.csv files converted to {arguments.every}-step rows, "
          f"{skipped} skipped (already converted or no log), {not_final} not final (left as they are).")
