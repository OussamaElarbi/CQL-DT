"""
Read-only check before continuing the early-stopped runs of one experiment (Spec S7f Part 3.6, F-D4).

    python -m scripts.check_continuation --experiment E1

Prints the counts by status (runs/runs_index.csv) and, for every run whose
status is not final (run_logging.FINAL_STATUSES), the step it continues
from and the steps left: run_name | status | from step | steps left. For
each such run, checkpoints/latest.pt must exist, its progress['step'] must
equal steps_done in run_summary.json and the step must not be above
training.total_steps. A run stopped exactly at total_steps (the patience
rule fired at the last evaluation) has 0 steps left: train_run only
rewrites its status as completed. Runs that will first make an evaluation
missed at their stop step (a Q-bound stop at an evaluation step) are
counted.
Prints the total steps left and the time at 0.0015 s per step. Exits with
code 1 and the list of failing runs if any check fails. Writes nothing.
"""

import argparse
import sys

import pandas as pd
import torch

from src.training import load_train_config
from src.training.run_logging import FINAL_STATUSES, read_run_summary, read_runs_index, run_directory

SECONDS_PER_STEP = 0.0015

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check that the unfinished runs of an experiment can continue.")
    parser.add_argument("--experiment", default="E1")
    arguments = parser.parse_args()

    config = load_train_config()
    training = config['training']
    total_steps = training['total_steps']
    index = read_runs_index(f"{config['runs_dir']}/runs_index.csv")
    runs = index[index['experiment'] == arguments.experiment]
    print(f"{arguments.experiment}: {len(runs)} runs in runs_index.csv")
    for status, count in runs['status'].value_counts().items():
        print(f"  {status}: {count}")

    to_continue = runs[~runs['status'].isin(FINAL_STATUSES)].sort_values('run_name')
    failures, steps_left_total, missed_evaluations, at_budget = [], 0, 0, 0
    print(f"\n{len(to_continue)} runs to continue, {len(runs) - len(to_continue)} final "
          f"({', '.join(FINAL_STATUSES)}):")
    print("run_name | status | from step | steps left")
    for _, run in to_continue.iterrows():
        run_dir = run_directory(run['run_name'], config)
        latest_path = run_dir / "checkpoints" / "latest.pt"
        summary = read_run_summary(run_dir)
        if summary is None:
            failures.append(f"{run['run_name']}: no run_summary.json")
            continue
        if not latest_path.exists():
            failures.append(f"{run['run_name']}: no checkpoints/latest.pt")
            continue
        step = int(torch.load(latest_path, map_location="cpu", weights_only=False)['progress']['step'])
        if step != int(summary['steps_done']):
            failures.append(f"{run['run_name']}: latest.pt at step {step}, run_summary.json steps_done "
                            f"{summary['steps_done']}")
            continue
        if step > total_steps:
            failures.append(f"{run['run_name']}: latest.pt at step {step}, above total_steps {total_steps}")
            continue
        validation_path = run_dir / "validation_metrics.csv"
        last_evaluation = (int(pd.read_csv(validation_path)['step'].max())
                           if validation_path.exists() and validation_path.stat().st_size > 0 else 0)
        if step % training['evaluate_every_steps'] == 0 and last_evaluation < step:
            missed_evaluations += 1
        steps_left = total_steps - step
        steps_left_total += steps_left
        at_budget += steps_left == 0
        print(f"{run['run_name']} | {run['status']} | {step} | {steps_left}")

    print(f"\nTotal steps left: {steps_left_total:,}; about {steps_left_total * SECONDS_PER_STEP / 3600:.1f} h "
          f"at {SECONDS_PER_STEP} s per step (evaluations not included).")
    print(f"Runs already at {total_steps:,} steps (0 steps left, only relabelled completed): {at_budget}.")
    print(f"Runs that first make the evaluation missed at their stop step: {missed_evaluations}.")
    if failures:
        print(f"\n{len(failures)} runs fail the check; do not continue:")
        print("\n".join(f"- {failure}" for failure in failures))
        sys.exit(1)
    print("All checks passed.")
