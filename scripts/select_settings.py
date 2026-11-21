"""
Selection entry point (Spec S7e Part 6): rebuilds runs_index.csv and scores every E1 setting by the mean and
sample SD over seeds of its run scores, in two phases.

    python -m scripts.select_settings --phase frontier   # table, frontier plots, frontier_report.md; chooses nothing
    python -m scripts.select_settings --phase select     # needs selection.ess_cutoff and a finished E1

Written to runs/selection/: setting_table.csv, frontier_report.md and the
figures of scripts/plot_frontier.py (plots/); the selection phase adds
selected_settings.csv (main rule, used for E2-E6),
selected_settings_outcome_only.csv and rule_b_settings.csv (reported
only), cutoff_sweep.csv and selection_report.md.

--phase select exits with a non-zero status if selection.ess_cutoff is
null or an E1 run is missing or unfinished.
"""

import argparse

from scripts.plot_frontier import make_frontier_plots
from src.training import load_train_config, rebuild_runs_index
from src.training.evaluation import read_reference_values
from src.training.run_plan import PHASES, selection_directory, write_phase_outputs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frontier phase or selection phase of the E1 tuning runs.")
    parser.add_argument("--phase", required=True, choices=PHASES)
    arguments = parser.parse_args()

    config = load_train_config()
    index = rebuild_runs_index(config['runs_dir'])
    if index.empty:
        raise SystemExit("No run_summary.json found under runs/: nothing to select.")
    reference_values = read_reference_values(config)
    try:
        result = write_phase_outputs(arguments.phase, index, reference_values, config)
    except ValueError as error:
        raise SystemExit(f"select_settings --phase {arguments.phase}: {error}") from error
    plot_paths = make_frontier_plots(result, index, reference_values, config)
    output_dir = selection_directory(config)
    report_name = "frontier_report.md" if arguments.phase == "frontier" else "selection_report.md"
    print((output_dir / report_name).read_text())
    print(f"Written to {output_dir}: setting_table.csv, frontier_report.md"
          + (", selected_settings.csv (main rule, used for E2-E6), selected_settings_outcome_only.csv, "
             "rule_b_settings.csv, cutoff_sweep.csv, selection_report.md" if arguments.phase == "select" else "")
          + f", and {len(plot_paths)} figures in plots/.")
    if arguments.phase == "frontier":
        print("Set selection.ess_cutoff in configs/train.yaml after reading runs/selection/frontier_report.md, "
              "then start the script again.")
