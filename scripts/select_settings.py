"""
Selection entry point (Spec S7 Part 9.3, revised by S7c Part 4; V9, V10, T11): rebuilds
runs_index.csv, scores every E1 setting by the IQM over seeds of the main-epsilon PHWIS
(seed bootstrap 95% CI), keeps the settings whose IQM TCVR <= the doctors', chooses the
best per discount, and adds a patient bootstrap 95% CI for each chosen setting. Writes
runs/selection/selected_settings.csv and runs/selection/selection_report.md.

    python -m scripts.select_settings --experiment E1
"""

import argparse

from src.training import load_train_config, rebuild_runs_index
from src.training.evaluation import patient_returns, read_reference_values, stay_lengths
from src.training.run_plan import add_patient_bootstrap, select_settings, selected_settings_path, selection_report
from src.transitions import load_transitions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Choose the best E1 setting per discount.")
    parser.add_argument("--experiment", default="E1", choices=["E1"])
    parser.parse_args()

    config = load_train_config()
    index = rebuild_runs_index(config['runs_dir'])
    if index.empty:
        raise SystemExit("No run_summary.json found under runs/: nothing to select.")
    reference_values = read_reference_values(config)

    selection = select_settings(index, reference_values['tcvr_all_visits'], config)
    if not selection['selected'].empty:
        validation_data = load_transitions("val", config['loaded']['transitions'])
        returns = patient_returns(validation_data[f"tier2_{config['reward']['tier2_variant']}"],
                                  validation_data['patient_nbr'], validation_data['visit_index'],
                                  config['evaluation']['evaluation_discount'])
        selection['selected'] = add_patient_bootstrap(selection['selected'], returns,
                                                      stay_lengths(validation_data['patient_nbr']), config)
    output_path = selected_settings_path(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selection['selected'].to_csv(output_path, index=False)
    report = selection_report(selection, reference_values, config, list(config['grids']['discount']))
    (output_path.parent / "selection_report.md").write_text(report)
    print(report)
    print(f"Written {output_path} and {output_path.parent / 'selection_report.md'}")
