"""
Training entry point (Spec S7 Part 9.4).

    python -m scripts.train --run-list runs/run_lists/E1.csv            # every run, in order
    python -m scripts.train --run-list runs/run_lists/E1.csv --run-name NAME
    python -m scripts.train --timing-steps 1000                         # time CPU and MPS, writes nothing

--run-list trains every run of the list in order: a run whose
run_summary.json is final is skipped, an unfinished one resumes from its
checkpoints/latest.pt. Stopping by hand (Ctrl-C) and rerunning the same
command continues from the last checkpoint. runs/reference_values.json (the
doctors' and the doctor-copying val values) is written first if missing or
stale.

--timing-steps N trains one E1 setting (alpha 1, lambda 0.5, gamma 0.99,
seed 0) for N steps plus one evaluation on each device (cpu, and mps if
available, unless --device is given) and prints the time per step, per
evaluation, per run and for E1.
"""

import argparse

from src.training import load_train_config
from src.training.evaluation import read_reference_values, write_reference_values
from src.training.run_logging import epsilon_key
from src.training.run_plan import read_run_list
from src.training.trainer import load_run_inputs, timing_run, train_run


def ensure_reference_values(config, inputs) -> dict:
    """runs/reference_values.json, written if missing or computed on other transitions or another behaviour policy."""
    try:
        return read_reference_values(config)
    except (FileNotFoundError, ValueError):
        probabilities = {"main": inputs.behaviour_probabilities,
                         "train_laplace": inputs.behaviour_probabilities_train_laplace}
        return write_reference_values(config, inputs.validation_data, probabilities, inputs.cohort_rows,
                                      inputs.rule_settings, inputs.train_data)


def print_reference_values(reference_values: dict, config: dict) -> None:
    """The doctors' values and the doctor-copying policy (both pi_beta variants) at the main epsilon (V12)."""
    main_epsilon = config['evaluation']['main_epsilon']
    main_key = epsilon_key(main_epsilon)
    doctors_phwis = reference_values['doctors_phwis']
    doctors_ci = reference_values['doctors_patient_bootstrap_ci']
    print(f"Doctors (val): mean return {reference_values['mean_patient_return']:.4f}, PHWIS {doctors_phwis:.4f} "
          f"(patient bootstrap 95% CI [{doctors_ci['low']:.4f}, {doctors_ci['high']:.4f}]), "
          f"plain WIS {reference_values['doctors_wis']:.4f}, ESS {reference_values['doctors_ess']:.1f}, "
          f"TCVR {reference_values['tcvr_all_visits']:.2f}%")
    for variant, values in reference_values['doctor_copying_policy'].items():
        at_main = values[main_key]
        print(f"Doctor-copying policy ({variant} pi_beta, eps {main_epsilon:g}): PHWIS {at_main['phwis']:.4f} "
              f"(gap to doctors {at_main['phwis'] - doctors_phwis:+.4f}), plain WIS {at_main['wis']:.4f}, "
              f"ESS {at_main['ess']:.1f}, group ESS 2/3 visits {at_main['group_ess_2_visits']:.1f}/"
              f"{at_main['group_ess_3_visits']:.1f}, truncated patients {at_main['truncated_patients']}, "
              f"fully concordant patients {values['fully_concordant_patients']}, "
              f"agreement (all drugs) {values['agreement_all_drugs']:.2f}%, TCVR {values['tcvr_all_visits']:.2f}%")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train factored CQL runs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-list", help="run-list CSV (runs/run_lists/<experiment>.csv)")
    mode.add_argument("--timing-steps", type=int, help="time N steps + one evaluation; writes nothing")
    parser.add_argument("--run-name", help="train only this run of --run-list")
    parser.add_argument("--device", choices=["cpu", "mps"], help="override training.device")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    config = load_train_config()
    inputs = load_run_inputs(config)

    if arguments.timing_steps is not None:
        import torch

        devices = [arguments.device] if arguments.device else (
            ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"])
        for device_name in devices:
            timing_run(config, arguments.timing_steps, device_name, inputs)
    else:
        reference_values = ensure_reference_values(config, inputs)
        print_reference_values(reference_values, config)
        run_list = read_run_list(arguments.run_list)
        if arguments.run_name:
            run_list = [run for run in run_list if run['run_name'] == arguments.run_name]
            if not run_list:
                raise SystemExit(f"{arguments.run_name} is not in {arguments.run_list}.")
        for position, run_settings in enumerate(run_list, start=1):
            print(f"\n=== run {position}/{len(run_list)}: {run_settings['run_name']} ===")
            train_run(run_settings, config, inputs, device_name=arguments.device)
