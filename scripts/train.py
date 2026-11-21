"""
Training entry point (Spec S7 Part 9.4).

    python -m scripts.train --run-list runs/run_lists/E1.csv            # every run, in order
    python -m scripts.train --run-list runs/run_lists/E1.csv --run-name NAME
    python -m scripts.train --timing-steps 1000                         # time CPU and MPS, writes nothing

--run-list trains every run of the list in order: a run whose
run_summary.json is final is skipped, an unfinished one resumes from its
checkpoints/latest.pt. Stopping by hand (Ctrl-C) and rerunning the same
command continues from the last checkpoint. runs/reference_values.json (the
doctors' val values and the doctors' softened policy, S7e-A) is written
first if missing or stale.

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
        return write_reference_values(config, inputs.validation_data, {"main": inputs.behaviour_probabilities},
                                      inputs.cohort_rows,
                                      inputs.rule_settings, inputs.train_data)


def print_reference_values(reference_values: dict, config: dict) -> None:
    """The doctors' val values (mean return, TCVR) and the doctors' softened policy at the main epsilon."""
    main_epsilon = config['evaluation']['main_epsilon']
    softened = reference_values['doctors_softened'][epsilon_key(main_epsilon)]
    print(f"Doctors (val): mean return {reference_values['mean_patient_return']:.4f}, "
          f"TCVR {reference_values['tcvr_all_visits']:.2f}%")
    print(f"Doctors' softened policy at eps {main_epsilon:g}: PHWIS {softened['phwis']:.4f}, "
          f"plain WIS {softened['wis']:.4f}, ESS {softened['ess']:.1f} (sum w {softened['sum_weights']:.4g}, "
          f"sum w^2 {softened['sum_squared_weights']:.4g}), group ESS {softened['group_ess_total']:.1f}")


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
