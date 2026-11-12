"""
Behaviour-policy entry point (Spec S7a Part 3; V4 revised): chooses the
neighbour count and distance by grouped cross-validation on train, then
writes the main (own-split) and sensitivity (train neighbours, Laplace)
kNN probabilities of val and test plus behaviour_policy_meta.json to
<behaviour_policy_dir>/. Run once, before any training run:

    python -m scripts.train_behaviour_policy
"""

from src.training import load_train_config
from src.training.behaviour_policy import DRUGS, VARIANTS, build_behaviour_policy, save_behaviour_policy
from src.transitions import load_transitions


def print_cross_validation_table(table: list[dict]) -> None:
    print(f"{'k':>6}{'distance':>12}{'Brier mean':>12}{'± sd':>9}{'log loss':>11}{'accuracy %':>12}")
    for row in table:
        print(f"{row['neighbour_count']:>6}{row['distance']:>12}{row['brier_mean']:>12.4f}{row['brier_sd']:>9.4f}"
              f"{row['log_loss_mean']:>11.4f}{row['accuracy_mean']:>12.2f}")


def print_validation_metrics(metrics: dict, level_names: list[str]) -> None:
    print(f"{'drug':<14}{'accuracy %':>11}{'most common %':>15}{'cross-entropy':>15}{'Brier':>9}{'ECE':>8}"
          f"{'min p(doctor)':>15}")
    for drug in DRUGS:
        drug_metrics = metrics['per_drug'][drug]
        print(f"{drug:<14}{drug_metrics['accuracy']:>11.2f}{drug_metrics['most_common_level_accuracy']:>15.2f}"
              f"{drug_metrics['cross_entropy']:>15.4f}{drug_metrics['brier']:>9.4f}"
              f"{drug_metrics['expected_calibration_error']:>8.4f}"
              f"{drug_metrics['minimum_probability_of_doctor_level']:>15.3g}")
    print(f"total Brier {metrics['brier_total']:.4f}; total cross-entropy {metrics['cross_entropy_total']:.4f}")
    print("\nPer-level breakdown (% of the visits at that doctor's level predicted correctly; visits in brackets):")
    print(f"{'drug':<14}" + "".join(f"{level_name:>20}" for level_name in level_names))
    for drug in DRUGS:
        cells = []
        for level_name in level_names:
            level = metrics['per_drug'][drug]['per_level'][level_name]
            correct = "—" if level['correct_percent'] is None else f"{level['correct_percent']:.1f}"
            cells.append(f"{correct} ({level['visits']})".rjust(20))
        print(f"{drug:<14}" + "".join(cells))
    print(f"Smallest val probability of the doctor's level: {metrics['minimum_probability_of_doctor_level']:.3g}")


if __name__ == "__main__":
    config = load_train_config()
    transitions_config = config['loaded']['transitions']
    level_names = transitions_config['preprocess']['action_space']['status_levels']
    train_data = load_transitions("train", transitions_config)
    validation_data = load_transitions("val", transitions_config)
    test_data = load_transitions("test", transitions_config)

    result = build_behaviour_policy(train_data, validation_data, test_data, config)
    directory = save_behaviour_policy(result, config)
    meta = result['meta']

    print("\nCross-validation on train (5 folds grouped by patient; Brier and log loss summed over the 8 drugs):")
    print_cross_validation_table(meta['cross_validation_table'])
    print(f"\nChosen: k = {meta['chosen_neighbour_count']}, distance = {meta['chosen_distance']}; "
          f"cross-validation took {meta['cross_validation_seconds']:.0f} s")
    for variant in VARIANTS:
        print(f"\n=== val metrics, {variant} pi_beta ({meta['variants'][variant]}) ===")
        print_validation_metrics(meta['validation_metrics'][variant], level_names)
    print(f"\n{meta['validation_metrics_note']}")
    print(f"Written to {directory}")
