"""
Training plots of one run (Spec S7 Part 9.5, S7a Part 7), from train_metrics.csv and
validation_metrics.csv, saved to runs/<run_name>/plots/:

- training.png: TD loss, CQL penalty, mean Q-values with the divergence
  bound +-B (B = q_value_bound in run_config.yaml), per-drug Q-value
  margin, gradient norm, training speed;
- validation.png: PHWIS (with plain WIS as a secondary line, the doctors'
  mean return and the doctors' softened policy line) and the plain and
  group ESS (with the doctors' softened policy's) at the main epsilon,
  TCVR against the doctors' line,
  agreement;
- recommended_shares.png: the distribution of recommended levels per drug,
  agent at one evaluation vs the clinicians (Nambiar et al. 2023, Figure 1).

    python -m scripts.plot_training --run-name NAME [--evaluation-step STEP]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.training import load_train_config  # noqa: E402
from src.training.evaluation import read_reference_values  # noqa: E402
from src.training.run_logging import epsilon_key, run_directory  # noqa: E402
from src.training.trainer import DRUGS  # noqa: E402


def plot_training_metrics(train_log: pd.DataFrame, bound: float, title: str, path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    steps = train_log['step']
    axes[0, 0].plot(steps, train_log['td_loss'])
    axes[0, 0].set(title="TD loss (mean squared TD error)", ylabel="TD loss (log scale)", yscale="log")

    axes[0, 1].plot(steps, train_log['cql_penalty_total'], color="black", label="total (sum over drugs)")
    for drug in DRUGS:
        axes[0, 1].plot(steps, train_log[f"cql_penalty_{drug}"], linewidth=0.8, label=drug)
    axes[0, 1].set(title="CQL penalty per drug and total", ylabel="penalty")
    axes[0, 1].legend(fontsize=7)

    axes[0, 2].plot(steps, train_log['mean_q_clinician_action'], label="mean Q(s, a^clin), clinician's levels")
    axes[0, 2].plot(steps, train_log['mean_q_greedy_action'], label="mean Q(s, a^greedy), greedy levels")
    for sign, label in ((1, f"divergence bound ±B, B = {bound:.4g}"), (-1, None)):
        axes[0, 2].axhline(sign * bound, color="red", linestyle="--", linewidth=0.8, label=label)
    largest_q = train_log[['mean_q_clinician_action', 'mean_q_greedy_action']].abs().to_numpy().max()
    view_limit = max(bound, largest_q) * 1.1
    axes[0, 2].set_ylim(-view_limit, view_limit)
    axes[0, 2].set(title="Mean Q-values: Q(s, a^clin) and Q(s, a^greedy),\nwith divergence bound ±B",
                   ylabel="Q-value")
    axes[0, 2].legend(fontsize=7)

    for drug in DRUGS:
        axes[1, 0].plot(steps, train_log[f"q_margin_{drug}"], linewidth=0.8, label=drug)
    axes[1, 0].set(title="Per-drug Q-value margin of the greedy level over the clinician's level:\n"
                         "max_l q_d(s, l) − q_d(s, a_d^clin)", ylabel="Q-value difference")
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].plot(steps, train_log['gradient_norm'])
    axes[1, 1].set(title="Gradient norm", ylabel="norm (log scale)", yscale="log")

    axes[1, 2].plot(steps, train_log['seconds_per_step'] * 1000)
    axes[1, 2].set(title="Training speed", ylabel="ms per step")
    for axis in axes.flat:
        axis.set_xlabel("gradient step")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_validation_metrics(validation_log: pd.DataFrame, reference_values: dict, config: dict, title: str,
                            path) -> None:
    main_epsilon = config['evaluation']['main_epsilon']
    main_key = epsilon_key(main_epsilon)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    steps = validation_log['step']
    axes[0, 0].plot(steps, validation_log[f"phwis_{main_key}"], marker="o", label="agent, PHWIS")
    axes[0, 0].plot(steps, validation_log[f"wis_{main_key}"], color="grey", linewidth=0.8,
                    label="plain WIS (length-biased, secondary)")
    axes[0, 0].axhline(reference_values['mean_patient_return'], color="black", linestyle="--",
                       label=f"doctors' mean return ({reference_values['mean_patient_return']:.4f})")
    softened = reference_values['doctors_softened'][main_key]
    axes[0, 0].axhline(softened['phwis'], color="tab:orange", linestyle=":",
                       label=f"doctors' softened policy ({softened['phwis']:.4f})")
    axes[0, 0].set(title=f"Per-horizon WIS of the readmission return (Doroudi et al. 2018), ε = {main_epsilon:g}",
                   ylabel="PHWIS")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(steps, validation_log[f"ess_{main_key}"], marker="o", color="tab:blue", label="agent, plain ESS")
    axes[0, 1].axhline(softened['ess'], color="tab:blue", linestyle=":",
                       label=f"doctors' softened policy, plain ESS ({softened['ess']:.1f})")
    group_column = f"group_ess_total_{main_key}"
    if group_column in validation_log:
        axes[0, 1].plot(steps, validation_log[group_column], marker="s", color="tab:green",
                        label="agent, group ESS (reported only)")
    axes[0, 1].axhline(softened['group_ess_total'], color="tab:green", linestyle=":",
                       label=f"doctors' softened policy, group ESS ({softened['group_ess_total']:.1f})")
    axes[0, 1].set(title=f"Plain ESS = (Σw)² / Σw² over all val patients and group ESS = Σ_l ESS_l, "
                         f"ε = {main_epsilon:g}", ylabel="ESS (patients)")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(steps, validation_log['tcvr_all_visits'], marker="o", label="agent, all visits")
    axes[1, 0].plot(steps, validation_log['tcvr_first_visits'], marker=".", label="agent, first visits")
    axes[1, 0].axhline(reference_values['tcvr_all_visits'], color="grey", linestyle="--", label="doctors, all")
    axes[1, 0].axhline(reference_values['tcvr_first_visits'], color="grey", linestyle=":", label="doctors, first")
    axes[1, 0].set(title="TCVR %", ylabel="% of visits")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(steps, validation_log['agreement_all_drugs'], color="black", marker="o", label="all 8")
    for drug in DRUGS:
        axes[1, 1].plot(steps, validation_log[f"agreement_{drug}"], linewidth=0.8, label=drug)
    axes[1, 1].set(title="Agreement with doctors %", ylabel="% of visits")
    axes[1, 1].legend(fontsize=7)
    for axis in axes.flat:
        axis.set_xlabel("gradient step")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_recommended_shares(evaluation_row: pd.Series, reference_values: dict, level_names: list[str],
                            run_name: str, path) -> None:
    """2 x 4 panels, one per drug: grouped bars of the agent's and the doctors' level shares on val."""
    figure, axes = plt.subplots(2, 4, figsize=(16, 8))
    positions = np.arange(len(level_names))
    bar_width = 0.38
    for axis, drug in zip(axes.flat, DRUGS):
        agent_shares = [float(evaluation_row[f"recommended_share_{drug}_{level}"]) for level in level_names]
        doctor_shares = [float(reference_values['doctors_level_shares'][drug][level]) for level in level_names]
        agent_bars = axis.bar(positions - bar_width / 2, agent_shares, bar_width, label="agent")
        doctor_bars = axis.bar(positions + bar_width / 2, doctor_shares, bar_width, label="clinicians")
        for bars in (agent_bars, doctor_bars):
            for bar in bars:
                axis.annotate(f"{bar.get_height():.1f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                              ha="center", va="bottom", fontsize=7)
        axis.set(title=drug, xticks=positions, xticklabels=level_names, ylabel="% of val visits", ylim=(0, 110))
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(f"Distribution of recommended levels on val: agent (step {int(evaluation_row['step'])}) "
                    f"vs clinicians\n{run_name}")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the training and validation curves of one run.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--evaluation-step", type=int, help="evaluation of recommended_shares.png (default: last)")
    arguments = parser.parse_args()

    config = load_train_config()
    run_dir = run_directory(arguments.run_name, config)
    with open(run_dir / "run_config.yaml") as file:
        run_config = yaml.safe_load(file)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    plot_training_metrics(pd.read_csv(run_dir / "train_metrics.csv"), run_config['q_value_bound'],
                          arguments.run_name, plots_dir / "training.png")
    validation_path = run_dir / "validation_metrics.csv"
    if validation_path.exists():
        validation_log = pd.read_csv(validation_path)
        reference_values = read_reference_values(config)
        plot_validation_metrics(validation_log, reference_values, config, arguments.run_name,
                                plots_dir / "validation.png")
        if arguments.evaluation_step is None:
            evaluation_row = validation_log.iloc[-1]
        else:
            matching = validation_log[validation_log['step'] == arguments.evaluation_step]
            if matching.empty:
                raise SystemExit(f"No evaluation at step {arguments.evaluation_step}; "
                                 f"available: {list(validation_log['step'])}.")
            evaluation_row = matching.iloc[0]
        level_names = config['loaded']['transitions']['preprocess']['action_space']['status_levels']
        plot_recommended_shares(evaluation_row, reference_values, level_names, arguments.run_name,
                                plots_dir / "recommended_shares.png")
    print(f"Plots written to {plots_dir}")
