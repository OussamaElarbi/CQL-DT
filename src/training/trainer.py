"""
Factored CQL training loop with checkpoints, resume and logs (Spec S7 Part 7, S7a Part 6; T1-T9, T12).

train_run(run_settings, config) trains one run of a run list into
runs/<run_name>/ (run_logging documents the files):

1. Set up: seeds (Python, NumPy, torch; deterministic algorithms on CPU),
   train and val transitions, the val behaviour probabilities and cohort
   rows, the Q-network, its target copy, Adam and the sampler.
2. Resume: if checkpoints/latest.pt exists and run_summary.json is not
   final, everything is restored (networks, optimiser, step, every RNG
   state, best-so-far, patience and divergence counters, the partial log
   window) and the logs are cut back to the checkpoint step.
3. Each step: sample, Bellman target from the target network (no grad),
   TD loss + cql_alpha * CQL penalty, Adam step, soft target update.
4. Every log_every_steps: one train_metrics.csv row (means over the window)
   and the divergence check (T9): |mean Q(s, a^clin)| above
   q_value_bound(discount, longest train stay) on consecutive log rows.
5. Every evaluate_every_steps: evaluate_checkpoint on val, one
   validation_metrics.csv row, best.pt on a main-epsilon PHWIS
   improvement, patience (T9: patience_evaluations without improvement).
6. End: run_summary.json and runs_index.csv.

The training reward (T2) is computed once for every train row and indexed
per batch; done flags and sample weights follow the link variant (T12):
main = done and weight 1, S2 = done and link_loss_weight, S3 =
done_cut_at_link and weight 1.

The Tier-2 part of the training reward is tier2_<tier2_variant> of the run
(S7d): 'main' everywhere except E6 (run2, run3). E6 changes the training
reward only; every model is scored on the same yardstick (V1): PHWIS,
plain WIS and the reference values keep using tier2_main, and so do the
sampler strata (the readmission label is the same whatever the scoring).
"""

from __future__ import annotations

import copy
import random
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from src.action_space import ACTION_COLS
from src.training.behaviour_policy import behaviour_policy_hashes, load_behaviour_probabilities
from src.training.evaluation import evaluate_checkpoint, load_validation_cohort
from src.training.losses import cql_penalty_per_drug, q_of_doctor_action, td_loss, td_target, training_reward
from src.training.networks import FactoredQNetwork
from src.training.run_logging import (
    FINAL_STATUSES,
    LINK_VARIANTS,
    TIER2_VARIANTS,
    CsvLog,
    check_run_config_matches,
    epsilon_key,
    read_run_summary,
    rebuild_runs_index,
    run_directory,
    tier2_variant_of,
    transitions_meta,
    truncate_log_after_step,
    write_run_config,
    write_run_summary,
)
from src.training.sampler import format_sampler_summary, make_sampler
from src.transitions import load_transitions

DRUGS = [action_column.removeprefix("action_") for action_column in ACTION_COLS]
TRAIN_METRIC_COLUMNS = (["step", "td_loss", "cql_penalty_total"] + [f"cql_penalty_{drug}" for drug in DRUGS]
                        + ["mean_q_clinician_action", "mean_q_greedy_action"]
                        + [f"q_margin_{drug}" for drug in DRUGS]
                        + ["gradient_norm", "seconds_per_step"])
TIMING_SETTINGS = {"run_name": "timing", "experiment": "timing", "cql_alpha": 1.0, "tier1_weight": 0.5,
                   "discount": 0.99, "seed": 0, "sampler": "rule_firing_half", "link_variant": "main",
                   "tier2_variant": "main"}


# ---------------------------------------------------------------- inputs and settings

@dataclass
class RunInputs:
    """Everything a run reads, loaded once and shared by the runs of a run list."""
    train_data: dict
    validation_data: dict
    behaviour_probabilities: np.ndarray                  # main pi_beta of val (own-split kNN)
    behaviour_probabilities_train_laplace: np.ndarray    # sensitivity pi_beta of val (reference values only)
    cohort_rows: pd.DataFrame
    rule_settings: dict
    state_columns: list[str]
    longest_train_stay: int                              # most visits of one train patient (T9)


def longest_stay(patient_ids: np.ndarray) -> int:
    """The largest number of visits of one patient."""
    return int(np.unique(np.asarray(patient_ids), return_counts=True)[1].max())


def load_run_inputs(config: dict) -> RunInputs:
    transitions_config = config['loaded']['transitions']
    train_data = load_transitions("train", transitions_config)
    validation_data = load_transitions("val", transitions_config)
    behaviour_probabilities = load_behaviour_probabilities("val", config, "main")
    behaviour_probabilities_train_laplace = load_behaviour_probabilities("val", config, "train_laplace")
    cohort_rows, rule_settings = load_validation_cohort(config, validation_data)
    return RunInputs(train_data, validation_data, behaviour_probabilities, behaviour_probabilities_train_laplace,
                     cohort_rows, rule_settings, transitions_meta(config)['state_columns'],
                     longest_stay(train_data['patient_nbr']))


def normalise_run_settings(run_settings: dict) -> dict:
    """
    Run-list row -> typed settings (floats, int seed, str names); raises on an unknown variant.

    A row without tier2_variant (a run list written before S7d) means 'main'.
    """
    settings = {
        "run_name": str(run_settings['run_name']),
        "experiment": str(run_settings['experiment']),
        "cql_alpha": float(run_settings['cql_alpha']),
        "tier1_weight": float(run_settings['tier1_weight']),
        "discount": float(run_settings['discount']),
        "seed": int(run_settings['seed']),
        "sampler": str(run_settings['sampler']),
        "link_variant": str(run_settings['link_variant']),
        "tier2_variant": tier2_variant_of(run_settings),
    }
    if settings['link_variant'] not in LINK_VARIANTS:
        raise ValueError(f"Unknown link_variant {settings['link_variant']!r}: expected one of {LINK_VARIANTS}.")
    if settings['tier2_variant'] not in TIER2_VARIANTS:
        raise ValueError(f"Unknown tier2_variant {settings['tier2_variant']!r}: expected one of {TIER2_VARIANTS}.")
    return settings


def resolve_device(device_name: str) -> torch.device:
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' requested but torch.backends.mps is not available.")
    if device_name not in ("cpu", "mps"):
        raise ValueError(f"Unknown device {device_name!r}: expected 'cpu' or 'mps'.")
    return torch.device(device_name)


def q_value_bound(discount: float, longest_stay: int) -> float:
    """
    T9 (S7a): |mean Q(s, a)| above (1 - discount ** longest_stay) / (1 - discount) means divergence.

    Rewards lie in [-1, 0.5], so |Q| cannot exceed the geometric sum of
    the discount over the longest stay. Sutton & Barto (2018, section 3.3):
    "If gamma < 1, the infinite sum in (3.8) has a finite value as long as
    the reward sequence {R_k} is bounded"; here the sum is cut at the
    longest patient stay of the train split. longest_stay for discount = 1,
    1 for discount = 0.
    """
    if discount >= 1.0:
        return float(longest_stay)
    return (1.0 - discount ** longest_stay) / (1.0 - discount)


def set_seeds(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(device.type == "cpu")


# ---------------------------------------------------------------- agent and one step

@dataclass
class Agent:
    q_network: FactoredQNetwork
    target_network: FactoredQNetwork
    optimiser: torch.optim.Optimizer


def build_agent(state_size: int, config: dict, device: torch.device) -> Agent:
    network_settings = config['network']
    q_network = FactoredQNetwork(state_size, network_settings['hidden_sizes'], network_settings['number_of_drugs'],
                                 network_settings['number_of_levels']).to(device)
    target_network = copy.deepcopy(q_network)
    for parameter in target_network.parameters():
        parameter.requires_grad_(False)
    optimiser = torch.optim.Adam(q_network.parameters(), lr=config['training']['learning_rate'])
    return Agent(q_network, target_network, optimiser)


def training_tensors(train_data: dict, run_settings: dict, config: dict, device: torch.device) -> dict:
    """
    Train arrays on the device: states, next states, doctor levels, rewards (T2), done flags and weights (T12).

    The reward uses tier2_<run_settings['tier2_variant']> of train.npz ('main' if the run has none).
    E6 changes the training reward only; every model is scored on the same yardstick (V1).

    Raises
    ------
    KeyError
        If train.npz has no tier2_<variant> array.
    """
    tier2_array_name = f"tier2_{tier2_variant_of(run_settings)}"
    if tier2_array_name not in train_data:
        raise KeyError(f"train.npz has no {tier2_array_name!r} array: tier2_variant "
                       f"{tier2_variant_of(run_settings)!r} was not built (transitions.yaml tier2_variants).")
    tier2 = train_data[tier2_array_name].astype(np.float32)
    rewards = training_reward(train_data['tier1'].astype(np.float32), tier2, run_settings['tier1_weight'],
                              config['reward']['tier1_scale']).astype(np.float32)
    link_variant = run_settings['link_variant']
    done_flags = train_data['done_cut_at_link'] if link_variant == "S3" else train_data['done']
    sample_weights = (train_data['link_loss_weight'] if link_variant == "S2"
                      else np.ones(len(rewards), dtype=np.float32))

    def to_device(array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array)).to(device=device, dtype=dtype)

    return {
        "states": to_device(train_data['state'], torch.float32),
        "next_states": to_device(train_data['next_state'], torch.float32),
        "doctor_levels": to_device(train_data['action'], torch.long),
        "rewards": to_device(rewards, torch.float32),
        "done_flags": to_device(done_flags, torch.float32),
        "sample_weights": to_device(sample_weights, torch.float32),
    }


def soft_update(target_network: torch.nn.Module, q_network: torch.nn.Module, target_update_rate: float) -> None:
    """theta_target <- rate * theta + (1 - rate) * theta_target (T3)."""
    with torch.no_grad():
        for target_parameter, parameter in zip(target_network.parameters(), q_network.parameters()):
            target_parameter.mul_(1.0 - target_update_rate).add_(parameter, alpha=target_update_rate)


def training_step(agent: Agent, tensors: dict, batch_indices: torch.Tensor, run_settings: dict,
                  config: dict) -> dict[str, torch.Tensor]:
    """
    One gradient step on one batch; returns the detached step metrics (still on the device).

    Keys: td_loss, cql_penalty_per_drug [8], mean_q_clinician_action
    (mean of Q(s, a^clin) = sum over drugs of q_d(s, a_d^clin)),
    mean_q_greedy_action (mean of Q(s, a^greedy) = sum over drugs of
    max_l q_d(s, l)), q_margin_per_drug [8] (mean of max_l q_d(s, l) -
    q_d(s, a_d^clin)), gradient_norm.
    """
    states = tensors['states'][batch_indices]
    doctor_levels = tensors['doctor_levels'][batch_indices]

    q_values = agent.q_network(states)
    q_doctor_per_drug = q_of_doctor_action(q_values, doctor_levels)
    with torch.no_grad():
        next_q_values_target = agent.target_network(tensors['next_states'][batch_indices])
        target_values = td_target(tensors['rewards'][batch_indices], next_q_values_target,
                                  tensors['done_flags'][batch_indices], run_settings['discount'])
    bellman_loss = td_loss(q_doctor_per_drug, target_values, tensors['sample_weights'][batch_indices])
    penalty_per_drug = cql_penalty_per_drug(q_values, q_doctor_per_drug)
    total_loss = bellman_loss + run_settings['cql_alpha'] * penalty_per_drug.sum()

    agent.optimiser.zero_grad(set_to_none=True)
    total_loss.backward()
    gradient_norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(parameter.grad) for parameter in agent.q_network.parameters()]))
    agent.optimiser.step()
    soft_update(agent.target_network, agent.q_network, config['training']['target_update_rate'])

    with torch.no_grad():
        greedy_per_drug = q_values.max(dim=2).values
        return {
            "td_loss": bellman_loss.detach(),
            "cql_penalty_per_drug": penalty_per_drug.detach(),
            "mean_q_clinician_action": q_doctor_per_drug.sum(dim=1).mean(),
            "mean_q_greedy_action": greedy_per_drug.sum(dim=1).mean(),
            "q_margin_per_drug": (greedy_per_drug - q_doctor_per_drug).mean(dim=0),
            "gradient_norm": gradient_norm.detach(),
        }


class MetricWindow:
    """Sums of the step metrics since the last log row, kept on the device (no sync per step)."""

    def __init__(self):
        self.sums: dict[str, torch.Tensor] = {}
        self.steps = 0

    def add(self, step_metrics: dict[str, torch.Tensor]) -> None:
        for name, value in step_metrics.items():
            self.sums[name] = self.sums[name] + value if name in self.sums else value.clone()
        self.steps += 1

    def log_row(self, step: int, seconds_per_step: float) -> dict:
        means = {name: (value / self.steps).cpu().numpy() for name, value in self.sums.items()}
        row = {"step": step, "td_loss": float(means['td_loss']),
               "cql_penalty_total": float(means['cql_penalty_per_drug'].sum())}
        row.update({f"cql_penalty_{drug}": float(means['cql_penalty_per_drug'][position])
                    for position, drug in enumerate(DRUGS)})
        row["mean_q_clinician_action"] = float(means['mean_q_clinician_action'])
        row["mean_q_greedy_action"] = float(means['mean_q_greedy_action'])
        row.update({f"q_margin_{drug}": float(means['q_margin_per_drug'][position])
                    for position, drug in enumerate(DRUGS)})
        row["gradient_norm"] = float(means['gradient_norm'])
        row["seconds_per_step"] = seconds_per_step
        self.sums, self.steps = {}, 0
        return row

    def state(self) -> dict:
        return {"sums": {name: value.cpu() for name, value in self.sums.items()}, "steps": self.steps}

    def load(self, state: dict, device: torch.device) -> None:
        self.sums = {name: value.to(device) for name, value in state['sums'].items()}
        self.steps = state['steps']


# ---------------------------------------------------------------- progress, checkpoints

@dataclass
class Progress:
    """Counters restored on resume."""
    step: int = 0
    best_main_phwis: float | None = None
    best_step: int | None = None
    evaluations_without_improvement: int = 0
    consecutive_logs_above_bound: int = 0
    run_seconds: float = 0.0
    last_evaluation_seconds: float | None = None


def is_improvement(main_phwis: float, progress: Progress) -> bool:
    """Best-checkpoint rule (S7c Part 3.1): the highest main-epsilon PHWIS so far wins; a NaN never improves."""
    if np.isnan(main_phwis):
        return False
    return progress.best_main_phwis is None or main_phwis > progress.best_main_phwis


def _random_states(sampler) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "sampler": sampler.get_state()}


def _restore_random_states(states: dict, sampler) -> None:
    random.setstate(states['python'])
    np.random.set_state(states['numpy'])
    torch.set_rng_state(states['torch'])
    sampler.set_state(states['sampler'])


def save_latest_checkpoint(path, agent: Agent, progress: Progress, sampler, window: MetricWindow) -> None:
    temporary_path = path.with_suffix(".tmp")
    torch.save({
        "q_network": agent.q_network.state_dict(),
        "target_network": agent.target_network.state_dict(),
        "optimiser": agent.optimiser.state_dict(),
        "progress": asdict(progress),
        "random_states": _random_states(sampler),
        "metric_window": window.state(),
    }, temporary_path)
    temporary_path.replace(path)                     # a kill mid-write never leaves a broken latest.pt


def load_latest_checkpoint(path, agent: Agent, sampler, window: MetricWindow, device: torch.device) -> Progress:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    agent.q_network.load_state_dict(checkpoint['q_network'])
    agent.target_network.load_state_dict(checkpoint['target_network'])
    agent.optimiser.load_state_dict(checkpoint['optimiser'])
    _restore_random_states(checkpoint['random_states'], sampler)
    window.load(checkpoint['metric_window'], device)
    return Progress(**checkpoint['progress'])


# ---------------------------------------------------------------- summary

def summarise_run(run_settings: dict, progress: Progress, status: str, validation_log: pd.DataFrame,
                  config: dict, device: torch.device, longest_train_stay: int,
                  reason: str | None = None) -> dict:
    """
    run_summary.json (Part 7.7, S7c Part 3.3): status, steps, best step, last-N means of PHWIS (the
    score), plain WIS, ESS and the group ESS total (S7e-A) (secondary), the 2- and 3-visit group ESS and TCVR,
    the divergence bound,
    and the truncated patients (last-N mean), truncated_by_stay_length, phwis_groups and the share of
    patients in groups with ESS < 2 (last evaluation) at the main epsilon.
    """
    evaluation = config['evaluation']
    last = validation_log.tail(evaluation['last_evaluations_for_score'])
    main_key = epsilon_key(evaluation['main_epsilon'])

    def last_mean(column):
        return float(last[column].mean()) if len(last) and column in last else None

    def last_value(column, as_text=True):
        if not len(last) or column not in last:
            return None
        value = last[column].iloc[-1]
        return None if pd.isna(value) else (str(value) if as_text else float(value))

    return {
        "run_settings": run_settings,
        "status": status,
        "status_reason": reason,
        "longest_train_stay": int(longest_train_stay),
        "q_value_bound": q_value_bound(run_settings['discount'], longest_train_stay),
        "steps_done": progress.step,
        "evaluations_done": int(len(validation_log)),
        "best_step": progress.best_step,
        "best_main_phwis": progress.best_main_phwis,
        "score_main_phwis": last_mean(f"phwis_{main_key}"),
        "score_main_wis": last_mean(f"wis_{main_key}"),
        "score_main_ess": last_mean(f"ess_{main_key}"),
        "score_main_group_ess_total": last_mean(f"group_ess_total_{main_key}"),
        "score_group_ess_2_visits": last_mean(f"group_ess_2_visits_{main_key}"),
        "score_group_ess_3_visits": last_mean(f"group_ess_3_visits_{main_key}"),
        "last_share_of_patients_in_groups_with_ess_below_2": last_value(
            f"share_of_patients_in_groups_with_ess_below_2_{main_key}", as_text=False),
        "last_main_phwis_groups": last_value(f"phwis_groups_{main_key}"),
        "score_tcvr_all_visits": last_mean("tcvr_all_visits"),
        "score_tcvr_first_visits": last_mean("tcvr_first_visits"),
        "score_agreement_all_drugs": last_mean("agreement_all_drugs"),
        "score_main_truncated_patients": last_mean(f"truncated_patients_{main_key}"),
        "last_main_truncated_by_stay_length": last_value(f"truncated_by_stay_length_{main_key}"),
        "score_phwis": {epsilon_key(epsilon): last_mean(f"phwis_{epsilon_key(epsilon)}")
                        for epsilon in evaluation['epsilon_grid']},
        "score_wis": {epsilon_key(epsilon): last_mean(f"wis_{epsilon_key(epsilon)}")
                      for epsilon in evaluation['epsilon_grid']},
        "score_ess": {epsilon_key(epsilon): last_mean(f"ess_{epsilon_key(epsilon)}")
                      for epsilon in evaluation['epsilon_grid']},
        "score_group_ess_total": {epsilon_key(epsilon): last_mean(f"group_ess_total_{epsilon_key(epsilon)}")
                                  for epsilon in evaluation['epsilon_grid']},
        "score_evaluations": int(len(last)),
        "run_seconds": progress.run_seconds,
        "device": device.type,
    }


def _read_validation_log(path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


# ---------------------------------------------------------------- the run

def train_run(run_settings: dict, config: dict, inputs: RunInputs | None = None,
              stop_after_step: int | None = None, device_name: str | None = None) -> dict:
    """
    Train (or resume) one run and return its run_summary.

    Parameters
    ----------
    run_settings : dict
        One run-list row (run_plan): run_name, experiment, cql_alpha,
        tier1_weight, discount, seed, sampler, link_variant,
        tier2_variant (optional, 'main' if missing).
    config : dict
        load_train_config.
    inputs : RunInputs, optional
        Preloaded inputs (load_run_inputs); loaded here if None.
    stop_after_step : int, optional
        Pause after this step: save latest.pt and a non-final summary
        ('paused'), as a hand stop would. Used by the resume test.
    device_name : str, optional
        Overrides training.device.

    Returns
    -------
    dict
        The run summary. A run whose summary is already final is skipped
        and its summary returned unchanged.
    """
    run_settings = normalise_run_settings(run_settings)
    training = config['training']
    run_dir = run_directory(run_settings['run_name'], config)
    previous_summary = read_run_summary(run_dir)
    if previous_summary is not None and previous_summary['status'] in FINAL_STATUSES:
        print(f"{run_settings['run_name']}: already {previous_summary['status']}, skipped.")
        return previous_summary

    device = resolve_device(device_name or training['device'])
    inputs = inputs or load_run_inputs(config)
    set_seeds(run_settings['seed'], device)
    agent = build_agent(inputs.train_data['state'].shape[1], config, device)
    sampler = make_sampler(run_settings['sampler'], inputs.train_data, config, run_settings['seed'],
                           inputs.state_columns)
    sampler_summary = sampler.summary()
    tensors = training_tensors(inputs.train_data, run_settings, config, device)
    window = MetricWindow()
    bound = q_value_bound(run_settings['discount'], inputs.longest_train_stay)

    checkpoint_dir = run_dir / "checkpoints"
    latest_path = checkpoint_dir / "latest.pt"
    train_log_path, validation_log_path = run_dir / "train_metrics.csv", run_dir / "validation_metrics.csv"
    policy_hashes = behaviour_policy_hashes(config)
    if latest_path.exists():
        check_run_config_matches(run_dir, config, policy_hashes, sampler_summary, run_settings)
        progress = load_latest_checkpoint(latest_path, agent, sampler, window, device)
        truncate_log_after_step(train_log_path, progress.step)
        truncate_log_after_step(validation_log_path, progress.step)
        print(f"{run_settings['run_name']}: resuming from step {progress.step}.")
    else:
        if run_dir.exists():                         # stopped before the first checkpoint: start clean
            shutil.rmtree(run_dir)
        checkpoint_dir.mkdir(parents=True)
        write_run_config(run_dir, run_settings, config, policy_hashes, device.type, sampler_summary,
                         inputs.longest_train_stay, bound)
        progress = Progress()
    print(f"sampler {run_settings['sampler']}:\n{format_sampler_summary(sampler_summary, training['batch_size'])}")
    print(f"training reward: {run_settings['tier1_weight']:g} x tier1 / {config['reward']['tier1_scale']:g} + "
          f"{1.0 - run_settings['tier1_weight']:g} x tier2_{run_settings['tier2_variant']}; "
          f"evaluation returns: tier2_{config['reward']['tier2_variant']}")
    print(f"divergence bound: |mean Q(s, a^clin)| > {bound:.4g} "
          f"(gamma {run_settings['discount']:g}, longest train stay {inputs.longest_train_stay} visits)")

    status, reason = _training_loop(agent, tensors, sampler, window, progress, run_settings, config, inputs,
                                    device, run_dir, stop_after_step)

    save_latest_checkpoint(latest_path, agent, progress, sampler, window)
    summary = summarise_run(run_settings, progress, status, _read_validation_log(validation_log_path), config,
                            device, inputs.longest_train_stay, reason)
    write_run_summary(run_dir, summary)
    rebuild_runs_index(config['runs_dir'])
    print(f"{run_settings['run_name']}: {status} at step {progress.step}"
          + (f" ({reason})" if reason else "")
          + f"; score_main_phwis {summary['score_main_phwis']}, best step {progress.best_step}.")
    return summary


def _training_loop(agent, tensors, sampler, window, progress, run_settings, config, inputs, device, run_dir,
                   stop_after_step) -> tuple[str, str | None]:
    """Steps from progress.step to total_steps; returns (status, reason). Updates progress in place."""
    training, evaluation = config['training'], config['evaluation']
    total_steps = training['total_steps']
    main_key = epsilon_key(evaluation['main_epsilon'])
    bound = q_value_bound(run_settings['discount'], inputs.longest_train_stay)
    checkpoint_dir = run_dir / "checkpoints"
    train_log = CsvLog(run_dir / "train_metrics.csv", TRAIN_METRIC_COLUMNS)
    validation_log = None
    write_run_summary(run_dir, {"run_settings": run_settings, "status": "running", "steps_done": progress.step})

    window_start_time = time.perf_counter()
    session_start_time, session_start_seconds = time.perf_counter(), progress.run_seconds
    latest_row = None
    try:
        while progress.step < total_steps:
            batch_indices = torch.as_tensor(sampler.sample(), device=device)
            window.add(training_step(agent, tensors, batch_indices, run_settings, config))
            progress.step += 1
            step = progress.step
            progress.run_seconds = session_start_seconds + time.perf_counter() - session_start_time

            if step % training['log_every_steps'] == 0:
                steps_in_window = window.steps
                seconds_per_step = (time.perf_counter() - window_start_time) / steps_in_window
                latest_row = window.log_row(step, seconds_per_step)
                train_log.write(latest_row)
                window_start_time = time.perf_counter()
                losses = (latest_row['td_loss'], latest_row['cql_penalty_total'],
                          latest_row['mean_q_clinician_action'])
                if not np.all(np.isfinite(losses)):
                    return "diverged", f"non-finite loss or Q at step {step}"
                if abs(latest_row['mean_q_clinician_action']) > bound:
                    progress.consecutive_logs_above_bound += 1
                else:
                    progress.consecutive_logs_above_bound = 0
                if progress.consecutive_logs_above_bound >= training['divergence_consecutive_logs']:
                    return "diverged", (f"|mean Q(s, a^clin)| > {bound:.4g} on "
                                        f"{progress.consecutive_logs_above_bound} consecutive logs")

            if step % training['console_every_steps'] == 0 and latest_row is not None:
                _print_progress(run_settings, progress, latest_row, config)

            if step % training['evaluate_every_steps'] == 0:
                evaluation_start = time.perf_counter()
                metrics = evaluate_checkpoint(agent.q_network, inputs.validation_data, inputs.behaviour_probabilities,
                                              inputs.cohort_rows, inputs.rule_settings, config)
                progress.last_evaluation_seconds = time.perf_counter() - evaluation_start
                row = {"step": step, **metrics}
                if validation_log is None:
                    validation_log = CsvLog(run_dir / "validation_metrics.csv", list(row))
                validation_log.write(row)
                main_phwis, main_wis, main_ess = (metrics[f"phwis_{main_key}"], metrics[f"wis_{main_key}"],
                                                  metrics[f"ess_{main_key}"])
                if is_improvement(main_phwis, progress):
                    progress.best_main_phwis, progress.best_step = main_phwis, step
                    progress.evaluations_without_improvement = 0
                    torch.save({"q_network": agent.q_network.state_dict(), "step": step, "metrics": metrics},
                               checkpoint_dir / "best.pt")
                else:
                    progress.evaluations_without_improvement += 1
                print(f"  eval step {step}: PHWIS {main_phwis:.4f} | WIS {main_wis:.4f} | ESS {main_ess:.1f} | "
                      f"group ESS {metrics[f'group_ess_total_{main_key}']:.1f} | "
                      f"TCVR {metrics['tcvr_all_visits']:.2f}% | agreement {metrics['agreement_all_drugs']:.1f}% "
                      f"| {progress.last_evaluation_seconds:.1f}s")
                window_start_time = time.perf_counter()
                if progress.evaluations_without_improvement >= training['patience_evaluations']:
                    return "stopped_no_improvement", (f"no main-PHWIS improvement in "
                                                      f"{progress.evaluations_without_improvement} evaluations")

            if step % training['checkpoint_every_steps'] == 0:
                save_latest_checkpoint(checkpoint_dir / "latest.pt", agent, progress, sampler, window)

            if stop_after_step is not None and step >= stop_after_step and step < total_steps:
                return "paused", f"stopped by request after step {step}"
        return "completed", None
    except KeyboardInterrupt:
        write_run_summary(run_dir, {"run_settings": run_settings, "status": "interrupted",
                                    "steps_done": progress.step,
                                    "status_reason": "stopped by hand; rerun to resume from latest.pt"})
        print(f"\n{run_settings['run_name']}: interrupted at step {progress.step}; "
              "rerun the same command to resume from the last checkpoint.")
        raise
    finally:
        train_log.close()
        if validation_log is not None:
            validation_log.close()


def _print_progress(run_settings: dict, progress: Progress, row: dict, config: dict) -> None:
    training = config['training']
    remaining_steps = training['total_steps'] - progress.step
    remaining_evaluations = remaining_steps // training['evaluate_every_steps']
    seconds_left = (remaining_steps * row['seconds_per_step']
                    + remaining_evaluations * (progress.last_evaluation_seconds or 0.0))
    mean_margin = float(np.mean([row[f"q_margin_{drug}"] for drug in DRUGS]))
    print(f"{run_settings['run_name']} step {progress.step:>6} | TD {row['td_loss']:.4f} | "
          f"CQL {row['cql_penalty_total']:.4f} | Q(s,a^clin) {row['mean_q_clinician_action']:+.3f} | "
          f"Q margin {mean_margin:.3f} | "
          f"{row['seconds_per_step'] * 1000:.2f} ms/step | ~{seconds_left / 60:.1f} min left")


# ---------------------------------------------------------------- timing

def timing_run(config: dict, timing_steps: int, device_name: str | None = None,
               inputs: RunInputs | None = None) -> dict:
    """
    Time one E1 setting (alpha 1, lambda 0.5, gamma 0.99, seed 0) for timing_steps steps plus one
    evaluation, writing nothing to runs/. Returns and prints the timings and the E1 estimate.
    """
    training = config['training']
    device = resolve_device(device_name or training['device'])
    inputs = inputs or load_run_inputs(config)
    run_settings = normalise_run_settings(TIMING_SETTINGS)
    set_seeds(run_settings['seed'], device)
    agent = build_agent(inputs.train_data['state'].shape[1], config, device)
    sampler = make_sampler(run_settings['sampler'], inputs.train_data, config, run_settings['seed'],
                           inputs.state_columns)
    tensors = training_tensors(inputs.train_data, run_settings, config, device)

    warm_up_steps = min(50, timing_steps)
    for _ in range(warm_up_steps):
        training_step(agent, tensors, torch.as_tensor(sampler.sample(), device=device), run_settings, config)
    _synchronise(device)
    start = time.perf_counter()
    for _ in range(timing_steps):
        step_metrics = training_step(agent, tensors, torch.as_tensor(sampler.sample(), device=device), run_settings,
                                     config)
    float(step_metrics['td_loss'])                    # waits for the device
    _synchronise(device)
    seconds_per_step = (time.perf_counter() - start) / timing_steps

    start = time.perf_counter()
    evaluate_checkpoint(agent.q_network, inputs.validation_data, inputs.behaviour_probabilities, inputs.cohort_rows,
                        inputs.rule_settings, config)
    seconds_per_evaluation = time.perf_counter() - start

    evaluations_per_run = training['total_steps'] // training['evaluate_every_steps']
    seconds_per_run = training['total_steps'] * seconds_per_step + evaluations_per_run * seconds_per_evaluation
    grids = config['grids']
    e1_runs = (len(grids['cql_alpha']) * len(grids['tier1_weight']) * len(grids['discount'])
               * len(grids['tuning_seeds']))
    result = {"device": device.type, "timing_steps": timing_steps, "seconds_per_step": seconds_per_step,
              "seconds_per_evaluation": seconds_per_evaluation, "seconds_per_run": seconds_per_run,
              "e1_runs": e1_runs, "e1_hours": e1_runs * seconds_per_run / 3600}
    print(f"device {device.type}: {seconds_per_step * 1000:.3f} ms per step ({timing_steps} steps), "
          f"{seconds_per_evaluation:.2f} s per evaluation")
    print(f"estimated per run ({training['total_steps']} steps + {evaluations_per_run} evaluations): "
          f"{seconds_per_run / 60:.1f} min")
    print(f"estimated E1 ({e1_runs} runs, one after another): {result['e1_hours']:.1f} h")
    return result


def _synchronise(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
