"""
Validation metrics for a Q-network checkpoint (Spec S7 Part 6, revised by S7a Part 5, S7c Part 2 and S7e Parts
3-5; V1-V9).

Every function takes NumPy arrays in the val .npz row order (sorted by
patient, then visit). Units: agreement, recommended level shares and TCVR
are % of visits (or of patients for tcvr_first_visits); *_share values are
fractions in [0, 1].

- Greedy policy: argmax over levels, per drug.
- TCVR (V3): the agent's levels are written into the action_<drug> columns
  of the val cohort rows and the Tier-1 rules are re-run (compute_tier1); a
  visit is a violation if any rule total is < 0.
- PHWIS, WIS and ESS (V1, V2, V5-V9): per-patient returns G of tier2_main
  with evaluation_discount; the evaluation policy is the greedy policy
  softened with epsilon times the behaviour policy (V6); the patient weight
  is the product of rho = pi_soft / pi_beta at the doctor's level over the
  patient's visits and drugs, computed in log space and truncated at the
  Ionides cap tau = (mean untruncated weight) x sqrt(number of patients)
  (V8, S7a). The main yardstick is the per-horizon WIS of Doroudi et al.
  (2018), which groups the patients by their exact number of visits (V1,
  S7c); plain WIS and ESS are logged as secondary, with the weight sums
  sum w and sum w^2 behind the ESS (S7e, R-D20).
- Group ESS (S7e-A): the sum over stay-length groups of each group's ESS,
  logged at every epsilon next to the plain ESS; reported, never a cutoff.
- Reference values (S7e, R-D5 and R-D14; S7e-A): the doctors' plain mean
  return and TCVR, and the doctors' softened policy: their recorded levels
  evaluated with the same softened estimator as the agent at every epsilon
  (Nambiar et al. 2023, section 5.3). No confidence intervals (R-D3).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from src.action_space import ACTION_COLS
from src.rewards.build import rule_config
from src.rewards.tier1 import compute_tier1
from src.training.behaviour_policy import behaviour_policy_hashes
from src.training.run_logging import epsilon_key, transitions_hashes, transitions_meta
from src.transitions import load_transitions, project_path

DRUGS = [action_column.removeprefix("action_") for action_column in ACTION_COLS]
REFERENCE_VALUES_NAME = "reference_values.json"


# ---------------------------------------------------------------- greedy policy, agreement, level shares

def greedy_levels(q_values: np.ndarray) -> np.ndarray:
    """Argmax over levels: q_values [N, 8, 4] -> levels [N, 8] (ties go to the lower level index)."""
    return np.asarray(q_values).argmax(axis=2)


def agreement_by_drug(agent_levels: np.ndarray, doctor_levels: np.ndarray,
                      drug_names: list[str] = DRUGS) -> dict[str, float]:
    """Per drug, % of visits where the agent's level equals the doctor's; 'all_drugs': % where all match."""
    matches = np.asarray(agent_levels) == np.asarray(doctor_levels)
    agreement = {drug: float(matches[:, position].mean() * 100) for position, drug in enumerate(drug_names)}
    agreement['all_drugs'] = float(matches.all(axis=1).mean() * 100)
    return agreement


def recommended_level_shares(levels: np.ndarray, level_names: list[str],
                             drug_names: list[str] = DRUGS) -> dict[str, dict]:
    """Per drug, % of visits at each recommended level: {drug: {level_name: %}}."""
    levels = np.asarray(levels)
    return {drug: {level_name: float((levels[:, position] == level_number).mean() * 100)
                   for level_number, level_name in enumerate(level_names)}
            for position, drug in enumerate(drug_names)}


# ---------------------------------------------------------------- TCVR

def _check_rule_settings_match_build(reward_config: dict, config: dict) -> None:
    """Raise if reward.yaml no longer matches the settings that built rewards.csv (and so the transitions)."""
    built = transitions_meta(config)['rewards_meta']
    current = {"tier1": {key: reward_config['tier1'][key] for key in built['tier1']},
               "ages": {"older_adult": reward_config['ages']['older_adult']},
               "labs": reward_config['labs']}
    for key, value in current.items():
        if built[key] != value:
            raise ValueError(f"reward.yaml '{key}' differs from the reward build behind the transitions: "
                             f"{value} vs {built[key]}. TCVR would use other rules than the training rewards.")


def load_validation_cohort(config: dict, validation_data: dict | None = None,
                           split_name: str = "val") -> tuple[pd.DataFrame, dict]:
    """
    The cohort rows of the val visits, in the .npz row order, and the Tier-1 rule settings.

    Reads preprocessed_data.csv (reward.yaml input_path) so that labels such
    as 'None' stay strings, keeps the split's encounter_ids in the .npz
    order and builds rule_settings = rule_config(reward_cfg, preprocess_cfg).

    Returns
    -------
    cohort_rows : pd.DataFrame
        One row per val visit, aligned with the .npz rows, RangeIndex.
    rule_settings : dict
        Settings for compute_tier1.
    """
    reward_config, preprocess_config = config['loaded']['reward'], config['loaded']['preprocess']
    _check_rule_settings_match_build(reward_config, config)
    if validation_data is None:
        validation_data = load_transitions(split_name, config['loaded']['transitions'])
    cohort = pd.read_csv(project_path(reward_config['input_path']), keep_default_na=False, na_values=[""],
                         low_memory=False)
    cohort_rows = cohort.set_index('encounter_id').loc[validation_data['encounter_id']].reset_index()
    if not np.array_equal(cohort_rows['patient_nbr'].to_numpy(), validation_data['patient_nbr']):
        raise ValueError("patient_nbr of the cohort rows differs from the .npz rows.")
    return cohort_rows, rule_config(reward_config, preprocess_config)


def tcvr(cohort_rows: pd.DataFrame, agent_levels: np.ndarray, rule_settings: dict,
         level_names: list[str]) -> dict:
    """
    Treatment-constraint violation rate of a set of levels (V3).

    Returns
    -------
    dict
        tcvr_all_visits (% of visits with any rule total < 0, main),
        tcvr_first_visits (the same over rows with is_first_visit == 1),
        tcvr_per_rule ({rule: % of visits with that rule total < 0}).
    """
    rows_with_agent_actions = cohort_rows.copy()
    level_labels = np.asarray(level_names, dtype=object)
    for position, action_column in enumerate(ACTION_COLS):
        rows_with_agent_actions[action_column] = level_labels[np.asarray(agent_levels)[:, position]]
    tier1 = compute_tier1(rows_with_agent_actions, rule_settings)
    rules = list(rule_settings['tier1']['rules'])
    rule_is_violated = tier1[rules].to_numpy() < 0
    visit_is_violation = rule_is_violated.any(axis=1)
    is_first_visit = cohort_rows['is_first_visit'].to_numpy() == 1
    return {
        "tcvr_all_visits": float(visit_is_violation.mean() * 100),
        "tcvr_first_visits": (float(visit_is_violation[is_first_visit].mean() * 100) if is_first_visit.any()
                              else float("nan")),
        "tcvr_per_rule": {rule: float(rule_is_violated[:, position].mean() * 100)
                          for position, rule in enumerate(rules)},
    }


# ---------------------------------------------------------------- WIS and ESS

def _patient_groups(patient_ids: np.ndarray) -> np.ndarray:
    """Per-row patient number 0..P-1, in sorted patient-id order (the same in every function)."""
    return np.unique(np.asarray(patient_ids), return_inverse=True)[1].ravel()


def stay_lengths(patient_ids: np.ndarray) -> np.ndarray:
    """Number of visits per patient [P], in the sorted patient order of patient_weights and patient_returns."""
    return np.bincount(_patient_groups(patient_ids))


def patient_returns(tier2_main: np.ndarray, patient_ids: np.ndarray, visit_index: np.ndarray,
                    evaluation_discount: float) -> np.ndarray:
    """G per patient = sum over visits of evaluation_discount ** visit_index * tier2_main (sorted patient order)."""
    discounted = (float(evaluation_discount) ** np.asarray(visit_index, dtype=np.float64)
                  * np.asarray(tier2_main, dtype=np.float64))
    return np.bincount(_patient_groups(patient_ids), weights=discounted)


def softened_probabilities(agent_levels: np.ndarray, behaviour_probabilities: np.ndarray,
                           epsilon: float) -> np.ndarray:
    """V6: pi_soft[n, drug, level] = (1 - eps) * 1[level = agent level] + eps * pi_beta[n, drug, level]."""
    behaviour_probabilities = np.asarray(behaviour_probabilities, dtype=np.float64)
    number_of_levels = behaviour_probabilities.shape[2]
    agent_one_hot = np.eye(number_of_levels)[np.asarray(agent_levels)]
    return (1.0 - epsilon) * agent_one_hot + epsilon * behaviour_probabilities


def patient_weights(softened: np.ndarray, behaviour_probabilities: np.ndarray, doctor_levels: np.ndarray,
                    patient_ids: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Untruncated log importance weight per patient (V5), in sorted patient order.

    rho = softened[doctor's level] / behaviour[doctor's level] per visit and
    drug; log w = sum of log rho over the patient's visits and drugs. A
    behaviour probability of exactly 0 is floored at the smallest positive
    float64 (with the kNN estimate this never happens: pi_beta >= 1 / k).

    Returns
    -------
    log_weights : np.ndarray
        [P] float64, untruncated.
    floored_count : int
        Number of (visit, drug) pairs whose behaviour probability was floored.
    """
    doctor_index = np.asarray(doctor_levels, dtype=np.int64)[:, :, None]
    softened_at_doctor = np.take_along_axis(np.asarray(softened, dtype=np.float64), doctor_index, axis=2)[:, :, 0]
    behaviour_at_doctor = np.take_along_axis(np.asarray(behaviour_probabilities, dtype=np.float64),
                                             doctor_index, axis=2)[:, :, 0]
    smallest_positive = np.finfo(np.float64).tiny
    floored_count = int((behaviour_at_doctor < smallest_positive).sum())
    behaviour_at_doctor = np.maximum(behaviour_at_doctor, smallest_positive)
    log_ratio_per_visit = (np.log(softened_at_doctor) - np.log(behaviour_at_doctor)).sum(axis=1)
    log_weights = np.bincount(_patient_groups(patient_ids), weights=log_ratio_per_visit)
    return log_weights, floored_count


def ionides_truncation(log_weights: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Truncate log weights at the Ionides cap tau = (mean untruncated weight) x sqrt(n) (V8, S7a).

    log of the mean weight = logsumexp(log_weights) - ln n; log_cap = that
    + 1/2 ln n. Ionides (2008), Appendix B: "setting c_n = (1/n) sum w_i,
    one could then calculate H_n with tau_nN = tau_nD = c_n n^1/2", and
    abstract: "Truncation at rate n^1/2 is shown to be a good general
    choice."

    Returns
    -------
    truncated_log_weights : np.ndarray
        minimum(log_weights, log_cap).
    log_cap : float
    is_truncated : np.ndarray
        Boolean [n], True where the weight was above the cap.
    """
    log_weights = np.asarray(log_weights, dtype=np.float64)
    number_of_patients = len(log_weights)
    largest = log_weights.max()
    log_sum_of_weights = largest + np.log(np.exp(log_weights - largest).sum())    # logsumexp, overflow-safe
    log_mean_weight = float(log_sum_of_weights - np.log(number_of_patients))
    log_cap = log_mean_weight + 0.5 * np.log(number_of_patients)
    is_truncated = log_weights > log_cap
    return np.minimum(log_weights, log_cap), float(log_cap), is_truncated


def per_horizon_wis(truncated_log_weights: np.ndarray, returns: np.ndarray, stay_lengths: np.ndarray) -> dict:
    """
    Per-horizon weighted importance sampling (PHWIS) of Doroudi et al. (2018, section 6) (V1, S7c).

    V_PHWIS = sum over lengths l of W_l x (1 / sum_{i | T_i = l} w_i) x
    sum_{i | T_i = l} w_i x sum_t R_{i,t}, with "W_l (Behavior) = |{i | T_i
    = l}| / n": the share of patients whose stay has exactly l visits. Their
    reason: plain IS "unreasonably favors shorter trajectory lengths" (here,
    the long stays hold most of the plain WIS weight while their returns are
    sums over many visits). Their caution: "in cases where different
    policies may generate trajectories of different lengths ... this simple
    form of weighting might not work too well"; our stay length is the
    number of readmissions, so it may depend on treatment.

    Inside a group the weights are exp(log weight - the group's largest log
    weight), so a group of long stays whose weights are 1e-14 of the rest
    does not underflow. WIS_l = sum(w G) / sum(w); group ESS = (sum w)^2 /
    sum(w^2).

    Returns
    -------
    dict
        'phwis'; 'groups': {length: {'patients', 'share', 'group_wis',
        'group_ess'}} for every length present.

    Raises
    ------
    ValueError
        If a log weight is not finite or a group's weights still underflow
        to 0 (softening keeps every rho >= epsilon x pi_beta > 0, so this
        should never happen).
    """
    truncated_log_weights = np.asarray(truncated_log_weights, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    stay_lengths = np.asarray(stay_lengths)
    if not np.isfinite(truncated_log_weights).all():
        raise ValueError("per_horizon_wis: a patient log weight is not finite.")
    number_of_patients = len(truncated_log_weights)
    phwis, groups = 0.0, {}
    for length in np.unique(stay_lengths):
        in_group = stay_lengths == length
        group_log_weights = truncated_log_weights[in_group]
        group_weights = np.exp(group_log_weights - group_log_weights.max())
        total_weight = float(group_weights.sum())
        if not total_weight > 0:
            raise ValueError(f"per_horizon_wis: the weights of the {int(length)}-visit group underflow to 0.")
        share = float(in_group.sum() / number_of_patients)
        group_wis = float((group_weights * returns[in_group]).sum() / total_weight)
        groups[int(length)] = {"patients": int(in_group.sum()), "share": share, "group_wis": group_wis,
                               "group_ess": float(total_weight ** 2 / np.square(group_weights).sum())}
        phwis += share * group_wis
    return {"phwis": float(phwis), "groups": groups}


def weighted_importance_sampling(weights: np.ndarray, returns: np.ndarray) -> float:
    """WIS = sum(w * G) / sum(w); NaN if every weight is 0."""
    total_weight = float(np.sum(weights))
    return float(np.sum(weights * returns) / total_weight) if total_weight > 0 else float("nan")


def effective_sample_size(weights: np.ndarray) -> float:
    """ESS = (sum w)^2 / sum w^2; 0 if every weight is 0."""
    sum_of_squares = float(np.sum(np.square(weights)))
    return float(np.sum(weights) ** 2 / sum_of_squares) if sum_of_squares > 0 else 0.0


def _log_sum_exp(values: np.ndarray) -> float:
    largest = float(np.max(values))
    return largest + float(np.log(np.exp(values - largest).sum()))


def weight_sums(log_weights: np.ndarray) -> tuple[float, float]:
    """
    (sum w, sum w^2) of the weights exp(log_weights), on their real scale (S7e, R-D20).

    Computed in log space; ESS = (sum w)^2 / sum w^2 (Elvira et al. 2022).
    A sum above the float64 range is returned as inf.
    """
    log_weights = np.asarray(log_weights, dtype=np.float64)
    with np.errstate(over="ignore"):
        return float(np.exp(_log_sum_exp(log_weights))), float(np.exp(_log_sum_exp(2.0 * log_weights)))


def fully_concordant_patients(agent_levels: np.ndarray, doctor_levels: np.ndarray,
                              patient_ids: np.ndarray) -> int:
    """Number of patients whose agent levels equal the doctor's on every visit and drug."""
    visit_disagrees = (np.asarray(agent_levels) != np.asarray(doctor_levels)).any(axis=1)
    disagreements_per_patient = np.bincount(_patient_groups(patient_ids), weights=visit_disagrees)
    return int((disagreements_per_patient == 0).sum())


def truncated_by_stay_length(is_truncated: np.ndarray, visit_counts: np.ndarray) -> str:
    """'4:1;5:2;7:1' = number of visits : truncated patients with that many visits (empty if none)."""
    counts = {}
    for visits in np.asarray(visit_counts)[np.asarray(is_truncated)]:
        counts[int(visits)] = counts.get(int(visits), 0) + 1
    return ";".join(f"{visits}:{patients}" for visits, patients in sorted(counts.items()))


GROUP_ESS_LENGTHS = (2, 3)                            # group ESS columns, logged only (S7e: not shown)


def group_ess_total(groups: dict) -> float:
    """Group ESS (S7e-A): the sum over the stay-length groups of per_horizon_wis of each group's ESS."""
    return float(sum(group['group_ess'] for group in groups.values()))


def phwis_groups_text(groups: dict) -> str:
    """'2:1433:150.5:-0.379;3:465:23.4:-1.081;...' = length : patients : group ESS : group WIS."""
    return ";".join(f"{length}:{group['patients']}:{group['group_ess']:.1f}:{group['group_wis']:.4f}"
                    for length, group in sorted(groups.items()))


def estimates_from_log_weights(log_weights: np.ndarray, returns: np.ndarray, stay_lengths: np.ndarray,
                               with_main_extras: bool = False) -> dict:
    """
    PHWIS, WIS, ESS, the weight sums and the truncation summary from untruncated log weights (S7a Part 5.1,
    S7c Part 2.2, S7e Part 4).

    The Ionides cap is applied to all patients, before grouping. For the
    plain WIS the largest truncated log weight is subtracted before
    exponentiating: WIS, ESS and the largest weight share do not change
    when every weight is multiplied by the same number, and this avoids
    overflow. sum_weights and sum_squared_weights are the sums of the
    truncated weights on their real scale (weight_sums), so ess =
    sum_weights ** 2 / sum_squared_weights. group_ess_total is the sum of
    the stay-length groups' ESS from the same truncated weights (S7e-A).

    with_main_extras (the main epsilon) adds group_ess_<l>_visits for l in
    GROUP_ESS_LENGTHS, share_of_patients_in_groups_with_ess_below_2 (% of
    patients), phwis_groups (text) and truncated_by_stay_length (text).
    """
    truncated_log_weights, log_cap, is_truncated = ionides_truncation(log_weights)
    per_horizon = per_horizon_wis(truncated_log_weights, returns, stay_lengths)
    weights = np.exp(truncated_log_weights - truncated_log_weights.max())
    total_weight = float(weights.sum())
    sum_weights, sum_squared_weights = weight_sums(truncated_log_weights)
    estimates = {
        "phwis": per_horizon['phwis'],
        "wis": weighted_importance_sampling(weights, returns),
        "ess": effective_sample_size(weights),
        "sum_weights": sum_weights,
        "sum_squared_weights": sum_squared_weights,
        # Group ESS (S7e-A, A3): sum over stay-length groups of each group's ESS, (sum w)^2 / sum w^2 within the group.
        # Reported next to the plain ESS because PHWIS (Doroudi et al. 2018) normalises the weights WITHIN each group,
        # while the plain ESS pools ALL patients: a few long-stay patients with large weights make the plain ESS small
        # even when every group's average rests on many equally weighted patients (weights [1, 1, 1] in one group and
        # [100] in another: plain ESS 1.06, group ESS 3 + 1 = 4). The selection cutoff stays on the plain ESS, which
        # Sun & Tang (2025) pair with PHWIS. Weakness (A4): every non-empty group adds at least 1 (one patient alone has
        # ESS = w^2 / w^2 = 1), so the group ESS is never below the number of groups (16 on val); it is a reported
        # check, never the cutoff. Group ESS: author's judgement, no published source.
        "group_ess_total": group_ess_total(per_horizon['groups']),
        "largest_weight_share": float(weights.max() / total_weight) if total_weight > 0 else float("nan"),
        "truncated_share": float(is_truncated.mean()),
        "truncated_patients": int(is_truncated.sum()),
        "log_ionides_cap": log_cap,
    }
    if with_main_extras:
        groups = per_horizon['groups']
        for length in GROUP_ESS_LENGTHS:
            estimates[f"group_ess_{length}_visits"] = groups[length]['group_ess'] if length in groups else float("nan")
        patients_in_weak_groups = sum(group['patients'] for group in groups.values() if group['group_ess'] < 2)
        estimates['share_of_patients_in_groups_with_ess_below_2'] = float(patients_in_weak_groups
                                                                          / len(truncated_log_weights) * 100)
        estimates['phwis_groups'] = phwis_groups_text(groups)
        estimates['truncated_by_stay_length'] = truncated_by_stay_length(is_truncated, stay_lengths)
    return estimates


def off_policy_estimates(agent_levels: np.ndarray, validation_data: dict, behaviour_probabilities: np.ndarray,
                         epsilon: float, config: dict, with_main_extras: bool = False) -> dict:
    """
    phwis, wis, ess, sum_weights, sum_squared_weights, group_ess_total, largest_weight_share, truncated_share,
    truncated_patients and log_ionides_cap of one epsilon (after the Ionides cap); with_main_extras (the main
    epsilon) adds the group ESS values, phwis_groups and truncated_by_stay_length (estimates_from_log_weights).
    """
    evaluation = config['evaluation']
    returns = patient_returns(validation_data[f"tier2_{config['reward']['tier2_variant']}"],
                              validation_data['patient_nbr'], validation_data['visit_index'],
                              evaluation['evaluation_discount'])
    softened = softened_probabilities(agent_levels, behaviour_probabilities, epsilon)
    log_weights, _ = patient_weights(softened, behaviour_probabilities, validation_data['action'],
                                     validation_data['patient_nbr'])
    return estimates_from_log_weights(log_weights, returns, stay_lengths(validation_data['patient_nbr']),
                                      with_main_extras)


# ---------------------------------------------------------------- one checkpoint

def q_values_of(q_network: torch.nn.Module, states: np.ndarray) -> np.ndarray:
    """Q-values [N, 8, 4] of every state, without gradients, on the network's device."""
    device = next(q_network.parameters()).device
    was_training = q_network.training
    q_network.eval()
    with torch.no_grad():
        q_values = q_network(torch.as_tensor(states, device=device)).cpu().numpy()
    q_network.train(was_training)
    return q_values


def evaluate_levels(agent_levels: np.ndarray, validation_data: dict, behaviour_probabilities: np.ndarray,
                    cohort_rows: pd.DataFrame, rule_settings: dict, config: dict) -> dict:
    """Every validation metric of a set of levels [N, 8], as one flat dict (Part 7.6 column names)."""
    level_names = config['loaded']['transitions']['preprocess']['action_space']['status_levels']
    doctor_levels = validation_data['action']
    main_epsilon = config['evaluation']['main_epsilon']
    skipped = () if config['evaluation'].get('log_weight_sums', True) else ("sum_weights", "sum_squared_weights")
    metrics: dict = {}
    for drug, value in agreement_by_drug(agent_levels, doctor_levels).items():
        metrics[f"agreement_{drug}"] = value
    for drug, shares in recommended_level_shares(agent_levels, level_names).items():
        for level_name, value in shares.items():
            metrics[f"recommended_share_{drug}_{level_name}"] = value
    violation_rates = tcvr(cohort_rows, agent_levels, rule_settings, level_names)
    metrics['tcvr_all_visits'] = violation_rates['tcvr_all_visits']
    metrics['tcvr_first_visits'] = violation_rates['tcvr_first_visits']
    for rule, value in violation_rates['tcvr_per_rule'].items():
        metrics[f"tcvr_{rule}"] = value
    metrics['fully_concordant_patients'] = fully_concordant_patients(agent_levels, doctor_levels,
                                                                     validation_data['patient_nbr'])
    for epsilon in config['evaluation']['epsilon_grid']:
        estimates = off_policy_estimates(agent_levels, validation_data, behaviour_probabilities, epsilon, config,
                                         with_main_extras=(epsilon == main_epsilon))
        for name, value in estimates.items():
            if name not in skipped:
                metrics[f"{name}_{epsilon_key(epsilon)}"] = value
    return metrics


def evaluate_checkpoint(q_network: torch.nn.Module, validation_data: dict, behaviour_probabilities: np.ndarray,
                        cohort_rows: pd.DataFrame, rule_settings: dict, config: dict) -> dict:
    """
    Validation metrics of the greedy policy of q_network, as one flat dict.

    Keys: agreement_<drug>, agreement_all_drugs;
    recommended_share_<drug>_<level> (% of val visits at that recommended
    level); tcvr_all_visits, tcvr_first_visits, tcvr_<rule>;
    fully_concordant_patients (does not depend on epsilon); and for every
    epsilon in evaluation.epsilon_grid: phwis_eps<e>, wis_eps<e>,
    ess_eps<e>, sum_weights_eps<e> and sum_squared_weights_eps<e> (when
    evaluation.log_weight_sums is true), group_ess_total_eps<e> (S7e-A),
    largest_weight_share_eps<e>,
    truncated_share_eps<e>, truncated_patients_eps<e>,
    log_ionides_cap_eps<e>; for the main epsilon also
    group_ess_2_visits_eps<e>, group_ess_3_visits_eps<e>,
    share_of_patients_in_groups_with_ess_below_2_eps<e>,
    phwis_groups_eps<e> and truncated_by_stay_length_eps<e> (logged, not
    shown in reports). The main epsilon gives the columns used for
    selection.
    """
    agent_levels = greedy_levels(q_values_of(q_network, validation_data['state']))
    return evaluate_levels(agent_levels, validation_data, behaviour_probabilities, cohort_rows, rule_settings,
                           config)


# ---------------------------------------------------------------- reference values

def doctors_reference_values(validation_data: dict, behaviour_probabilities: np.ndarray, cohort_rows: pd.DataFrame,
                             rule_settings: dict, config: dict, train_data: dict) -> dict:
    """
    The doctors' val values (Part 12, S7e R-D5): counts, mean return, PHWIS, WIS and ESS with pi_soft =
    pi_beta, TCVR and level shares. Single numbers, no confidence interval (R-D3).

    With pi_soft = pi_beta every weight is 1, so none is truncated, each
    group WIS is the group's mean return, and PHWIS = WIS = the mean return.
    """
    evaluation = config['evaluation']
    level_names = config['loaded']['transitions']['preprocess']['action_space']['status_levels']
    doctor_levels = validation_data['action']
    returns = patient_returns(validation_data[f"tier2_{config['reward']['tier2_variant']}"],
                              validation_data['patient_nbr'], validation_data['visit_index'],
                              evaluation['evaluation_discount'])
    lengths = stay_lengths(validation_data['patient_nbr'])
    log_weights, _ = patient_weights(behaviour_probabilities, behaviour_probabilities, doctor_levels,
                                     validation_data['patient_nbr'])
    estimates = estimates_from_log_weights(log_weights, returns, lengths)
    per_horizon = per_horizon_wis(ionides_truncation(log_weights)[0], returns, lengths)
    violation_rates = tcvr(cohort_rows, doctor_levels, rule_settings, level_names)
    return {
        "validation_patients": int(len(returns)),
        "validation_visits": int(len(doctor_levels)),
        "mean_patient_return": float(returns.mean()),
        "doctors_phwis": estimates['phwis'],
        "doctors_wis": estimates['wis'],
        "doctors_ess": estimates['ess'],
        "doctors_truncated_patients": estimates['truncated_patients'],
        "doctors_group_mean_returns": {str(length): group['group_wis']
                                       for length, group in per_horizon['groups'].items()},
        "doctors_patients_by_stay_length": {str(length): group['patients']
                                            for length, group in per_horizon['groups'].items()},
        "tcvr_all_visits": violation_rates['tcvr_all_visits'],
        "tcvr_first_visits": violation_rates['tcvr_first_visits'],
        "tcvr_per_rule": violation_rates['tcvr_per_rule'],
        "doctors_level_shares": recommended_level_shares(doctor_levels, level_names),
        "train_rows": int(len(train_data['done'])),
        "train_rule_firing_rows": int(train_data['tier1_fires'].sum()),
    }


DOCTORS_SOFTENED_KEYS = ("phwis", "wis", "ess", "group_ess_total", "sum_weights", "sum_squared_weights",
                         "truncated_patients")


def doctors_softened_reference_values(validation_data: dict, behaviour_probabilities: np.ndarray,
                                      config: dict) -> dict:
    """
    The doctors' softened policy: the doctors' recorded levels evaluated as a policy with the same softened
    estimator as the agent (S7e R-D14, named in S7e-A).

    Nambiar et al. (2023), section 5.3: "To ensure a fair comparison between the SoC and the RL agents, we applied
    softening to the SoC policy and calculated WIS estimates." Per drug the agent level is the doctor's level, so
    rho = (1 - eps) / pi_beta(doctor's level) + eps. It is a reference line in the plots, a row in the reports and
    the softened bar of Rule B (reported only), never a selection condition.

    Returns
    -------
    dict
        {epsilon key: {phwis, wis, ess, group_ess_total, sum_weights,
        sum_squared_weights, truncated_patients}} for every epsilon of
        evaluation.epsilon_grid.
    """
    recorded_levels = np.asarray(validation_data['action']).astype(int)
    values = {}
    for epsilon in config['evaluation']['epsilon_grid']:
        estimates = off_policy_estimates(recorded_levels, validation_data, behaviour_probabilities, epsilon, config)
        values[epsilon_key(epsilon)] = {key: estimates[key] for key in DOCTORS_SOFTENED_KEYS}
    return values


def reference_values_path(config: dict):
    return project_path(config['runs_dir']) / REFERENCE_VALUES_NAME


def write_reference_values(config: dict, validation_data: dict, behaviour_probabilities_by_variant: dict,
                           cohort_rows: pd.DataFrame, rule_settings: dict, train_data: dict) -> dict:
    """
    Compute the doctors' reference values and write runs/reference_values.json.

    behaviour_probabilities_by_variant: {'main': [N, 8, 4]} of val (S7e-A: only the main pi_beta is used).
    """
    values = {
        "spec": "S7e",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **doctors_reference_values(validation_data, behaviour_probabilities_by_variant['main'], cohort_rows,
                                   rule_settings, config, train_data),
        "doctors_softened": doctors_softened_reference_values(
            validation_data, behaviour_probabilities_by_variant['main'], config),
        "units": "tcvr and level shares in % of visits (tcvr_first_visits: % of first visits)",
        **transitions_hashes(config),
        "behaviour_policy_hashes": behaviour_policy_hashes(config),
    }
    path = reference_values_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n")
    return values


def read_reference_values(config: dict) -> dict:
    """
    runs/reference_values.json; raises if missing, written before S7e-A (no doctors_softened values, values
    without group_ess_total or another epsilon grid), or computed on other transitions or another behaviour
    policy.
    """
    path = reference_values_path(config)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: it is written by python -m scripts.train.")
    values = json.loads(path.read_text())
    if any(values.get(key) != hashes for key, hashes in transitions_hashes(config).items()):
        raise ValueError(f"{path} was computed on other transitions: re-run python -m scripts.train.")
    if values.get('behaviour_policy_hashes') != behaviour_policy_hashes(config):
        raise ValueError(f"{path} was computed with another behaviour policy: re-run python -m scripts.train.")
    expected_keys = {epsilon_key(epsilon) for epsilon in config['evaluation']['epsilon_grid']}
    doctors_softened = values.get('doctors_softened', {})
    if set(doctors_softened) != expected_keys or any(set(DOCTORS_SOFTENED_KEYS) - set(epsilon_values)
                                                     for epsilon_values in doctors_softened.values()):
        raise ValueError(f"{path} has no doctors' softened policy values for the current epsilon grid (written "
                         "before S7e-A): re-run python -m scripts.train.")
    return values
