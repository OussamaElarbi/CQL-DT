"""
Tests for src/training (Spec S7 Part 11, S7a Part 9, S7c Part 6, S7d Part 5, S7e Part 10, S7e-A Part 5).

Small hand-made arrays (2-3 patients, 2 drugs where possible) for the
networks, losses, the kNN behaviour policy, the samplers, the importance
weights and the selection; the real val rows for TCVR and the real
transitions for the resume test (skipped when the data or the behaviour
policy are not built).
"""

import copy
import json
import math
import re

import numpy as np
import pandas as pd
import pytest
import torch

from src.rewards.tier1 import rule_state_conditions
from src.training import load_train_config
from src.training import trainer as trainer_module
from src.training.behaviour_policy import (
    META_NAME,
    choose_neighbour_setting,
    grouped_folds,
    level_shares,
    load_behaviour_probabilities,
    multiclass_brier_score,
    own_split_probabilities,
    probability_file_name,
)
from src.training.evaluation import (
    agreement_by_drug,
    doctors_softened_reference_values,
    effective_sample_size,
    estimates_from_log_weights,
    fully_concordant_patients,
    greedy_levels,
    group_ess_total,
    ionides_truncation,
    load_validation_cohort,
    off_policy_estimates,
    patient_returns,
    patient_weights,
    per_horizon_wis,
    read_reference_values,
    reference_values_path,
    softened_probabilities,
    stay_lengths,
    tcvr,
    weight_sums,
    weighted_importance_sampling,
)
from src.training.losses import cql_penalty_per_drug, q_of_doctor_action, td_loss, td_target, training_reward
from src.training.networks import FactoredQNetwork
from src.training.run_logging import FINAL_STATUSES, convert_train_log, read_runs_index
from src.training.run_plan import (
    EXPERIMENTS,
    budget_check_lines,
    budget_check_table,
    choose_main,
    choose_rule_b,
    cutoff_sweep,
    frontier_phase,
    make_run_list,
    make_run_name,
    mean_and_sd,
    pareto_frontier,
    read_run_list,
    rule_b_bars,
    select_settings,
    selected_settings_path,
    selection_report,
    setting_table,
    write_phase_outputs,
)
from src.training.sampler import (
    StratifiedRuleFiringSampler,
    UniformSampler,
    admission_type_labels,
    largest_remainder_slots,
    make_sampler,
    readmission_labels,
)
from src.training.trainer import (
    RETIRED_PROGRESS_KEYS,
    MetricWindow,
    Progress,
    build_agent,
    is_improvement,
    load_latest_checkpoint,
    load_run_inputs,
    normalise_run_settings,
    save_latest_checkpoint,
    train_run,
    training_tensors,
)
from src.transitions import load_transitions, project_path

LEVELS = ["No", "Down", "Steady", "Up"]
CONFIG = load_train_config()
TRANSITIONS_BUILT = (project_path(CONFIG['loaded']['transitions']['output_dir']) / "val.npz").exists()
BEHAVIOUR_POLICY_BUILT = all(
    (project_path(CONFIG['behaviour_policy_dir']) / probability_file_name("val", variant)).exists()
    for variant in ("main", "train_laplace"))
REFERENCE_VALUES_WRITTEN = reference_values_path(CONFIG).exists()
needs_data = pytest.mark.skipif(not TRANSITIONS_BUILT, reason="transitions not built")
needs_behaviour_policy = pytest.mark.skipif(not (TRANSITIONS_BUILT and BEHAVIOUR_POLICY_BUILT),
                                            reason="behaviour policy not built")
needs_reference_values = pytest.mark.skipif(not (TRANSITIONS_BUILT and BEHAVIOUR_POLICY_BUILT
                                                 and REFERENCE_VALUES_WRITTEN),
                                            reason="reference values not written")


# ---------------------------------------------------------------- networks and losses

def test_factored_network_shape():
    states = torch.zeros(5, 141)
    q_network = FactoredQNetwork(141, [256, 256], 8, 4)
    assert q_network(states).shape == (5, 8, 4)


def test_q_of_doctor_action_and_full_decision():
    q_values = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]],
                             [[-1.0, -2.0, -3.0, -4.0], [0.5, 0.6, 0.7, 0.8]]])          # 2 visits, 2 drugs
    doctor_levels = torch.tensor([[3, 0], [1, 2]])
    picked = q_of_doctor_action(q_values, doctor_levels)
    assert torch.equal(picked, torch.tensor([[4.0, 10.0], [-2.0, 0.7]]))
    target_values = torch.tensor([14.0, -1.3])                    # = Q(s, a), so the TD loss is 0
    assert td_loss(picked, target_values, torch.ones(2)).item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(picked.sum(dim=1), target_values)


def test_td_target_done_and_discount_zero():
    reward = torch.tensor([1.0, -0.5])
    next_q_values = torch.tensor([[[0.0, 2.0, 1.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
                                  [[0.0, 2.0, 1.0, 0.0], [3.0, 0.0, 0.0, 0.0]]])         # sum of max = 5
    done_flags = torch.tensor([1.0, 0.0])
    assert torch.allclose(td_target(reward, next_q_values, done_flags, 0.9), torch.tensor([1.0, -0.5 + 0.9 * 5]))
    assert torch.allclose(td_target(reward, next_q_values, torch.zeros(2), 0.0), reward)


def test_cql_penalty_hand_computed():
    q_values = torch.tensor([[[1.0, 2.0, 0.0, 0.0]]])             # one visit, one drug
    q_doctor = q_of_doctor_action(q_values, torch.tensor([[1]]))
    expected = math.log(math.e + math.e ** 2 + 2.0) - 2.0
    assert cql_penalty_per_drug(q_values, q_doctor).item() == pytest.approx(expected, rel=1e-6)


def test_training_reward():
    assert training_reward(-5.0, -1.0, 0.5, 5.0) == pytest.approx(-1.0)
    assert training_reward(2.0, 0.5, 0.25, 5.0) == pytest.approx(0.25 * 0.4 + 0.75 * 0.5)
    assert training_reward(2.0, 0.5, 0.25, 5.0) == pytest.approx(0.475)


# ---------------------------------------------------------------- kNN behaviour policy

def test_neighbour_count_grid_matches_formula():
    train_visits = 29265
    expected = [round(math.exp(math.log(21) + (i / 7) * (math.log(5 * math.sqrt(train_visits)) - math.log(21))))
                for i in range(10)]
    assert CONFIG['behaviour_policy']['neighbour_counts'] == expected
    assert expected[7] == 855 and expected[-1] == 2467


def test_level_shares_hand_computed():
    reference_levels = np.array([[0] * 8, [0] * 8, [2] * 8])      # 3 reference visits: metformin No, No, Steady
    neighbour_rows = np.array([[0, 1, 2]])                         # one query, 3 neighbours
    plain = level_shares(neighbour_rows, reference_levels, 4, pseudo_count=0)
    assert plain.shape == (1, 8, 4)
    assert plain[0, 0] == pytest.approx([2 / 3, 0.0, 1 / 3, 0.0])
    laplace = level_shares(neighbour_rows, reference_levels, 4, pseudo_count=1)
    assert laplace[0, 0] == pytest.approx([3 / 7, 1 / 7, 2 / 7, 1 / 7])
    assert np.allclose(laplace.sum(axis=2), 1.0) and np.allclose(plain.sum(axis=2), 1.0)


def test_own_split_includes_the_visit_itself():
    generator = np.random.default_rng(0)
    states = np.repeat(generator.normal(size=(4, 3)), 10, axis=0).astype(np.float32)   # 40 visits, 4 distinct states
    doctor_levels = generator.integers(0, 4, size=(40, 8))
    neighbour_count = 5                                            # fewer than the 10 identical copies
    probabilities = own_split_probabilities(states, doctor_levels, neighbour_count, "euclidean", chunk_size=7)
    of_doctor_level = np.take_along_axis(probabilities, doctor_levels[:, :, None], axis=2)[:, :, 0]
    assert (of_doctor_level >= 1 / neighbour_count - 1e-12).all()
    assert np.allclose(probabilities.sum(axis=2), 1.0)


def test_brier_hand_computed():
    probabilities = np.array([[[0.7, 0.2, 0.1, 0.0]]])             # one visit, one drug; doctor: No
    assert multiclass_brier_score(probabilities, np.array([[0]]))[0] == pytest.approx(0.14)


def test_grouped_folds_keep_patients_together():
    patient_ids = np.repeat(np.arange(30), [1, 2, 3] * 10)        # 30 patients, 60 visits
    folds = grouped_folds(patient_ids, 5)
    held_out_counts = np.zeros(len(patient_ids), dtype=int)
    for reference_rows, held_out_rows in folds:
        assert not set(patient_ids[reference_rows]) & set(patient_ids[held_out_rows])
        held_out_counts[held_out_rows] += 1
    assert (held_out_counts == 1).all()


def test_neighbour_selection_lowest_brier():
    table = [{"neighbour_count": 61, "distance": "euclidean", "brier_mean": 0.50},
             {"neighbour_count": 36, "distance": "manhattan", "brier_mean": 0.45},
             {"neighbour_count": 21, "distance": "euclidean", "brier_mean": 0.45},
             {"neighbour_count": 21, "distance": "manhattan", "brier_mean": 0.45}]
    chosen = choose_neighbour_setting(table)
    assert (chosen['neighbour_count'], chosen['distance']) == (21, "euclidean")
    assert choose_neighbour_setting(table[:1] + table[1:2])['neighbour_count'] == 36


# ---------------------------------------------------------------- samplers

def _toy_sampler(seed=0, rows=1000, batch_size=256):
    generator = np.random.default_rng(seed)
    admission_types = generator.choice(["Emergency", "Elective", "Unknown"], size=rows, p=[0.7, 0.2, 0.1])
    readmissions = generator.choice(["NO", ">30", "<30"], size=rows, p=[0.5, 0.35, 0.15])
    tier1_fires = (generator.random(rows) < 0.24).astype(np.uint8)
    sampler = StratifiedRuleFiringSampler(admission_types, readmissions, tier1_fires, batch_size, 0.5,
                                          np.random.default_rng(seed), ["Emergency", "Elective", "Unknown"],
                                          ["NO", ">30", "<30"])
    return sampler, tier1_fires


def test_stratified_sampler_no_repeats_in_batch():
    sampler, _ = _toy_sampler()
    for _ in range(2000):
        batch = sampler.sample()
        assert batch.shape == (256,)
        assert len(np.unique(batch)) == 256


def test_stratified_sampler_slots():
    sampler, tier1_fires = _toy_sampler()
    summary = sampler.summary()
    assert sum(row['rule_firing_slots'] + row['other_slots'] for row in summary) == 256
    assert abs(sum(row['rule_firing_slots'] for row in summary) - 128) <= 1
    targets = []
    for row in summary:
        stratum_target = 256 * (row['rule_firing_rows'] + row['other_rows']) / 1000
        if row['rule_firing_rows'] == 0:
            targets += [0.0, stratum_target]
        elif row['other_rows'] == 0:
            targets += [stratum_target, 0.0]
        else:
            targets += [stratum_target * 0.5, stratum_target * 0.5]
    expected = largest_remainder_slots(targets, 256)
    actual = [slots for row in summary for slots in (row['rule_firing_slots'], row['other_slots'])]
    assert actual == expected
    batch = sampler.sample()
    assert abs(tier1_fires[batch].sum() - 128) <= 1
    assert largest_remainder_slots([1.5, 1.5, 1.0], 4) == [2, 1, 1]       # tie: the first pool wins


def test_stratified_sampler_each_row_once_per_pass():
    sampler, _ = _toy_sampler()
    pool = max(sampler.pools, key=lambda candidate: len(candidate.rows))
    pool_size = len(pool.rows)
    draws_for_three_passes = math.ceil(3 * pool_size / pool.slots)
    stream = np.concatenate([pool.draw() for _ in range(draws_for_three_passes)])   # pass after pass
    for pass_number in range(3):
        one_pass = stream[pass_number * pool_size:(pass_number + 1) * pool_size]
        assert sorted(one_pass) == sorted(pool.rows)


def test_stratified_sampler_state_restores():
    sampler, _ = _toy_sampler(seed=3)
    for _ in range(7):
        sampler.sample()
    saved_state = copy.deepcopy(sampler.get_state())
    expected = [sampler.sample() for _ in range(50)]
    sampler.set_state(saved_state)
    actual = [sampler.sample() for _ in range(50)]
    for expected_batch, actual_batch in zip(expected, actual):
        assert np.array_equal(expected_batch, actual_batch)


def test_uniform_sampler_without_replacement():
    sampler = UniformSampler(1000, 256, np.random.default_rng(0))
    batches = [sampler.sample() for _ in range(4)]
    for batch in batches:
        assert len(np.unique(batch)) == 256 and batch.min() >= 0 and batch.max() < 1000
    assert len(np.unique(np.concatenate(batches[:3]))) == 768      # 3 batches fit in one pass: no repeats
    pool = UniformSampler(1000, 256, np.random.default_rng(1)).pools[0]
    stream = np.concatenate([pool.draw() for _ in range(8)])        # 2048 rows from a fresh pool: two full passes
    assert sorted(stream[:1000]) == list(range(1000))
    assert sorted(stream[1000:2000]) == list(range(1000))


def test_stratum_labels():
    states = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    labels = admission_type_labels(states, ["admission_type_id__Emergency", "admission_type_id__Elective"],
                                   {"Emergency": "admission_type_id__Emergency",
                                    "Elective": "admission_type_id__Elective"})
    assert list(labels) == ["Emergency", "Elective", "Unknown"]
    variant = {"NO": 1, ">30": -1, "<30": -2}
    assert list(readmission_labels(np.array([0.5, -0.5, -1.0, 0.5000001]), variant)) == ["NO", ">30", "<30", "NO"]
    with pytest.raises(ValueError, match="matches no readmission label"):
        readmission_labels(np.array([0.5, 0.25]), variant)


@needs_data
def test_make_sampler_on_train():
    train_data = load_transitions("train", CONFIG['loaded']['transitions'])
    sampler = make_sampler("rule_firing_half", train_data, CONFIG, seed=0)
    summary = sampler.summary()
    assert len(summary) == 9
    assert sum(row['rule_firing_rows'] + row['other_rows'] for row in summary) == len(train_data['done'])
    assert sum(row['rule_firing_slots'] + row['other_slots'] for row in summary) == 256
    batch = sampler.sample()
    assert len(np.unique(batch)) == 256
    with pytest.raises(ValueError, match="Unknown sampler"):
        make_sampler("other", train_data, CONFIG, seed=0)


# ---------------------------------------------------------------- importance sampling

BEHAVIOUR = np.array([[[0.6, 0.1, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]],
                      [[0.05, 0.05, 0.8, 0.1], [0.7, 0.1, 0.1, 0.1]],
                      [[0.3, 0.3, 0.3, 0.1], [0.4, 0.2, 0.2, 0.2]]])            # 3 visits, 2 drugs


def test_softened_probabilities():
    epsilon = 0.1
    agent_levels = np.array([[0, 3], [2, 1], [1, 0]])
    softened = softened_probabilities(agent_levels, BEHAVIOUR, epsilon)
    assert np.allclose(softened.sum(axis=2), 1.0)
    for visit in range(3):
        for drug in range(2):
            for level in range(4):
                expected = epsilon * BEHAVIOUR[visit, drug, level]
                if level == agent_levels[visit, drug]:
                    expected += 1 - epsilon
                assert softened[visit, drug, level] == pytest.approx(expected)
    assert (softened > 0).all()


@pytest.mark.parametrize("behaviour_of_doctor_level", [0.001, 0.2, 0.5, 0.99])
def test_disagreement_ratio_equals_epsilon(behaviour_of_doctor_level):
    epsilon = 0.0131
    other = (1 - behaviour_of_doctor_level) / 3
    behaviour = np.array([[[behaviour_of_doctor_level, other, other, other]]])     # 1 visit, 1 drug
    softened = softened_probabilities(np.array([[2]]), behaviour, epsilon)         # agent: level 2, doctor: 0
    log_weights, floored_count = patient_weights(softened, behaviour, np.array([[0]]), np.array([7]))
    assert np.exp(log_weights[0]) == pytest.approx(epsilon) and floored_count == 0


def test_doctors_weights_untruncated():
    patient_ids = np.array([5, 5, 9])                              # patient 5: 2 visits, patient 9: 1
    doctor_levels = np.array([[0, 1], [2, 0], [1, 3]])
    log_weights, _ = patient_weights(BEHAVIOUR, BEHAVIOUR, doctor_levels, patient_ids)
    returns = patient_returns(np.array([0.5, -1.0, -0.5]), patient_ids, np.array([0, 1, 0]), 1.0)
    assert np.allclose(log_weights, 0.0)
    assert np.allclose(returns, [-0.5, -0.5])
    estimates = estimates_from_log_weights(log_weights, returns, stay_lengths(patient_ids))
    assert estimates['truncated_patients'] == 0 and estimates['truncated_share'] == 0.0
    assert estimates['wis'] == pytest.approx(returns.mean())
    assert estimates['phwis'] == pytest.approx(returns.mean())
    assert estimates['ess'] == pytest.approx(2.0)


def test_patient_returns_discount():
    returns = patient_returns(np.array([1.0, 1.0, 1.0]), np.array([1, 1, 1]), np.array([0, 1, 2]), 0.5)
    assert returns == pytest.approx([1.75])


def test_wis_worked_example():
    weights = np.array([2.5, 0.2, 1.2, 0.1])
    returns = np.array([1.0, -1.5, -0.5, -2.0])
    assert weighted_importance_sampling(weights, returns) == pytest.approx(0.35)
    assert effective_sample_size(weights) == pytest.approx(2.07, abs=0.005)


def test_ionides_truncation_hand_computed():
    log_weights = np.log([1.0, 2.0, 3.0, 100.0])                   # mean 26.5, tau = 26.5 * sqrt(4) = 53
    truncated_log_weights, log_cap, is_truncated = ionides_truncation(log_weights)
    assert math.exp(log_cap) == pytest.approx(53.0)
    assert np.exp(truncated_log_weights) == pytest.approx([1.0, 2.0, 3.0, 53.0])
    assert list(is_truncated) == [False, False, False, True]
    estimates = estimates_from_log_weights(log_weights, np.array([1.0, 1.0, 1.0, 0.0]),
                                           stay_lengths=np.array([2, 3, 3, 7]), with_main_extras=True)
    assert estimates['truncated_share'] == pytest.approx(0.25) and estimates['truncated_patients'] == 1
    assert estimates['wis'] == pytest.approx(6 / 59)
    assert estimates['largest_weight_share'] == pytest.approx(53 / 59)
    assert estimates['truncated_by_stay_length'] == "7:1"
    assert estimates['phwis'] == pytest.approx(0.25 * 1.0 + 0.5 * 1.0 + 0.25 * 0.0)
    assert estimates['group_ess_2_visits'] == pytest.approx(1.0) and estimates['group_ess_3_visits'] == pytest.approx(
        (2 + 3) ** 2 / (4 + 9))
    assert estimates['share_of_patients_in_groups_with_ess_below_2'] == pytest.approx(100.0)   # 1, 25/13, 1
    assert estimates['phwis_groups'].startswith("2:1:1.0:1.0000;3:2:")
    assert estimates['sum_weights'] == pytest.approx(59.0)                  # after the cap: 1 + 2 + 3 + 53
    assert estimates['sum_squared_weights'] == pytest.approx(1 + 4 + 9 + 53 ** 2)
    assert estimates['ess'] == pytest.approx(estimates['sum_weights'] ** 2 / estimates['sum_squared_weights'],
                                             rel=1e-9)


def test_ionides_no_overflow():
    log_weights = np.array([0.0, 100.0, 400.0, 800.0])
    estimates = estimates_from_log_weights(log_weights, np.array([-1.0, 0.5, -0.5, 0.0]), np.array([1, 1, 2, 2]))
    assert np.isfinite(estimates['wis']) and np.isfinite(estimates['ess']) and estimates['ess'] > 0
    assert np.isfinite(estimates['log_ionides_cap']) and np.isfinite(estimates['phwis'])


def test_zero_behaviour_probability_is_floored_and_counted():
    behaviour = np.array([[[0.0, 1.0, 0.0, 0.0]]])                 # doctor chose a level with pi_beta 0
    softened = softened_probabilities(np.array([[0]]), behaviour, 0.01)
    log_weights, floored_count = patient_weights(softened, behaviour, np.array([[0]]), np.array([1]))
    assert floored_count == 1 and np.isfinite(log_weights).all()


# ---------------------------------------------------------------- per-horizon WIS (S7c)

def test_phwis_hand_computed():
    log_weights = np.log([3.0, 1.0, 3.0])                          # P1, P2 (2 visits), P3 (3 visits)
    returns = np.array([0.0, -1.0, -1.0])
    lengths = np.array([2, 2, 3])
    result = per_horizon_wis(log_weights, returns, lengths)
    assert result['groups'][2]['group_wis'] == pytest.approx(-0.25)
    assert result['groups'][3]['group_wis'] == pytest.approx(-1.0)
    assert result['groups'][2]['share'] == pytest.approx(2 / 3) and result['groups'][2]['patients'] == 2
    assert result['phwis'] == pytest.approx(-0.5)
    assert weighted_importance_sampling(np.exp(log_weights), returns) == pytest.approx(-4 / 7)


def test_phwis_doctors_equals_mean_return():
    returns = np.array([0.5, -1.0, -0.5, -2.0, 0.5])
    lengths = np.array([1, 2, 2, 3, 1])
    result = per_horizon_wis(np.zeros(5), returns, lengths)
    assert result['phwis'] == pytest.approx(returns.mean())
    for length, group in result['groups'].items():
        assert group['group_wis'] == pytest.approx(returns[lengths == length].mean())
        assert group['group_ess'] == pytest.approx(group['patients'])


def test_phwis_single_length_equals_plain_wis():
    log_weights = np.array([0.3, -2.0, 1.5, 0.0])
    returns = np.array([1.0, -1.5, -0.5, -2.0])
    result = per_horizon_wis(log_weights, returns, np.full(4, 3))
    assert result['phwis'] == pytest.approx(weighted_importance_sampling(np.exp(log_weights), returns))


def test_phwis_scale_invariant():
    log_weights = np.array([0.3, -2.0, 1.5, 0.0, 4.0])
    returns = np.array([1.0, -1.5, -0.5, -2.0, 0.0])
    lengths = np.array([1, 1, 2, 2, 2])
    base = per_horizon_wis(log_weights, returns, lengths)['phwis']
    assert per_horizon_wis(log_weights + 123.4, returns, lengths)['phwis'] == pytest.approx(base)
    assert per_horizon_wis(log_weights - 50.0, returns, lengths)['phwis'] == pytest.approx(base)


def test_phwis_tiny_group_weights():
    log_weights = np.array([0.0, 0.5, -40.0, -41.0])              # the 5-visit group is 40 below the others
    returns = np.array([0.0, -1.0, -2.0, -4.0])
    lengths = np.array([2, 2, 5, 5])
    result = per_horizon_wis(log_weights, returns, lengths)
    group = result['groups'][5]
    assert np.isfinite(group['group_wis']) and group['group_wis'] == pytest.approx((-2.0 + math.exp(-1) * -4.0)
                                                                                    / (1 + math.exp(-1)))
    assert np.isfinite(result['phwis'])
    with pytest.raises(ValueError, match="not finite"):
        per_horizon_wis(np.array([0.0, -np.inf]), np.zeros(2), np.array([1, 1]))


def test_stay_lengths_order():
    patient_ids = np.array([9, 9, 4, 9, 4, 7])                     # sorted patient order: 4, 7, 9
    assert list(stay_lengths(patient_ids)) == [2, 1, 3]
    returns = patient_returns(np.array([1.0, 1.0, 10.0, 1.0, 10.0, 100.0]), patient_ids, np.zeros(6), 1.0)
    assert list(returns) == [20.0, 100.0, 3.0]


def test_weight_sums_and_ess():
    """S7e Part 10.7: weights [1, 2, 3, 100] -> sum 106, sum of squares 10,014, ESS 1.122."""
    sum_weights, sum_squared_weights = weight_sums(np.log([1.0, 2.0, 3.0, 100.0]))
    assert sum_weights == pytest.approx(106.0) and sum_squared_weights == pytest.approx(10014.0)
    assert sum_weights ** 2 / sum_squared_weights == pytest.approx(1.122, abs=5e-4)
    assert sum_weights ** 2 / sum_squared_weights == pytest.approx(effective_sample_size(np.array([1, 2, 3, 100.0])),
                                                                   rel=1e-12)
    assert weight_sums(np.array([800.0, 0.0]))[1] == np.inf               # beyond float64: inf, not an error


def test_group_ess_hand_example():
    """S7e-A Part 5.1: [1, 1, 1] in the 2-visit group and [100] in the 10-visit group -> group ESS 3 + 1 = 4, plain
    ESS 10,609 / 10,003 = 1.06."""
    weights, lengths = np.array([1.0, 1.0, 1.0, 100.0]), np.array([2, 2, 2, 10])
    groups = per_horizon_wis(np.log(weights), np.zeros(4), lengths)['groups']
    assert group_ess_total(groups) == pytest.approx(4.0)
    assert effective_sample_size(weights) == pytest.approx(10609 / 10003) and round(10609 / 10003, 2) == 1.06


def test_group_ess_equal_weights_give_n():
    """S7e-A Part 5.2: four patients, weights 1, lengths [2, 2, 2, 10] -> group ESS 4 (also through the logging)."""
    estimates = estimates_from_log_weights(np.zeros(4), np.zeros(4), np.array([2, 2, 2, 10]))
    assert estimates['group_ess_total'] == pytest.approx(4.0) and estimates['ess'] == pytest.approx(4.0)


def test_group_ess_floor_of_one_per_group():
    """S7e-A Part 5.3 (A4): one patient in each of 3 groups, weights [1, 50, 1000] -> group ESS 3, plain ESS 1.102."""
    weights, lengths = np.array([1.0, 50.0, 1000.0]), np.array([1, 2, 3])
    assert group_ess_total(per_horizon_wis(np.log(weights), np.zeros(3), lengths)['groups']) == pytest.approx(3.0)
    assert effective_sample_size(weights) == pytest.approx(1051 ** 2 / (1 + 2500 + 1_000_000))
    assert effective_sample_size(weights) == pytest.approx(1.102, abs=5e-4)
    assert estimates_from_log_weights(np.log(weights), np.zeros(3), lengths)['group_ess_total'] == pytest.approx(3.0)


def test_doctors_softened_ratio():
    """S7e Part 10.8: agent level = doctor's level, so rho = (1 - eps) / pi_beta + eps per drug."""
    epsilon, behaviour_of_doctor_level = 0.0131, 0.951
    other = (1 - behaviour_of_doctor_level) / 3
    behaviour = np.array([[[behaviour_of_doctor_level, other, other, other]]])
    doctor_levels = np.array([[0]])
    softened = softened_probabilities(doctor_levels, behaviour, epsilon)
    log_weights, _ = patient_weights(softened, behaviour, doctor_levels, np.array([1]))
    assert np.exp(log_weights[0]) == pytest.approx((1 - epsilon) / behaviour_of_doctor_level + epsilon)
    assert np.exp(log_weights[0]) == pytest.approx(1.0508, abs=5e-5)

    data = _toy_transitions()
    behaviour = np.full((3, 2, 4), 0.25)
    reference = doctors_softened_reference_values(data, behaviour, CONFIG)
    assert set(reference) == {f"eps{epsilon:g}" for epsilon in CONFIG['evaluation']['epsilon_grid']}
    main = reference[f"eps{CONFIG['evaluation']['main_epsilon']:g}"]
    assert set(main) == {"phwis", "wis", "ess", "group_ess_total", "sum_weights", "sum_squared_weights",
                         "truncated_patients"}
    direct = off_policy_estimates(data['action'], data, behaviour, CONFIG['evaluation']['main_epsilon'], CONFIG)
    assert main['phwis'] == pytest.approx(direct['phwis']) and main['ess'] == pytest.approx(direct['ess'])


def test_greedy_agreement_and_concordance():
    q_values = np.array([[[0, 5, 1, 0], [9, 0, 0, 0]], [[0, 0, 0, 3], [0, 2, 0, 0]]], dtype=float)
    agent_levels = greedy_levels(q_values)
    assert np.array_equal(agent_levels, [[1, 0], [3, 1]])
    agreement = agreement_by_drug(agent_levels, np.array([[1, 0], [3, 2]]), ["drug_a", "drug_b"])
    assert agreement == {"drug_a": 100.0, "drug_b": 50.0, "all_drugs": 50.0}
    assert fully_concordant_patients(agent_levels, np.array([[1, 0], [3, 2]]), np.array([4, 8])) == 1


# ---------------------------------------------------------------- TCVR

@pytest.fixture(scope="module")
def validation_cohort():
    validation_data = load_transitions("val", CONFIG['loaded']['transitions'])
    cohort_rows, rule_settings = load_validation_cohort(CONFIG, validation_data)
    return validation_data, cohort_rows, rule_settings


@needs_data
def test_tcvr_doctors_matches_rewards_csv(validation_cohort):
    validation_data, cohort_rows, rule_settings = validation_cohort
    rewards = pd.read_csv(project_path(CONFIG['loaded']['transitions']['rewards_dir']) / "rewards.csv")
    rewards = rewards.set_index('encounter_id').loc[validation_data['encounter_id']]
    rules = list(rule_settings['tier1']['rules'])
    expected_violations = int((rewards[rules] < 0).any(axis=1).sum())
    assert expected_violations == 1043 and len(rewards) == 6293
    rates = tcvr(cohort_rows, validation_data['action'], rule_settings, LEVELS)
    assert rates['tcvr_all_visits'] == pytest.approx(expected_violations / 6293 * 100)
    assert rates['tcvr_first_visits'] == pytest.approx(548 / 2279 * 100)


@needs_data
def test_tcvr_counterfactual_action(validation_cohort):
    _, cohort_rows, rule_settings = validation_cohort
    conditions = rule_state_conditions(cohort_rows, rule_settings)
    heart_failure_only = conditions['R13'] & ~conditions['R07'] & ~conditions['R11'] & ~conditions['R12']
    visit = cohort_rows.loc[[heart_failure_only.idxmax()]].reset_index(drop=True)
    metformin_steady = np.zeros((1, 8), dtype=int)
    metformin_steady[0, 0] = LEVELS.index("Steady")                # metformin is the first drug
    with_metformin = tcvr(visit, metformin_steady, rule_settings, LEVELS)
    without_metformin = tcvr(visit, np.zeros((1, 8), dtype=int), rule_settings, LEVELS)
    assert with_metformin['tcvr_per_rule']['R13'] == 100.0 and with_metformin['tcvr_all_visits'] == 100.0
    assert without_metformin['tcvr_per_rule']['R13'] == 0.0 and without_metformin['tcvr_all_visits'] == 0.0


# ---------------------------------------------------------------- selection and run lists

def test_config_s7e():
    """S7e Part 10.1."""
    assert CONFIG['training']['total_steps'] == 150000 and "patience_evaluations" not in CONFIG['training']
    assert CONFIG['grids']['cql_alpha'] == [0.0, 0.1, 0.5, 0.8, 1.0, 2.0, 5.0, 10.0]
    assert CONFIG['grids']['tuning_seeds'] == [0, 1, 2, 3, 4] and CONFIG['grids']['final_seeds'] == [5, 6, 7, 8, 9]
    assert "cql_alpha_extension" not in CONFIG['grids']
    for removed in ("seed_bootstrap_resamples", "patient_bootstrap_resamples", "save_patient_log_weights"):
        assert removed not in CONFIG['evaluation']
    assert CONFIG['selection']['minimum_usable_seeds'] == 3 and CONFIG['selection']['ess_cutoff_sweep_step'] == 5


def test_e1_run_list_and_no_e1b():
    """S7e Part 10.2."""
    run_list = make_run_list("E1", CONFIG)
    assert len(run_list) == 480 and run_list['run_name'].is_unique
    assert set(run_list['seed']) == {0, 1, 2, 3, 4} and list(run_list['seed'][:96]) == [0] * 96
    assert run_list['run_name'].str.startswith("E1_").all()
    assert set(run_list['cql_alpha']) == {0.0, 0.1, 0.5, 0.8, 1.0, 2.0, 5.0, 10.0}
    with pytest.raises(ValueError, match="Unknown experiment"):
        make_run_list("E1b", CONFIG)


def test_mean_and_sample_sd():
    """S7e Part 10.3: [-0.9, -1.0, -0.95] -> mean -0.95, SD 0.05 (divide by n - 1)."""
    mean, sd = mean_and_sd([-0.9, -1.0, -0.95])
    assert mean == pytest.approx(-0.95) and sd == pytest.approx(0.05)
    assert np.isnan(mean_and_sd([-0.9])[1]) and mean_and_sd([-0.9])[0] == -0.9
    assert all(np.isnan(value) for value in mean_and_sd([]))


def _toy_tuning_rows(experiment, cql_alpha, tier1_weight, phwis, violation_rate, statuses=("completed",) * 5,
                     ess=30.0, **overrides):
    epsilons = CONFIG['evaluation']['epsilon_grid']
    return [{"run_name": f"{experiment}_a{cql_alpha}_l{tier1_weight}_s{seed}", "experiment": experiment,
             "cql_alpha": cql_alpha, "tier1_weight": tier1_weight, "discount": 0.99, "seed": seed,
             "sampler": "rule_firing_half", "link_variant": "main", "tier2_variant": "main", "status": status,
             "score_main_phwis": phwis, "score_main_wis": phwis - 1.0, "score_main_ess": ess,
             "score_tcvr_all_visits": violation_rate, "score_agreement_all_drugs": 20.0,
             **{f"score_phwis_eps{epsilon:g}": phwis for epsilon in epsilons},
             **{f"score_wis_eps{epsilon:g}": phwis - 1.0 for epsilon in epsilons},
             **{f"score_ess_eps{epsilon:g}": ess for epsilon in epsilons}, **overrides}
            for seed, status in enumerate(statuses)]


MAIN_KEY = f"eps{CONFIG['evaluation']['main_epsilon']:g}"
DOCTORS = {"tcvr_all_visits": 16.57, "mean_patient_return": -0.9754,
           "doctors_softened": {MAIN_KEY: {"phwis": -0.9528, "wis": -5.3, "ess": 2.3, "group_ess_total": 20.0,
                                           "sum_weights": 1.2e18, "sum_squared_weights": 6.5e35,
                                           "truncated_patients": 1}}}


def _abc_index():
    """Settings A(-0.90, ESS 40), B(-0.95, 60), C(-0.96, 50), all eligible, and an ineligible D (TCVR too high)."""
    return pd.DataFrame(_toy_tuning_rows("E1", 0.1, 0.5, -0.90, 10.0, ess=40.0)          # A
                        + _toy_tuning_rows("E1", 0.5, 0.5, -0.95, 10.0, ess=60.0)        # B
                        + _toy_tuning_rows("E1", 1.0, 0.5, -0.96, 10.0, ess=50.0)        # C
                        + _toy_tuning_rows("E1", 5.0, 0.5, -0.50, 30.0, ess=90.0))       # D: TCVR > doctors'


def test_pareto_frontier():
    """S7e Part 10.4: A(-0.90, 40), B(-0.95, 60), C(-0.96, 50) -> frontier {A, B}; C is dominated by B."""
    assert list(pareto_frontier([-0.90, -0.95, -0.96], [40, 60, 50])) == [True, True, False]
    assert list(pareto_frontier([-0.90, -0.90], [40, 40])) == [True, True]         # equal points: both kept
    assert list(pareto_frontier([-0.90, np.nan], [40, 60])) == [True, False]
    table = setting_table(_abc_index(), DOCTORS['tcvr_all_visits'], CONFIG).set_index('cql_alpha')
    assert list(table['eligible']) == [True, True, True, False]
    assert list(table['on_frontier']) == [True, True, False, False]                # D is not a candidate
    assert table.loc[0.1, 'mean_phwis'] == pytest.approx(-0.90) and table.loc[0.1, 'sd_phwis'] == pytest.approx(0)


def test_main_rule_and_rule_b():
    """S7e Part 10.5."""
    table = setting_table(_abc_index(), DOCTORS['tcvr_all_visits'], CONFIG)
    assert choose_main(table, 45).iloc[0]['cql_alpha'] == 0.5                     # B
    assert choose_main(table, 0).iloc[0]['cql_alpha'] == 0.1                      # A
    assert choose_main(table, 61).empty
    assert choose_rule_b(table, DOCTORS['mean_patient_return']).iloc[0]['cql_alpha'] == 0.5     # B: highest ESS
    assert choose_rule_b(table, -0.92).iloc[0]['cql_alpha'] == 0.1                # only A is above -0.92


def test_rule_b_two_bars():
    """S7e-A Part 5.5: observed bar -0.9754 -> B; softened bar -0.92 -> A (only A above)."""
    reference_values = copy.deepcopy(DOCTORS)
    reference_values['doctors_softened'][MAIN_KEY]['phwis'] = -0.92
    assert rule_b_bars(reference_values, CONFIG['evaluation']['main_epsilon']) == {"observed": -0.9754,
                                                                                    "softened": -0.92}
    result = select_settings(_abc_index(), reference_values, CONFIG, ess_cutoff=45)
    assert result['rule_b']['observed'].iloc[0]['cql_alpha'] == 0.5                # B
    assert result['rule_b']['softened'].iloc[0]['cql_alpha'] == 0.1                # A
    report = selection_report(result, reference_values, CONFIG, [0.99])
    assert "Rule B, observed bar (-0.9754), reported only: α 0.5, λ₁ 0.5" in report
    assert "Rule B, softened bar (-0.9200), reported only: α 0.1, λ₁ 0.5" in report


def test_cutoff_sweep():
    """S7e Part 10.6: one row per cutoff 0, 5, ..., 60; frontier settings only."""
    table = setting_table(_abc_index(), DOCTORS['tcvr_all_visits'], CONFIG)
    sweep = cutoff_sweep(table, 5)
    assert list(sweep['ess_cutoff']) == list(range(0, 65, 5))
    frontier_alphas = set(table.loc[table['on_frontier'], 'cql_alpha'])
    assert set(sweep['cql_alpha']) <= frontier_alphas
    assert set(sweep.loc[sweep['ess_cutoff'] <= 40, 'cql_alpha']) == {0.1}
    assert set(sweep.loc[sweep['ess_cutoff'] > 40, 'cql_alpha']) == {0.5}


def test_selection_ranks_e1_main_runs_only():
    rows = (_toy_tuning_rows("E1", 1.0, 0.5, -0.80, 14.0)
            + _toy_tuning_rows("E6", 2.0, 0.25, -0.10, 1.0, tier2_variant="run2")          # never ranked
            + _toy_tuning_rows("E1", 0.0, 0.25, -0.05, 1.0, link_variant="S2")              # never ranked
            + _toy_tuning_rows("E3", 0.0, 0.5, -0.05, 1.0, sampler="uniform"))              # never ranked
    result = select_settings(pd.DataFrame(rows), DOCTORS, CONFIG, ess_cutoff=0)
    assert list(result['table']['cql_alpha']) == [1.0] and result['selected'].iloc[0]['cql_alpha'] == 1.0
    assert result['runs_not_finished']['expected'] == 480
    assert len(result['runs_not_finished']['missing']) == 480       # the toy names are not the real run list


def test_phases_write_and_refuse(tmp_path):
    """S7e Part 10.9: the frontier phase writes no selected_settings.csv; the selection phase refuses a null cutoff
    and an unfinished E1."""
    config = copy.deepcopy(CONFIG)
    config['runs_dir'] = str(tmp_path / "runs")
    config['selection']['ess_cutoff'] = None
    index = _abc_index()
    result = write_phase_outputs("frontier", index, DOCTORS, config)
    selection_dir = tmp_path / "runs" / "selection"
    assert not selected_settings_path(config).exists() and 'selected' not in result
    report = (selection_dir / "frontier_report.md").read_text()
    assert (selection_dir / "setting_table.csv").exists() and "Set selection.ess_cutoff" in report
    assert "E1 is not complete" in report and "Pareto frontier" in report
    with pytest.raises(ValueError, match="ess_cutoff is null"):
        write_phase_outputs("select", index, DOCTORS, config)
    config['selection']['ess_cutoff'] = 45
    with pytest.raises(ValueError, match="E1 is not finished"):
        write_phase_outputs("select", index, DOCTORS, config)
    assert not selected_settings_path(config).exists()


def _four_chosen_settings():
    return pd.DataFrame({"discount": [0.0, 0.8, 0.95, 0.99], "cql_alpha": [0.1, 1.0, 5.0, 1.0],
                         "tier1_weight": [0.5, 0.25, 0.25, 0.25]})


def test_run_list_counts_all_experiments():
    selected = _four_chosen_settings()
    run_lists = {experiment: make_run_list(experiment, CONFIG, selected) for experiment in EXPERIMENTS}
    assert {experiment: len(run_list) for experiment, run_list in run_lists.items()} == {
        "E1": 480, "E2": 20, "E3": 20, "E4": 40, "E5": 20, "E6": 40}
    all_names = pd.concat(run_lists.values())['run_name']
    assert len(all_names) == 620 and all_names.is_unique
    for experiment in ("E2", "E3", "E4", "E5", "E6"):
        assert set(run_lists[experiment]['seed']) == {5, 6, 7, 8, 9}
    assert set(run_lists['E3']['sampler']) == {"uniform"}
    assert set(run_lists['E5']['tier1_weight']) == {0.0}
    assert set(run_lists['E6']['tier2_variant']) == {"run2", "run3"}
    for experiment in ("E1", "E2", "E3", "E4", "E5"):
        assert set(run_lists[experiment]['tier2_variant']) == {"main"}
    two_discounts = selected[selected['discount'].isin([0.8, 0.99])]             # a discount with no choice
    assert len(make_run_list("E2", CONFIG, two_discounts)) == 10
    assert set(make_run_list("E4", CONFIG, two_discounts)['discount']) == {0.8, 0.99}


def test_e1_run_names_unchanged():
    run_list = make_run_list("E1", CONFIG)
    for row in run_list.itertuples(index=False):
        expected = (f"E1_g{row.discount:g}_a{row.cql_alpha:g}_l{row.tier1_weight:g}_{row.sampler}_{row.link_variant}"
                    f"_s{row.seed}")
        assert row.run_name == expected and "_t2" not in row.run_name
    assert "E1_g0.99_a1_l0.5_rule_firing_half_main_s0" in set(run_list['run_name'])
    saved_list_path = project_path(CONFIG['runs_dir']) / "run_lists" / "E1.csv"
    if saved_list_path.exists():                                    # the list the E1 runs came from
        assert list(pd.read_csv(saved_list_path)['run_name']) == list(run_list['run_name'])


def test_tier2_variant_name_and_default(tmp_path):
    name = make_run_name("E6", 0.99, 1.0, 0.25, "rule_firing_half", "main", 100, "run2")
    assert name == "E6_g0.99_a1_l0.25_rule_firing_half_main_t2run2_s100" and "_t2run2_s" in name
    assert make_run_name("E2", 0.99, 1.0, 0.25, "rule_firing_half", "main", 100, "main") \
        == "E2_g0.99_a1_l0.25_rule_firing_half_main_s100"
    old_row = {"run_name": "old", "experiment": "E1", "cql_alpha": 1.0, "tier1_weight": 0.5, "discount": 0.99,
               "seed": 0, "sampler": "rule_firing_half", "link_variant": "main"}
    assert normalise_run_settings(old_row)['tier2_variant'] == "main"
    assert normalise_run_settings({**old_row, "tier2_variant": float("nan")})['tier2_variant'] == "main"
    assert normalise_run_settings({**old_row, "tier2_variant": "run3"})['tier2_variant'] == "run3"
    with pytest.raises(ValueError):
        normalise_run_settings({**old_row, "tier2_variant": "run9"})
    pd.DataFrame([old_row]).to_csv(tmp_path / "old_list.csv", index=False)       # a run list written before S7d
    assert read_run_list(tmp_path / "old_list.csv")[0]['tier2_variant'] == "main"


def _toy_transitions():
    """3 visits of 2 patients (stays of 2 and 1 visits), 2 drugs; tier2_main and tier2_run2 differ."""
    return {
        "state": np.zeros((3, 4), dtype=np.float32), "next_state": np.zeros((3, 4), dtype=np.float32),
        "action": np.array([[0, 1], [2, 3], [1, 1]]), "patient_nbr": np.array([7, 7, 9]),
        "visit_index": np.array([0, 1, 0]),
        "tier1": np.array([-5.0, 0.0, 2.0], dtype=np.float32),
        "tier2_main": np.array([1.0, -1.0, 0.5], dtype=np.float32),
        "tier2_run2": np.array([0.2, -0.4, 1.0], dtype=np.float32),
        "done": np.array([0.0, 1.0, 1.0], dtype=np.float32),
        "done_cut_at_link": np.array([0.0, 1.0, 1.0], dtype=np.float32),
        "link_loss_weight": np.ones(3, dtype=np.float32),
    }


def test_training_reward_uses_run_variant():
    data = _toy_transitions()
    settings = {"tier1_weight": 0.25, "link_variant": "main", "tier2_variant": "run2"}
    rewards = training_tensors(data, settings, CONFIG, torch.device("cpu"))['rewards'].numpy()
    np.testing.assert_allclose(rewards, 0.25 * data['tier1'] / 5 + 0.75 * data['tier2_run2'], rtol=1e-6)
    without_variant = {"tier1_weight": 0.25, "link_variant": "main"}             # no tier2_variant: main
    main_rewards = training_tensors(data, without_variant, CONFIG, torch.device("cpu"))['rewards'].numpy()
    np.testing.assert_allclose(main_rewards, 0.25 * data['tier1'] / 5 + 0.75 * data['tier2_main'], rtol=1e-6)
    assert not np.allclose(rewards, main_rewards)
    with pytest.raises(KeyError):
        training_tensors(data, {**settings, "tier2_variant": "run3"}, CONFIG, torch.device("cpu"))

    # the evaluation returns still come from tier2_main, whatever the run was trained on
    assert CONFIG['reward']['tier2_variant'] == "main"
    behaviour = np.full((3, 2, 4), 0.25)
    agent_levels = np.array([[0, 1], [2, 0], [1, 1]])               # patient 7 disagrees once, patient 9 agrees
    estimate = off_policy_estimates(agent_levels, data, behaviour, 0.1, CONFIG)
    other_run2 = {**data, "tier2_run2": data['tier2_run2'] * 3 - 1}
    other_main = {**data, "tier2_main": data['tier2_main'] * 3 - 1}
    assert off_policy_estimates(agent_levels, other_run2, behaviour, 0.1, CONFIG)['wis'] == estimate['wis']
    assert off_policy_estimates(agent_levels, other_main, behaviour, 0.1, CONFIG)['wis'] != estimate['wis']
    main_returns = patient_returns(data['tier2_main'], data['patient_nbr'], data['visit_index'], 1.0)
    log_weights, _ = patient_weights(softened_probabilities(agent_levels, behaviour, 0.1), behaviour,
                                     data['action'], data['patient_nbr'])
    weights = np.exp(ionides_truncation(log_weights)[0])
    assert estimate['wis'] == pytest.approx(weighted_importance_sampling(weights, main_returns))


def test_e4_covers_every_discount():
    e4 = make_run_list("E4", CONFIG, _four_chosen_settings())
    assert set(e4['discount']) == {0.0, 0.8, 0.95, 0.99}
    for _, runs in e4.groupby('discount'):
        assert len(runs) == 10 and set(runs['link_variant']) == {"S2", "S3"}
        assert all(sorted(link_runs['seed']) == [5, 6, 7, 8, 9]
                   for _, link_runs in runs.groupby('link_variant'))
        assert runs['cql_alpha'].nunique() == 1 and runs['tier1_weight'].nunique() == 1
    chosen_alpha = dict(zip(e4['discount'], e4['cql_alpha']))
    assert chosen_alpha == {0.0: 0.1, 0.8: 1.0, 0.95: 5.0, 0.99: 1.0}


def test_outcome_only_and_report():
    doctors_tcvr = DOCTORS['tcvr_all_visits']
    two_usable = ("completed", "completed", "stopped_non_finite", "stopped_non_finite", "stopped_non_finite")
    three_usable = ("completed", "completed", "completed", "stopped_non_finite", "stopped_non_finite")
    rows = (_toy_tuning_rows("E1", 0.1, 0.5, -0.30, doctors_tcvr + 9.0, two_usable)        # best, 2 usable seeds
            + _toy_tuning_rows("E1", 0.5, 0.5, -0.50, doctors_tcvr + 2.0, three_usable)    # best with >= 3 seeds
            + _toy_tuning_rows("E1", 1.0, 0.5, -0.70, doctors_tcvr - 3.0)
            + _toy_tuning_rows("E1", 5.0, 0.5, -0.80, doctors_tcvr - 5.0))
    index = pd.DataFrame(rows)
    index.loc[index['cql_alpha'] == 1.0, 'score_main_phwis'] = [-0.6, -0.7, -0.8, -0.7, -0.7]   # SD 0.0707
    result = select_settings(index, DOCTORS, CONFIG, ess_cutoff=0)
    table = result['table'].set_index('cql_alpha')
    assert table['mean_phwis'].idxmax() == 0.1 and table.loc[0.1, 'seeds_used'] == 2
    assert not table.loc[0.1, 'eligible'] and table.loc[0.1, 'non_finite_seeds'] == 3
    assert table.loc[1.0, 'sd_phwis'] == pytest.approx(np.std([-0.6, -0.7, -0.8, -0.7, -0.7], ddof=1))

    outcome_only, main = result['outcome_only'], result['selected']
    assert len(outcome_only) == 1 and outcome_only.iloc[0]['cql_alpha'] == 0.5              # TCVR above doctors'
    assert len(main) == 1 and main.iloc[0]['cql_alpha'] == 1.0
    assert list(result['too_few_seeds']['cql_alpha']) == [0.1]

    report = selection_report(result, DOCTORS, CONFIG, [0.99])
    assert "## Main rule vs outcome-only choice" in report and "## Effect of α" in report
    assert "Rule B, observed bar (-0.9754), reported only: α 1, λ₁ 0.5" in report and "Cutoff sweep" in report
    assert "group ESS" in report and "Doctors' softened policy" in report
    assert "-0.7000 ± 0.0707" in report and "Elvira et al. 2022" in report
    assert "iqm" not in report.lower() and "CI" not in report


def test_old_runs_index_loads(tmp_path):
    old_index = pd.DataFrame(_toy_tuning_rows("E1", 1.0, 0.5, -0.80, 14.0)).drop(columns="tier2_variant")
    old_index.to_csv(tmp_path / "runs_index.csv", index=False)
    loaded = read_runs_index(tmp_path / "runs_index.csv")
    assert set(loaded['tier2_variant']) == {"main"}
    assert list(loaded.columns)[:9] == ["run_name", "experiment", "cql_alpha", "tier1_weight", "discount", "seed",
                                        "sampler", "link_variant", "tier2_variant"]
    pd.testing.assert_frame_equal(loaded.drop(columns="tier2_variant"), pd.read_csv(tmp_path / "runs_index.csv"))
    result = frontier_phase(old_index, DOCTORS, CONFIG)             # the selection takes the old index as it is
    assert result['table'].iloc[0]['cql_alpha'] == 1.0 and result['table'].iloc[0]['eligible']
    saved_index_path = project_path(CONFIG['runs_dir']) / "runs_index.csv"
    if saved_index_path.exists():
        assert set(read_runs_index(saved_index_path)['tier2_variant']) <= {"main", "run2", "run3"}


def test_best_checkpoint_uses_phwis():
    progress = Progress()
    assert is_improvement(-0.9, progress)                           # first evaluation
    progress.best_main_phwis = -0.9
    assert not is_improvement(-0.95, progress)
    assert is_improvement(-0.85, progress)                          # higher PHWIS wins, whatever the ESS
    assert not is_improvement(float("nan"), progress)


# ---------------------------------------------------------------- behaviour policy files, reference values, resume

def _copy_behaviour_policy(destination):
    source = project_path(CONFIG['behaviour_policy_dir'])
    for name in (META_NAME, probability_file_name("val", "main"), probability_file_name("val", "train_laplace")):
        (destination / name).write_bytes((source / name).read_bytes())
    return {**CONFIG, "behaviour_policy_dir": str(destination)}


@needs_behaviour_policy
def test_behaviour_probabilities_refuse_other_transitions(tmp_path):
    config = _copy_behaviour_policy(tmp_path)
    assert load_behaviour_probabilities("val", config).shape == (6293, 8, 4)
    assert load_behaviour_probabilities("val", config, "train_laplace").shape == (6293, 8, 4)
    meta_path = tmp_path / META_NAME
    meta = json.loads(meta_path.read_text())
    meta['transitions_sha256']['val'] = "0" * 64                     # as if built on another val.npz
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="other transitions"):
        load_behaviour_probabilities("val", config)


@needs_behaviour_policy
def test_main_behaviour_probability_of_doctor_level_is_at_least_one_over_k():
    meta = json.loads((project_path(CONFIG['behaviour_policy_dir']) / META_NAME).read_text())
    validation_data = load_transitions("val", CONFIG['loaded']['transitions'])
    probabilities = load_behaviour_probabilities("val", CONFIG)
    of_doctor_level = np.take_along_axis(probabilities, validation_data['action'].astype(np.int64)[:, :, None],
                                         axis=2)
    assert of_doctor_level.min() >= 1 / meta['chosen_neighbour_count'] - 1e-6


@needs_reference_values
def test_reference_values_refuse_changed_behaviour_policy(tmp_path):
    assert read_reference_values(CONFIG)['doctors_truncated_patients'] == 0
    config = _copy_behaviour_policy(tmp_path)
    assert read_reference_values(config)['doctors_wis'] == pytest.approx(-0.9754, abs=1e-4)
    probabilities = np.load(tmp_path / probability_file_name("val", "main"))
    probabilities[0, 0] = [0.25, 0.25, 0.25, 0.25]
    np.save(tmp_path / probability_file_name("val", "main"), probabilities)
    with pytest.raises(ValueError, match="another behaviour policy"):
        read_reference_values(config)


@needs_reference_values
def test_reference_values_have_phwis_and_doctors_softened():
    values = read_reference_values(CONFIG)
    assert values['doctors_phwis'] == pytest.approx(values['mean_patient_return'])
    assert "doctors_patient_bootstrap_ci" not in values and "clinician_softened" not in values
    main = values['doctors_softened'][MAIN_KEY]
    assert main['group_ess_total'] >= len(values['doctors_patients_by_stay_length'])      # floor of 1 per group
    assert main['ess'] == pytest.approx(main['sum_weights'] ** 2 / main['sum_squared_weights'], rel=1e-9)


def _short_run_config(runs_dir):
    config = copy.deepcopy(CONFIG)
    config['runs_dir'] = str(runs_dir)
    config['training'].update(total_steps=300, log_every_steps=50, console_every_steps=100,
                               evaluate_every_steps=150, checkpoint_every_steps=150, device="cpu")
    return config


@needs_behaviour_policy
def test_resume_reproduces_run(tmp_path):
    run_settings = {"run_name": "resume_test", "experiment": "test", "cql_alpha": 1.0, "tier1_weight": 0.5,
                    "discount": 0.99, "seed": 0, "sampler": "rule_firing_half", "link_variant": "main"}
    uninterrupted_config = _short_run_config(tmp_path / "uninterrupted")
    resumed_config = _short_run_config(tmp_path / "resumed")
    inputs = load_run_inputs(uninterrupted_config)

    full_summary = train_run(run_settings, uninterrupted_config, inputs)
    paused_summary = train_run(run_settings, resumed_config, inputs, stop_after_step=150)
    assert paused_summary['status'] == "paused" and paused_summary['steps_done'] == 150
    resumed_summary = train_run(run_settings, resumed_config, inputs)
    assert full_summary['status'] == resumed_summary['status'] == "completed"
    assert "q_value_bound" not in full_summary and "longest_train_stay" not in full_summary

    full_dir, resumed_dir = tmp_path / "uninterrupted" / "resume_test", tmp_path / "resumed" / "resume_test"
    full_checkpoint = torch.load(full_dir / "checkpoints" / "latest.pt", weights_only=False)
    resumed_checkpoint = torch.load(resumed_dir / "checkpoints" / "latest.pt", weights_only=False)
    for network in ("q_network", "target_network"):
        for name, weights in full_checkpoint[network].items():
            assert torch.equal(weights, resumed_checkpoint[network][name]), f"{network}.{name}"

    full_log = pd.read_csv(full_dir / "train_metrics.csv").drop(columns="seconds_per_step")
    resumed_log = pd.read_csv(resumed_dir / "train_metrics.csv").drop(columns="seconds_per_step")
    assert list(full_log['step']) == [50, 100, 150, 200, 250, 300]
    assert "mean_q_clinician_action" in full_log and "q_margin_insulin" in full_log
    pd.testing.assert_frame_equal(full_log, resumed_log, check_exact=True)
    pd.testing.assert_frame_equal(pd.read_csv(full_dir / "validation_metrics.csv"),
                                  pd.read_csv(resumed_dir / "validation_metrics.csv"), check_exact=True)
    assert full_summary['score_main_phwis'] == resumed_summary['score_main_phwis']
    assert "best_is_eligible" not in full_summary and full_summary['best_main_phwis'] is not None
    assert (tmp_path / "resumed" / "runs_index.csv").exists()


@needs_behaviour_policy
def test_weight_sums_logged_and_no_patient_log_weights(tmp_path):
    """S7e Part 4 and 3.3: sum_weights / sum_squared_weights per epsilon, ESS from them; no .npz file."""
    run_settings = {"run_name": "weights_test", "experiment": "test", "cql_alpha": 1.0, "tier1_weight": 0.5,
                    "discount": 0.99, "seed": 1, "sampler": "uniform", "link_variant": "main"}
    config = _short_run_config(tmp_path / "runs")
    summary = train_run(run_settings, config, load_run_inputs(config))
    run_dir = tmp_path / "runs" / "weights_test"
    assert summary['score_main_group_ess_total'] is not None and len(summary['score_group_ess_total']) == 11
    assert json.loads((run_dir / "run_summary.json").read_text())['score_main_group_ess_total'] \
        == summary['score_main_group_ess_total']
    assert not (run_dir / "patient_log_weights_main_epsilon.npz").exists()
    validation_log = pd.read_csv(run_dir / "validation_metrics.csv")
    assert list(validation_log['step']) == [150, 300]
    for epsilon in CONFIG['evaluation']['epsilon_grid']:
        key = f"eps{epsilon:g}"
        from_sums = validation_log[f"sum_weights_{key}"] ** 2 / validation_log[f"sum_squared_weights_{key}"]
        np.testing.assert_allclose(validation_log[f"ess_{key}"], from_sums, rtol=1e-9)
        assert validation_log[f"group_ess_total_{key}"].notna().all()                 # S7e-A Part 5.4


# ---------------------------------------------------------------- S7f: no early stop

class _NoSampler:
    """Stands in for a sampler in the checkpoint round trip: no random state of its own."""

    def get_state(self):
        return {}

    def set_state(self, state):
        pass


def test_old_checkpoint_with_retired_progress_keys_loads(tmp_path):
    """S7f Part 4.1: a latest.pt written before S7f (patience and bound counters) loads into Progress."""
    agent = build_agent(5, CONFIG, torch.device("cpu"))
    path = tmp_path / "latest.pt"
    save_latest_checkpoint(path, agent, Progress(step=7, best_main_phwis=-0.9, best_step=5), _NoSampler(),
                           MetricWindow())
    checkpoint = torch.load(path, weights_only=False)
    checkpoint['progress'].update(evaluations_without_improvement=15, consecutive_logs_above_bound=2)
    torch.save(checkpoint, path)
    assert set(RETIRED_PROGRESS_KEYS) <= set(checkpoint['progress'])
    progress = load_latest_checkpoint(path, build_agent(5, CONFIG, torch.device("cpu")), _NoSampler(),
                                      MetricWindow(), torch.device("cpu"))
    assert progress == Progress(step=7, best_main_phwis=-0.9, best_step=5)


def test_final_statuses_s7f():
    assert FINAL_STATUSES == ("completed", "stopped_non_finite")


def _networks_equal(first_dir, second_dir):
    first = torch.load(first_dir / "checkpoints" / "latest.pt", weights_only=False)
    second = torch.load(second_dir / "checkpoints" / "latest.pt", weights_only=False)
    for network in ("q_network", "target_network"):
        for name, weights in first[network].items():
            assert torch.equal(weights, second[network][name]), f"{network}.{name}"


@needs_behaviour_policy
@pytest.mark.parametrize("old_status", ["stopped_no_improvement", "diverged"])
def test_early_stopped_run_continues_exactly(tmp_path, old_status):
    """S7f Part 4.2-4.3: a run with a retired early-stop status continues from latest.pt as if never stopped."""
    run_settings = {"run_name": "continue_test", "experiment": "test", "cql_alpha": 1.0, "tier1_weight": 0.5,
                    "discount": 0.99, "seed": 0, "sampler": "rule_firing_half", "link_variant": "main"}
    full_config, stopped_config = _short_run_config(tmp_path / "full"), _short_run_config(tmp_path / "stopped")
    inputs = load_run_inputs(full_config)
    full_summary = train_run(run_settings, full_config, inputs)
    train_run(run_settings, stopped_config, inputs, stop_after_step=150)
    stopped_dir = tmp_path / "stopped" / "continue_test"
    summary = json.loads((stopped_dir / "run_summary.json").read_text())
    summary['status'] = old_status
    (stopped_dir / "run_summary.json").write_text(json.dumps(summary))

    continued_summary = train_run(run_settings, stopped_config, inputs)
    assert continued_summary['status'] == "completed" and continued_summary['steps_done'] == 300
    _networks_equal(tmp_path / "full" / "continue_test", stopped_dir)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "full" / "continue_test" / "validation_metrics.csv"),
                                  pd.read_csv(stopped_dir / "validation_metrics.csv"), check_exact=True)
    assert continued_summary['score_main_phwis'] == full_summary['score_main_phwis']


@needs_behaviour_policy
def test_nan_guard_stops_run(tmp_path, monkeypatch):
    """S7f Part 4.4: a NaN TD loss at step 100 stops the run at the log row of step 100."""
    real_training_step = trainer_module.training_step
    calls = {"count": 0}

    def training_step_with_nan(*arguments, **keyword_arguments):
        metrics = real_training_step(*arguments, **keyword_arguments)
        calls['count'] += 1
        if calls['count'] == 100:
            metrics['td_loss'] = torch.tensor(float("nan"))
        return metrics

    monkeypatch.setattr(trainer_module, "training_step", training_step_with_nan)
    run_settings = {"run_name": "nan_test", "experiment": "test", "cql_alpha": 1.0, "tier1_weight": 0.5,
                    "discount": 0.99, "seed": 0, "sampler": "uniform", "link_variant": "main"}
    config = _short_run_config(tmp_path / "runs")
    summary = train_run(run_settings, config, load_run_inputs(config))
    assert summary['status'] == "stopped_non_finite" and summary['steps_done'] == 100
    assert summary['status_reason'] == "non-finite loss or Q at step 100"
    assert train_run(run_settings, config)['status'] == "stopped_non_finite"            # final: skipped


def _write_train_log(path, steps, values):
    pd.DataFrame({"step": steps, "td_loss": values, "gradient_norm": [2 * value for value in values]}).to_csv(
        path, index=False)


def test_convert_train_log(tmp_path):
    """S7f Part 4.5 and Part 5: weighted means per 1,000-step bucket; idempotent."""
    first = tmp_path / "first.csv"
    _write_train_log(first, list(range(100, 1001, 100)), [float(value) for value in range(1, 11)])
    assert convert_train_log(first, 1000)
    converted = pd.read_csv(first)
    assert list(converted['step']) == [1000]
    assert converted['td_loss'].iloc[0] == pytest.approx(5.5)
    assert converted['gradient_norm'].iloc[0] == pytest.approx(11.0)

    resumed = tmp_path / "resumed.csv"             # 1,000-step rows from 15,000, then a resume at 16,100
    _write_train_log(resumed, [15000, 16000, 16100, 17000], [3.0, 4.0, 1.0, 2.0])
    assert convert_train_log(resumed, 1000)
    converted = pd.read_csv(resumed)
    assert list(converted['step']) == [15000, 16000, 17000]
    assert list(converted['td_loss'][:2]) == [3.0, 4.0]
    assert converted['td_loss'].iloc[2] == pytest.approx((100 * 1 + 900 * 2) / 1000)

    text = resumed.read_text()
    assert not convert_train_log(resumed, 1000) and resumed.read_text() == text

    stopped = tmp_path / "stopped.csv"             # a NaN-guard stop: the last bucket keeps its own step
    _write_train_log(stopped, [100, 200, 300], [1.0, 2.0, 3.0])
    assert convert_train_log(stopped, 1000)
    converted = pd.read_csv(stopped)
    assert list(converted['step']) == [300] and converted['td_loss'].iloc[0] == pytest.approx(2.0)


def test_budget_check_counts_best_in_last_evaluations():
    """S7f Part 4.6 and Part 6: best evaluations at 30, 29 and 10 of 30 -> 2 runs best in the last 2."""
    index = pd.DataFrame(_toy_tuning_rows("E1", 1.0, 0.5, -0.8, 14.0, ("completed",) * 3))
    steps = np.arange(1, 31) * 5000
    shapes = [np.linspace(-1.0, -0.5, 30), np.linspace(-1.0, -0.5, 30), -np.abs(np.arange(1, 31) - 10.0)]
    shapes[1][29] = -0.9                           # best at evaluation 29
    logs = {name: pd.DataFrame({"step": steps, f"phwis_{MAIN_KEY}": phwis})
            for name, phwis in zip(index['run_name'], shapes)}
    check = budget_check_table(index, CONFIG, logs).set_index('run_name')
    assert list(check['best_evaluation']) == [30, 29, 10]
    assert int(check['best_in_last'].sum()) == 2
    assert list(check['improving']) == [True, True, False]
    lines = "\n".join(budget_check_lines(check.reset_index(), CONFIG))
    assert "## Training length (150,000 steps)" in lines
    assert "Best in the last 2 evaluations: 2 of 3 (66.7%)" in lines and "the decision is the student's" in lines


STOP_RULE_NAMES = ("q_value_bound", "patience_evaluations", "divergence_consecutive_logs", "longest_train_stay",
                   "diverged")


def test_no_stop_rule_leftovers():
    """S7f Part 4.7: the removed stop rules appear only in the retired-key lists and S7f migration notes."""
    pattern = re.compile("|".join(STOP_RULE_NAMES))
    for folder, suffix in (("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")):
        for path in project_path(folder).rglob(suffix):
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if pattern.search(line) and not any(allowed in line for allowed in ("RETIRED_", "S7f")):
                    raise AssertionError(f"{path}:{number}: {line.strip()}")


REMOVED_NAMES = ("interquartile_mean", "bootstrap_interval", "patient_bootstrap_", "doctor_copying",
                 "PatientLogWeightsLog", "read_patient_log_weights", "PATIENT_LOG_WEIGHTS_KEY",
                 "per_horizon_wis_of_rows", "percentile_interval", "TUNING_ALPHA_GRIDS", "cql_alpha_extension",
                 "OUTCOME_ONLY_MINIMUM_SEEDS")


NAMBIAR_QUOTATION_PARTS = ("between the SoC and the RL agents", "softening to the SoC policy",
                           "softening to the SoC")


def test_soc_only_inside_the_nambiar_quotation():
    """S7e-A Part 5.6: "SoC" appears in src/ and scripts/ only inside Nambiar et al.'s quotation."""
    for folder in ("src", "scripts"):
        for path in project_path(folder).rglob("*.py"):
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                remainder = line
                for part in NAMBIAR_QUOTATION_PARTS:
                    remainder = remainder.replace(part, "")
                assert "SoC" not in remainder, f"{path}:{number}: {line.strip()}"
                assert "clinician_softened" not in line, f"{path}:{number}"


def test_no_module_uses_a_removed_name():
    """S7e Part 10.11."""
    pattern = re.compile("|".join(re.escape(name) for name in REMOVED_NAMES))
    for folder in ("src", "scripts"):
        for path in project_path(folder).rglob("*.py"):
            found = pattern.findall(path.read_text())
            assert not found, f"{path}: {found}"
