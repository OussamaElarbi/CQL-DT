"""
Tests for src/training (Spec S7 Part 11, S7a Part 9, S7c Part 6).

Small hand-made arrays (2-3 patients, 2 drugs where possible) for the
networks, losses, the kNN behaviour policy, the samplers, the importance
weights and the selection; the real val rows for TCVR and the real
transitions for the resume test (skipped when the data or the behaviour
policy are not built).
"""

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.rewards.tier1 import rule_state_conditions
from src.training import load_train_config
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
    PATIENT_LOG_WEIGHTS_KEY,
    agreement_by_drug,
    effective_sample_size,
    estimates_from_log_weights,
    fully_concordant_patients,
    greedy_levels,
    ionides_truncation,
    load_validation_cohort,
    patient_bootstrap_indices,
    patient_returns,
    patient_weights,
    per_horizon_wis,
    per_horizon_wis_of_rows,
    percentile_interval,
    read_reference_values,
    reference_values_path,
    softened_probabilities,
    stay_lengths,
    tcvr,
    weighted_importance_sampling,
)
from src.training.losses import cql_penalty_per_drug, q_of_doctor_action, td_loss, td_target, training_reward
from src.training.networks import FactoredQNetwork
from src.training.run_logging import read_patient_log_weights
from src.training.run_plan import (
    bootstrap_interval,
    interquartile_mean,
    make_run_list,
    patient_bootstrap_phwis,
    select_settings,
)
from src.training.sampler import (
    StratifiedRuleFiringSampler,
    UniformSampler,
    admission_type_labels,
    largest_remainder_slots,
    make_sampler,
    readmission_labels,
)
from src.training.trainer import Progress, is_improvement, load_run_inputs, q_value_bound, train_run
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


def test_q_value_bound_from_longest_stay():
    assert q_value_bound(0.99, 23) == pytest.approx(20.6386, abs=1e-4)
    assert q_value_bound(0.0, 23) == pytest.approx(1.0)
    assert q_value_bound(0.8, 23) == pytest.approx(4.9705, abs=1e-4)
    assert q_value_bound(0.95, 23) == pytest.approx(13.85, abs=1e-2)
    assert q_value_bound(1.0, 23) == pytest.approx(23.0)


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
    assert np.allclose(np.exp(estimates[PATIENT_LOG_WEIGHTS_KEY]), [1.0, 2.0, 3.0, 53.0])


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
    assert per_horizon_wis_of_rows(log_weights[None, :], returns, lengths) == pytest.approx([-0.5])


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
    assert per_horizon_wis_of_rows(np.stack([log_weights, log_weights - 50.0]), returns, lengths) == pytest.approx(
        [base, base])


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


def test_patient_bootstrap_ci():
    generator = np.random.default_rng(5)
    patients = 40
    returns = generator.normal(-1.0, 0.5, size=patients)
    lengths = np.repeat([1, 2, 3, 9], [20, 12, 7, 1])              # one patient has a 9-visit stay
    log_weights_per_seed = [generator.normal(0.0, 0.3, size=(3, patients)) for _ in range(5)]
    resamples = patient_bootstrap_indices(patients, 200, 0)
    assert np.array_equal(resamples, patient_bootstrap_indices(patients, 200, 0))
    assert (resamples == 39).any(axis=1).mean() < 1.0            # some resamples miss the 9-visit group
    iqms = patient_bootstrap_phwis(log_weights_per_seed, returns, lengths, resamples)
    assert iqms.shape == (200,) and np.isfinite(iqms).all()
    low, high = percentile_interval(iqms)
    point = patient_bootstrap_phwis(log_weights_per_seed, returns, lengths, np.arange(patients)[None, :])[0]
    assert low <= point <= high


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

def test_iqm_and_bootstrap():
    values = [-0.62, -0.58, 0.10, -0.60, -0.61]
    iqm = interquartile_mean(values)
    assert iqm == pytest.approx((-0.61 - 0.60 - 0.58) / 3)
    lower, upper = bootstrap_interval(values, 2000, 0)
    assert lower <= iqm <= upper


def _toy_index(doctors_tcvr):
    rows = []
    settings = {                                                    # (alpha, lambda): (phwis, group ess 2, tcvr)
        (1.0, 0.5): (-0.50, 400.0, doctors_tcvr + 2.0),             # best PHWIS, but more violations than doctors
        (0.5, 0.5): (-0.70, 1.5, doctors_tcvr - 3.0),               # tiny group ESS: still eligible (no ESS rule)
        (5.0, 0.25): (-0.80, 500.0, doctors_tcvr - 5.0),
    }
    epsilons = CONFIG['evaluation']['epsilon_grid']
    for (cql_alpha, tier1_weight), (phwis, group_ess, violation_rate) in settings.items():
        for seed in range(5):
            rows.append({"run_name": f"E1_a{cql_alpha}_l{tier1_weight}_s{seed}", "experiment": "E1",
                         "cql_alpha": cql_alpha, "tier1_weight": tier1_weight, "discount": 0.99, "seed": seed,
                         "sampler": "rule_firing_half", "link_variant": "main", "status": "completed",
                         "score_main_phwis": phwis + 0.01 * seed, "score_main_wis": phwis - 1.0,
                         "score_main_ess": 30.0, "score_group_ess_2_visits": group_ess,
                         "score_group_ess_3_visits": group_ess / 10, "score_tcvr_all_visits": violation_rate,
                         **{f"score_phwis_eps{epsilon:g}": phwis for epsilon in epsilons},
                         **{f"score_wis_eps{epsilon:g}": phwis - 1.0 for epsilon in epsilons}})
    return pd.DataFrame(rows)


def test_selection_without_ess_condition():
    doctors_tcvr = 16.57
    selection = select_settings(_toy_index(doctors_tcvr), doctors_tcvr, CONFIG)
    table = selection['table'].set_index(['cql_alpha', 'tier1_weight'])
    assert not table.loc[(1.0, 0.5), 'eligible']                   # TCVR above the doctors': excluded
    assert table.loc[(1.0, 0.5), 'iqm_main_phwis'] == table['iqm_main_phwis'].max()
    assert table.loc[(0.5, 0.5), 'eligible'] and table.loc[(0.5, 0.5), 'iqm_group_ess_2_visits'] == 1.5
    assert {"ci_seeds_low", "ci_seeds_high", "iqm_main_wis", "iqm_group_ess_3_visits"} <= set(table.columns)
    chosen = selection['selected']
    assert len(chosen) == 1
    assert (chosen.iloc[0]['cql_alpha'], chosen.iloc[0]['tier1_weight']) == (0.5, 0.5)


def test_selection_none_eligible():
    toy_index = _toy_index(16.57)                                   # toy TCVRs from 11.57% to 18.57%
    assert select_settings(toy_index, 1.0, CONFIG)['selected'].empty


def test_run_list_counts():
    run_list = make_run_list("E1", CONFIG)
    assert len(run_list) == 300 and run_list['run_name'].is_unique
    assert "E1_g0.99_a1_l0.5_rule_firing_half_main_s0" in set(run_list['run_name'])
    selected = pd.DataFrame({"discount": [0.8, 0.99], "cql_alpha": [0.5, 1.0], "tier1_weight": [0.25, 0.5],
                             "iqm_main_wis": [-0.9, -0.7]})
    assert len(make_run_list("E2", CONFIG, selected)) == 10
    e4 = make_run_list("E4", CONFIG, selected)
    assert len(e4) == 10 and set(e4['discount']) == {0.99} and set(e4['link_variant']) == {"S2", "S3"}
    assert set(make_run_list("E5", CONFIG, selected)['tier1_weight']) == {0.0}
    assert set(make_run_list("E3", CONFIG, selected)['sampler']) == {"uniform"}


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
def test_reference_values_have_phwis():
    values = read_reference_values(CONFIG)
    assert values['doctors_phwis'] == pytest.approx(values['mean_patient_return'])
    assert values['doctors_patient_bootstrap_ci']['low'] < values['doctors_phwis'] < \
        values['doctors_patient_bootstrap_ci']['high']
    for variant in ("main", "train_laplace"):
        block = values['doctor_copying_policy'][variant]
        for epsilon in CONFIG['evaluation']['epsilon_grid']:
            assert {"phwis", "wis", "ess", "truncated_patients", "group_ess_2_visits", "group_ess_3_visits",
                    "phwis_groups"} == set(block[f"eps{epsilon:g}"])
        assert {"fully_concordant_patients", "agreement_all_drugs", "tcvr_all_visits"} <= set(block)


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
    assert inputs.longest_train_stay == 23

    full_summary = train_run(run_settings, uninterrupted_config, inputs)
    paused_summary = train_run(run_settings, resumed_config, inputs, stop_after_step=150)
    assert paused_summary['status'] == "paused" and paused_summary['steps_done'] == 150
    resumed_summary = train_run(run_settings, resumed_config, inputs)
    assert full_summary['status'] == resumed_summary['status'] == "completed"
    assert full_summary['q_value_bound'] == pytest.approx(q_value_bound(0.99, 23))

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
def test_patient_log_weights_saved_and_resumed(tmp_path):
    run_settings = {"run_name": "weights_test", "experiment": "test", "cql_alpha": 1.0, "tier1_weight": 0.5,
                    "discount": 0.99, "seed": 1, "sampler": "uniform", "link_variant": "main"}
    config = _short_run_config(tmp_path / "runs")
    inputs = load_run_inputs(config)
    train_run(run_settings, config, inputs, stop_after_step=150)
    run_dir = tmp_path / "runs" / "weights_test"
    steps, log_weights = read_patient_log_weights(run_dir)
    assert list(steps) == [150] and log_weights.shape == (1, 2279)
    train_run(run_settings, config, inputs)
    steps, log_weights = read_patient_log_weights(run_dir)
    assert list(steps) == [150, 300] and log_weights.shape == (2, 2279) and np.isfinite(log_weights).all()
    validation_log = pd.read_csv(run_dir / "validation_metrics.csv")
    assert PATIENT_LOG_WEIGHTS_KEY not in validation_log.columns and list(validation_log['step']) == [150, 300]
