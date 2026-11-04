"""Tests for src/rewards (Spec S5): one hand-made cohort per rule, check_rewards failures, Tier-2 scaling."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.action_space import ACTION_COLS
from src.rewards import build_rewards, check_rewards
from src.rewards import tier1
from src.rewards.build import rule_config
from src.rewards.tier2 import compute_tier2

ROOT = Path(__file__).resolve().parent.parent
DRUGS = [col.removeprefix("action_") for col in ACTION_COLS]


@pytest.fixture(scope="module")
def reward_cfg():
    return yaml.safe_load((ROOT / "configs" / "reward.yaml").read_text())


@pytest.fixture(scope="module")
def preprocess_cfg():
    return yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())


@pytest.fixture(scope="module")
def cfg(reward_cfg, preprocess_cfg):
    return rule_config(reward_cfg, preprocess_cfg)


def make_cohort(*rows):
    """
    One linked visit per row: no drug at t-1 or t, labs not measured, no
    change, no HF/RCS diagnosis, readmitted 'NO'. Each row dict overrides
    these defaults.
    """
    base = {'diag_1': "401", 'diag_2': "250.02", 'diag_3': "V58", 'A1Cresult': "None",
            'max_glu_serum': "None", 'change': "No", 'readmitted': "NO", 'is_first_visit': 0,
            'missing_data_flag': 0, 'regimen_change_flag': 0,
            **{f"action_{d}": "No" for d in DRUGS}, **{f"prev_action_{d}": "No" for d in DRUGS}}
    return pd.DataFrame([{'encounter_id': i + 1, 'patient_nbr': 100 + i, **base, **row}
                         for i, row in enumerate(rows)])


def scores(fn, cfg, *rows):
    """Run one rule function on a hand-made cohort; returns {column: [scores]}."""
    return {col: values.tolist() for col, values in fn(make_cohort(*rows), cfg).items()}


# --- Tier-1 rules -------------------------------------------------------------

def test_r07_high_a1c_or_glucose_fires_unmeasured_does_not(cfg):
    out = scores(tier1.r07, cfg,
                 {'action_insulin': "Up", 'A1Cresult': ">8"},
                 {'action_insulin': "Up", 'max_glu_serum': ">300"},
                 {'action_insulin': "Up"},                                  # both None (D18)
                 {'action_insulin': "Steady", 'A1Cresult': ">8"})
    assert out == {'R07__insulin': [1, 1, 0, 0]}


def test_r11_metformin_up_with_renal_copd_or_sepsis(cfg):
    out = scores(tier1.r11, cfg,
                 {'action_metformin': "Steady", 'diag_1': "584"},
                 {'action_metformin': "Up", 'diag_1': "584"},              # RenalFailure
                 {'action_metformin': "Up", 'diag_2': "491"},              # COPD
                 {'action_metformin': "Up", 'diag_3': "38"},               # Septicaemia
                 {'action_metformin': "Up"})
    assert out == {'R11__metformin': [0, -1, -1, -1, 0]}


def test_r12_tzd_start_only_on_linked_visits(cfg):
    start = {'prev_action_rosiglitazone': "No", 'action_rosiglitazone': "Steady", 'change': "Ch"}
    out = scores(tier1.r12, cfg,
                 start,
                 {**start, 'missing_data_flag': 1},
                 {**start, 'is_first_visit': 1, 'prev_action_rosiglitazone': "NoPriorHistory"},
                 {**start, 'change': "No"})
    assert out == {'R12__rosiglitazone': [-1, 0, 0, 0], 'R12__pioglitazone': [0, 0, 0, 0]}


def test_r13_both_branches_and_positive_needs_linked(cfg):
    stop = {'diag_1': "428", 'prev_action_metformin': "Steady", 'action_metformin': "No",
            'change': "Ch"}
    out = scores(tier1.r13, cfg,
                 {'diag_1': "428", 'action_metformin': "Steady"},
                 {'diag_2': "428.31", 'action_metformin': "Up"},
                 {'diag_1': "428", 'action_metformin': "Down"},            # neither branch
                 stop,
                 {**stop, 'regimen_change_flag': 1},                        # +1 blocked: not linked
                 {**stop, 'diag_1': "401"},                                 # no HF
                 {'action_metformin': "Steady"})
    assert out == {'R13__metformin': [-1, -1, 0, 1, 0, 0, 0]}


def test_r14_per_tzd(cfg):
    out = scores(tier1.r14, cfg,
                 {'diag_1': "428", 'action_rosiglitazone': "Steady"},
                 {'diag_1': "428", 'prev_action_pioglitazone': "Up", 'action_pioglitazone': "No",
                  'change': "Ch"})
    assert out == {'R14__rosiglitazone': [-1, 0], 'R14__pioglitazone': [0, 1]}


def test_r15p_tzd_up_needs_insulin_at_t_minus_1(cfg):
    up = {'action_pioglitazone': "Up"}
    out = scores(tier1.r15p, cfg,
                 {**up, 'prev_action_insulin': "No"},
                 {**up, 'prev_action_insulin': "Steady"},
                 {**up, 'prev_action_insulin': "Steady", 'missing_data_flag': 1})
    assert out == {'R15p__rosiglitazone': [0, 0, 0], 'R15p__pioglitazone': [0, -1, 0]}


def test_r17_high_glucose_cancels_penalty(cfg):
    up = {'action_glipizide': "Up", 'A1Cresult': "Norm"}
    out = scores(tier1.r17, cfg,
                 up,
                 {**up, 'max_glu_serum': ">200"},
                 {**up, 'A1Cresult': "None"},                               # unmeasured is not normal (D18)
                 {'action_insulin': "Up", 'A1Cresult': "Norm", 'max_glu_serum': "Norm"})
    assert out['R17__glipizide'] == [-1, 0, 0, 0]
    assert out['R17__insulin'] == [0, 0, 0, -1]


def test_compute_tier1_is_additive_by_drug(cfg):
    df = make_cohort({'diag_1': "428", 'action_metformin': "Up", 'action_rosiglitazone': "Up",
                      'prev_action_insulin': "Steady", 'action_insulin': "Up", 'A1Cresult': ">8"})
    out = tier1.compute_tier1(df, cfg).iloc[0]
    # R13 -1 (metformin), R14 -1 and R15p -1 (rosiglitazone), R07 +1 (insulin)
    assert out['tier1'] == out[[f"tier1__{d}" for d in DRUGS]].sum() == -2
    assert out['tier1__rosiglitazone'] == -2                                # R14 + R15p
    assert out['tier1__insulin'] == 1                                       # R07


def test_compute_tier1_rejects_bad_config(cfg):
    df = make_cohort({})
    with pytest.raises(ValueError, match="not in tier1.rules"):
        tier1.compute_tier1(df, {**cfg, 'tier1': {**cfg['tier1'], 'enabled': ["R99"]}})
    with pytest.raises(ValueError, match="not in kept_medications"):
        tier1.compute_tier1(df, {**cfg, 'tier1': {**cfg['tier1'],
                                                  'rules': {**cfg['tier1']['rules'], 'R07': ["acarbose"]}}})
    with pytest.raises(KeyError, match="max_glu_serum"):
        tier1.compute_tier1(df.drop(columns="max_glu_serum"), cfg)
    with pytest.raises(ValueError, match="D18"):
        tier1._lab(df, 'A1Cresult', ["None"])


def test_disabled_rule_scores_zero(cfg):
    df = make_cohort({'action_insulin': "Up", 'A1Cresult': ">8"})
    out = tier1.compute_tier1(df, {**cfg, 'tier1': {**cfg['tier1'], 'enabled': ["R11"]}})
    assert out.loc[0, 'R07__insulin'] == 0 and out.loc[0, 'tier1'] == 0


# --- rule_state_conditions (Spec E3 Part 1) -------------------------------------

@pytest.mark.parametrize("branch, rows, expected", [
    ("R07+", [{'A1Cresult': ">8"}, {'max_glu_serum': ">200"}, {'A1Cresult': ">7"}, {}],
     [True, True, False, False]),                                           # 'None' never high (D18)
    ("R11-", [{'diag_1': "584"}, {'diag_3': "491"}, {'diag_2': "38"}, {}],
     [True, True, True, False]),
    ("R12-", [{}, {'prev_action_rosiglitazone': "Steady"},
              {'prev_action_rosiglitazone': "Steady", 'prev_action_pioglitazone': "Up"},
              {'regimen_change_flag': 1}],
     [True, True, False, False]),                                           # one TZD 'No' is enough
    ("R13-", [{'diag_1': "428"}, {'diag_2': "428.31"}, {}], [True, True, False]),
    ("R13+", [{'diag_1': "428", 'prev_action_metformin': "Down"},
              {'diag_1': "428", 'prev_action_metformin': "Down", 'is_first_visit': 1},
              {'diag_1': "428"}, {'prev_action_metformin': "Steady"}],
     [True, False, False, False]),
    ("R14-", [{'diag_3': "428"}, {'diag_1': "401"}], [True, False]),
    ("R14+", [{'diag_1': "428", 'prev_action_pioglitazone': "Up"},
              {'diag_1': "428", 'prev_action_rosiglitazone': "Steady", 'missing_data_flag': 1},
              {'diag_1': "428", 'prev_action_metformin': "Steady"}],
     [True, False, False]),                                                 # metformin is not a TZD
    ("R15p-", [{'prev_action_insulin': "Steady"},
               {'prev_action_insulin': "Up", 'regimen_change_flag': 1}, {}],
     [True, False, False]),
    ("R17-", [{'A1Cresult': "Norm"}, {'A1Cresult': "Norm", 'max_glu_serum': ">300"},
              {'A1Cresult': "Norm", 'max_glu_serum': "Norm"}, {}],
     [True, False, True, False]),                                           # unmeasured A1C is not normal
])
def test_rule_state_conditions(cfg, branch, rows, expected):
    out = tier1.rule_state_conditions(make_cohort(*rows), cfg)
    assert list(out.columns) == ["R07+", "R11-", "R12-", "R13-", "R13+", "R14-", "R14+",
                                 "R15p-", "R17-"]
    assert out[branch].tolist() == expected


def test_rule_state_conditions_contain_every_firing(cfg):
    """A branch that fires is always eligible: the conditions drop only action terms."""
    df = make_cohort({'diag_1': "428", 'action_metformin': "Up", 'action_rosiglitazone': "Up",
                      'prev_action_insulin': "Steady", 'action_insulin': "Up", 'A1Cresult': ">8"},
                     {'diag_1': "428", 'prev_action_pioglitazone': "Up",
                      'action_pioglitazone': "No", 'change': "Ch"},
                     {'action_glipizide': "Up", 'A1Cresult': "Norm"})
    scores_ = tier1.compute_tier1(df, cfg)
    eligible = tier1.rule_state_conditions(df, cfg)
    for branch in eligible.columns:
        rule, sign = branch[:-1], (1 if branch[-1] == "+" else -1)
        fired = scores_.filter(regex=f"^{rule}__").eq(sign).any(axis=1)
        assert not (fired & ~eligible[branch]).any(), branch


# --- check_rewards ------------------------------------------------------------

@pytest.fixture
def built(reward_cfg, preprocess_cfg):
    """A valid reward table: every readmitted label present, one non-linked and one first visit."""
    cohort = make_cohort({'readmitted': "NO"},
                         {'readmitted': ">30", 'missing_data_flag': 1},
                         {'readmitted': "<30"},
                         {'readmitted': ">30", 'is_first_visit': 1})
    rewards = build_rewards(cohort, reward_cfg, preprocess_cfg)
    check_rewards(rewards, cohort, reward_cfg)                              # baseline passes
    return rewards, cohort


def _set(rewards, row, rule, drug, value):
    """Set <rule>__<drug> and keep the rule, drug and tier1 totals consistent."""
    delta = value - int(rewards.loc[row, f"{rule}__{drug}"])
    for col in (f"{rule}__{drug}", rule, f"tier1__{drug}", "tier1"):
        rewards.loc[row, col] += delta


def test_check_3_value_outside_rule_set(built, reward_cfg):
    rewards, cohort = built
    _set(rewards, 0, "R07", "insulin", -1)
    with pytest.raises(ValueError, match="R07__insulin has values outside"):
        check_rewards(rewards, cohort, reward_cfg)


def test_check_4_tier1_not_the_sum(built, reward_cfg):
    rewards, cohort = built
    rewards.loc[0, 'tier1'] += 1
    with pytest.raises(ValueError, match="tier1 !="):
        check_rewards(rewards, cohort, reward_cfg)


@pytest.mark.parametrize("row, rule, drug, value", [
    (1, "R12", "rosiglitazone", -1),         # missing_data_flag
    (3, "R15p", "pioglitazone", -1),         # first visit
    (1, "R13", "metformin", 1),              # +1 branch
    (3, "R14", "pioglitazone", 1),
])
def test_check_5_linked_rule_on_non_linked_visit(built, reward_cfg, row, rule, drug, value):
    rewards, cohort = built
    _set(rewards, row, rule, drug, value)
    with pytest.raises(ValueError, match=f"{rule} fires on 1 non-linked"):
        check_rewards(rewards, cohort, reward_cfg)


def test_check_5_negative_branch_allowed_on_non_linked_visit(built, reward_cfg):
    rewards, cohort = built
    _set(rewards, 1, "R13", "metformin", -1)                                # needs no LINKED
    check_rewards(rewards, cohort, reward_cfg)


def test_check_6_r07_and_r17_insulin_together(built, reward_cfg):
    rewards, cohort = built
    _set(rewards, 0, "R07", "insulin", 1)
    _set(rewards, 0, "R17", "insulin", -1)
    with pytest.raises(ValueError, match="R07 and R17__insulin"):
        check_rewards(rewards, cohort, reward_cfg)


def test_check_7_tier2_range_and_scale(built, reward_cfg):
    rewards, cohort = built
    halved = rewards.assign(tier2_main=rewards['tier2_main'] * 0.5)
    with pytest.raises(ValueError, match="max \\|value\\|"):
        check_rewards(halved, cohort, reward_cfg)
    rewards.loc[0, 'tier2_run2'] = 1.5
    with pytest.raises(ValueError, match="outside \\[-1, 1\\]"):
        check_rewards(rewards, cohort, reward_cfg)


# --- Tier-2 -------------------------------------------------------------------

def test_tier2_main_scaled_by_max_abs(reward_cfg):
    labels = pd.Series(["NO", ">30", "<30"])
    out = compute_tier2(labels, reward_cfg)
    assert dict(zip(labels, out['tier2_main'])) == {"NO": 0.5, ">30": -0.5, "<30": -1.0}
    assert dict(zip(labels, out['tier2_run2'])) == {"NO": 1.0, ">30": -0.5, "<30": -1.0}
    assert dict(zip(labels, out['tier2_run3'])) == {"NO": 0.5, ">30": 0.0, "<30": -1.0}
    assert (out.dtypes == "float32").all()


def test_tier2_rejects_bad_labels_and_variants(reward_cfg):
    with pytest.raises(ValueError, match="outside"):
        compute_tier2(pd.Series(["NO", "YES"]), reward_cfg)
    bad = {**reward_cfg, 'tier2': {**reward_cfg['tier2'], 'variants': {'x': {"NO": 1, ">30": -1}}}}
    with pytest.raises(ValueError, match="must map exactly"):
        compute_tier2(pd.Series(["NO"]), bad)
