"""
Tests for src/rewards (Spec S5, rules S5c, scoring S5c-A).

One hand-made cohort per rule, rule scoring and sharing, check_rewards failures, Tier-2 scaling.
"""

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.action_space import ACTION_COLS
from src.rewards import build_rewards, check_rewards, summarise_rewards
from src.rewards import tier1
from src.rewards.build import rule_config
from src.rewards.tier2 import compute_tier2

ROOT = Path(__file__).resolve().parent.parent
DRUGS = [col.removeprefix("action_") for col in ACTION_COLS]
R17_DRUGS = ["insulin", "glimepiride", "glyburide", "glipizide", "repaglinide"]
YOUNG_BANDS = ["[20-30)", "[30-40)", "[40-50)", "[50-60)"]
OLDER_BANDS = ["[60-70)", "[70-80)", "[80-90)", "[90-100)"]
BOTH_OPTIONS = pytest.mark.parametrize("comp", [False, True], ids=["option2", "option1"])


@pytest.fixture(scope="module")
def reward_cfg():
    return yaml.safe_load((ROOT / "configs" / "reward.yaml").read_text())


@pytest.fixture(scope="module")
def preprocess_cfg():
    return yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())


@pytest.fixture(scope="module")
def cfg(reward_cfg, preprocess_cfg):
    return rule_config(reward_cfg, preprocess_cfg)


def with_tier1(cfg, **overrides):
    """Deep copy of cfg with cfg['tier1'] keys overridden."""
    out = copy.deepcopy(cfg)
    out['tier1'].update(overrides)
    return out


def pick(value, comp):
    """value, or value[comp] if it is a (Option 2, Option 1) tuple."""
    return value[int(comp)] if isinstance(value, tuple) else value


def make_cohort(*rows):
    """
    One visit per row: aged [70-80) (older, D38), not a first visit, no drug
    at t-1 or t, labs not measured, no change, no HF/RCS diagnosis, no flag,
    readmitted 'NO'. Each row dict overrides these defaults.
    """
    base = {'age': "[70-80)", 'diag_1': "401", 'diag_2': "250.02", 'diag_3': "V58", 'A1Cresult': "None",
            'max_glu_serum': "None", 'change': "No", 'readmitted': "NO", 'is_first_visit': 0,
            'missing_data_flag': 0, 'regimen_change_flag': 0,
            **{f"action_{d}": "No" for d in DRUGS}, **{f"prev_action_{d}": "No" for d in DRUGS}}
    return pd.DataFrame([{'encounter_id': i + 1, 'patient_nbr': 100 + i, **base, **row}
                         for i, row in enumerate(rows)])


def raw(cfg, comp, rule, *rows):
    """Raw scores (before rule scoring, D27, and sharing, D28) of one rule; {column: [scores]}."""
    out = tier1.raw_scores(make_cohort(*rows), with_tier1(cfg, compliance_reward=comp))
    return {col: out[col].tolist() for col in out if col.startswith(f"{rule}__")}


# --- Tier-1 rules (raw scores; c = the compliance +1, 0 under Option 2) --------

@BOTH_OPTIONS
def test_r07_prescriptive_on_high(cfg, comp):
    out = raw(cfg, comp, "R07",
              {'A1Cresult': ">8", 'action_insulin': "Up"},
              {'A1Cresult': ">7", 'action_insulin': "Steady"},
              {'max_glu_serum': ">300", 'action_insulin': "No"},
              {'action_insulin': "Up"},                                     # both labs None (D18)
              {'A1Cresult': ">8", 'max_glu_serum': "Norm", 'action_insulin': "Up"})   # CONFLICT
    assert out == {'R07__insulin': [1, 1, -1, 0, 0]}                        # same under both options


@BOTH_OPTIONS
def test_r17_up_violates_down_and_steady_score_zero(cfg, comp):
    c = int(comp)
    out = raw(cfg, comp, "R17",
              {'A1Cresult': "Norm", 'action_insulin': "Up"},                # V, others No
              {'A1Cresult': "Norm", 'action_glipizide': "Down"},            # Down 0 (D32), others No
              {'A1Cresult': "Norm", 'action_insulin': "Steady"},
              {'A1Cresult': "Norm"},                                        # all No
              {'max_glu_serum': "Norm", 'action_glyburide': "Up"},          # A1C None, glucose Norm
              {'A1Cresult': "Norm", 'max_glu_serum': ">200"})               # CONFLICT
    assert out['R17__insulin'] == [-1, c, 0, c, c, 0]                       # raw: no precedence
    assert out['R17__glipizide'] == [c, 0, c, c, c, 0]
    assert out['R17__glyburide'] == [c, c, c, c, -1, 0]
    for d in ["glimepiride", "repaglinide"]:
        assert out[f"R17__{d}"] == [c, c, c, c, c, 0]


@BOTH_OPTIONS
def test_r11_metformin_with_rcs(cfg, comp):
    out = raw(cfg, comp, "R11",
              {'diag_1': "584", 'action_metformin': "Steady"},             # RenalFailure
              {'diag_2': "491"},                                           # COPD, metformin No
              {'diag_3': "38", 'action_metformin': "Down"},                # Septicaemia
              {'action_metformin': "Up"})                                  # no RCS code
    assert out == {'R11__metformin': [-1, int(comp), -1, 0]}


@BOTH_OPTIONS
def test_r12_tzd_at_first_visit(cfg, comp):
    c = int(comp)
    out = raw(cfg, comp, "R12",
              {'is_first_visit': 1, 'action_rosiglitazone': "Steady"},      # pio No: raw C
              {'is_first_visit': 1},
              {'action_rosiglitazone': "Up"})                               # not a first visit
    assert out == {'R12__rosiglitazone': [-1, c, 0], 'R12__pioglitazone': [c, c, 0]}


@BOTH_OPTIONS
def test_r13_metformin_in_heart_failure(cfg, comp):
    out = raw(cfg, comp, "R13",
              {'diag_1': "428", 'action_metformin': "Down"},
              {'diag_2': "428.31"},
              {'action_metformin': "Steady"})                               # no HF
    assert out == {'R13__metformin': [-1, int(comp), 0]}


@BOTH_OPTIONS
def test_r14_tzd_in_heart_failure(cfg, comp):
    c = int(comp)
    out = raw(cfg, comp, "R14",
              {'diag_1': "428", 'action_pioglitazone': "Up"},               # rosi No: raw C
              {'diag_3': "428"},
              {'action_rosiglitazone': "Steady"})
    assert out == {'R14__rosiglitazone': [c, c, 0], 'R14__pioglitazone': [-1, c, 0]}


@BOTH_OPTIONS
def test_r15_mixed_insulin_with_tzd(cfg, comp):
    out = raw(cfg, comp, "R15",
              {'action_rosiglitazone': "Steady", 'action_insulin': "Up"},
              {'action_rosiglitazone': "Steady", 'action_insulin': "Down"},  # F, both options (D33)
              {'action_pioglitazone': "Up"},                                 # insulin No: C
              {'action_rosiglitazone': "Steady", 'action_insulin': "Steady"},
              {'action_insulin': "Down"})                                    # no TZD
    assert out == {'R15__insulin': [-1, 1, int(comp), 0, 0]}


@BOTH_OPTIONS
def test_r07_and_r15_add_on_insulin(cfg, comp):
    df = make_cohort({'A1Cresult': ">8", 'action_rosiglitazone': "Steady", 'action_insulin': "Down"})
    out = tier1.compute_tier1(df, with_tier1(cfg, compliance_reward=comp)).iloc[0]
    assert (out['R07'], out['R15'], out['tier1__insulin']) == (1, 1, 2)    # D31


# --- rule scoring and sharing, additivity, config -----------------------------

R17_NO = {f"action_{d}": "No" for d in R17_DRUGS}
SCORING_CASES = [   # (id, visit, rule, {drug: share} or (Option 2, Option 1), total or (Option 2, Option 1))
    ("R12 one TZD", {'is_first_visit': 1, 'action_rosiglitazone': "Steady"},
     "R12", {'rosiglitazone': -1, 'pioglitazone': 0}, -1),
    ("R12 both TZDs",
     {'is_first_visit': 1, 'action_rosiglitazone': "Steady", 'action_pioglitazone': "Steady"},
     "R12", {'rosiglitazone': -0.5, 'pioglitazone': -0.5}, -1),
    ("R12 both No", {'is_first_visit': 1},
     "R12", ({'rosiglitazone': 0, 'pioglitazone': 0}, {'rosiglitazone': 0.5, 'pioglitazone': 0.5}), (0, 1)),
    ("R14 pio Up", {'diag_1': "428", 'action_pioglitazone': "Up"},
     "R14", {'pioglitazone': -1, 'rosiglitazone': 0}, -1),
    ("R17 older glipizide Up", {'A1Cresult': "Norm", 'age': "[60-70)", 'action_glipizide': "Up"},
     "R17", {d: -1 if d == "glipizide" else 0 for d in R17_DRUGS}, -1),
    ("R17 young glipizide Up", {'A1Cresult': "Norm", 'age': "[50-60)", 'action_glipizide': "Up"},
     "R17", {d: 0 for d in R17_DRUGS}, 0),                                  # D38
    ("R17 insulin Steady", {'A1Cresult': "Norm", 'action_insulin': "Steady"},
     "R17", ({d: 0 for d in R17_DRUGS}, {d: 0 if d == "insulin" else 0.25 for d in R17_DRUGS}), (0, 1)),
    ("R17 two Up", {'A1Cresult': "Norm", 'action_insulin': "Up", 'action_glyburide': "Up"},
     "R17", {d: -0.5 if d in ("insulin", "glyburide") else 0 for d in R17_DRUGS}, -1),
    ("R07 insulin Down", {'A1Cresult': ">8", 'action_insulin': "Down"},
     "R07", {'insulin': 1}, 1),
    ("R15 insulin Down", {'action_rosiglitazone': "Steady", 'action_insulin': "Down"},
     "R15", {'insulin': 1}, 1),
]


@BOTH_OPTIONS
@pytest.mark.parametrize("visit, rule, shares, total", [c[1:] for c in SCORING_CASES],
                         ids=[c[0] for c in SCORING_CASES])
def test_rule_scoring_and_sharing(cfg, comp, visit, rule, shares, total):
    """D27: each rule scores once per visit; D28: shared among the drugs that caused it."""
    df = make_cohort({**R17_NO, **visit})
    out = tier1.compute_tier1(df, with_tier1(cfg, compliance_reward=comp)).iloc[0]
    assert {d: out[f"{rule}__{d}"] for d in pick(shares, comp)} == pytest.approx(pick(shares, comp))
    assert out[rule] == pick(total, comp)


@BOTH_OPTIONS
def test_rule_scoring_combined_visit(cfg, comp):
    """HIGH, HF, insulin, metformin and pioglitazone Steady, rosiglitazone No, not a first visit."""
    df = make_cohort({'A1Cresult': ">8", 'diag_1': "428", 'action_insulin': "Steady",
                      'action_metformin': "Steady", 'action_pioglitazone': "Steady"})
    out = tier1.compute_tier1(df, with_tier1(cfg, compliance_reward=comp)).iloc[0]
    expected = {'R07__insulin': 1, 'R13__metformin': -1, 'R14__pioglitazone': -1,
                'R14__rosiglitazone': 0, 'R15': 0, 'tier1': -1, 'tier1__insulin': 1,
                'tier1__metformin': -1, 'tier1__pioglitazone': -1}
    assert {k: out[k] for k in expected} == expected


@BOTH_OPTIONS
@pytest.mark.parametrize("age", YOUNG_BANDS + OLDER_BANDS)
def test_r17_older_adults_only(cfg, comp, age):
    """D38: R17 scores only visits aged [60-70) or older, under both options."""
    c = with_tier1(cfg, compliance_reward=comp)
    df = make_cohort({'A1Cresult': "Norm", 'action_insulin': "Up", 'age': age})
    out = tier1.compute_tier1(df, c).iloc[0]
    older = age in OLDER_BANDS
    assert out['R17__insulin'] == (-1 if older else 0)
    assert all(out[f"R17__{d}"] == 0 for d in R17_DRUGS[1:])
    assert tier1.rule_state_conditions(df, c)['R17'][0] == older
    conflict = make_cohort({'A1Cresult': "Norm", 'max_glu_serum': ">300", 'age': age})
    assert tier1.lab_source(df, c)['R17'][0] == ("A1C only" if older else "")
    assert tier1.lab_source(conflict, c)['R17'][0] == ("CONFLICT" if older else "")


@BOTH_OPTIONS
def test_compute_tier1_is_additive_by_drug_and_rule(cfg, comp):
    # HF, first visit, A1C Norm, aged [70-80): R13 -1 (metformin), R12 and R14 -1
    # (rosiglitazone, the only violator), R17 -1 and R15 -1 (insulin Up with a TZD given)
    df = make_cohort({'diag_1': "428", 'is_first_visit': 1, 'A1Cresult': "Norm",
                      'action_metformin': "Steady", 'action_rosiglitazone': "Up", 'action_insulin': "Up"})
    out = tier1.compute_tier1(df, with_tier1(cfg, compliance_reward=comp))
    assert (out.dtypes == "float32").all()
    row = out.iloc[0].astype("float64")
    assert row['tier1'] == pytest.approx(row[[f"tier1__{d}" for d in DRUGS]].sum())
    assert row['tier1'] == pytest.approx(row[list(cfg['tier1']['rules'])].sum())
    assert row['tier1'] == -5
    assert row['tier1__insulin'] == -2
    assert row['tier1__rosiglitazone'] == -2
    assert row['tier1__metformin'] == -1
    assert row['tier1__pioglitazone'] == 0                                  # precedence in Option 1


def test_disabled_rule_scores_zero(cfg):
    df = make_cohort({'action_insulin': "Up", 'A1Cresult': ">8"})
    out = tier1.compute_tier1(df, with_tier1(cfg, enabled=["R11"]))
    assert out.loc[0, 'R07__insulin'] == 0 and out.loc[0, 'tier1'] == 0
    assert "R07" in out.columns


@pytest.mark.parametrize("overrides, match", [
    ({'scoring': "per_drug"}, "tier1.scoring"),
    ({'weighting': "per_rule"}, "replaced by tier1.scoring"),
    ({'ages_patch': ["[60-65)"]}, "ages.older_adult: unknown age bands"),
    ({'ages_patch': []}, "ages.older_adult"),
    ({'compliance_reward': "yes"}, "compliance_reward must be a bool"),
    ({'enabled': ["R99"]}, "not in tier1.rules"),
    ({'rules_patch': {'R15': ["insulin", "glipizide"]}}, "R15 must be exactly"),
    ({'rules_patch': {'R12': ["rosiglitazone", "metformin"]}}, "R12: drugs not thiazolidinediones"),
    ({'rules_patch': {'R14': ["glipizide"]}}, "R14: drugs not thiazolidinediones"),
    ({'rules_patch': {'R07': ["acarbose"]}}, "not in kept_medications"),
])
def test_compute_tier1_rejects_bad_config(cfg, overrides, match):
    overrides = dict(overrides)
    patch = overrides.pop('rules_patch', {})
    ages = overrides.pop('ages_patch', None)
    bad = with_tier1(cfg, **overrides)
    bad['tier1']['rules'].update(patch)
    if ages is not None:
        bad['ages'] = {'older_adult': ages}
    with pytest.raises(ValueError, match=match):
        tier1.compute_tier1(make_cohort({}), bad)


def test_compute_tier1_missing_column_and_unmeasured_lab(cfg):
    df = make_cohort({})
    with pytest.raises(KeyError, match="max_glu_serum"):
        tier1.compute_tier1(df.drop(columns="max_glu_serum"), cfg)
    with pytest.raises(KeyError, match="age"):
        tier1.compute_tier1(df.drop(columns="age"), cfg)
    with pytest.raises(ValueError, match="D18"):
        tier1._lab(df, 'A1Cresult', ["None"])


def test_rule_signs(cfg):
    for comp, proscriptive in [(False, {-1, 0}), (True, {-1, 0, 1})]:
        c = with_tier1(cfg, compliance_reward=comp)
        assert tier1.rule_signs("R07", c) == tier1.rule_signs("R15", c) == {-1, 0, 1}
        assert all(tier1.rule_signs(r, c) == proscriptive for r in ["R11", "R12", "R13", "R14", "R17"])


# --- lab states and rule_state_conditions -------------------------------------

@pytest.mark.parametrize("labs, high, controlled, conflict", [
    ({'A1Cresult': ">8"}, True, False, False),
    ({'A1Cresult': ">7"}, True, False, False),                              # D29 default
    ({'max_glu_serum': ">200"}, True, False, False),
    ({'A1Cresult': "Norm"}, False, True, False),
    ({'max_glu_serum': "Norm"}, False, True, False),                        # A1C None, glucose Norm
    ({'A1Cresult': ">7", 'max_glu_serum': "Norm"}, False, False, True),
    ({'A1Cresult': "Norm", 'max_glu_serum': ">300"}, False, False, True),
    ({'A1Cresult': ">8", 'max_glu_serum': ">300"}, True, False, False),    # agree
    ({}, False, False, False),                                              # unmeasured (D18)
])
def test_lab_states(cfg, labs, high, controlled, conflict):
    h, c, x = tier1._lab_states(make_cohort(labs), cfg)
    assert (h[0], c[0], x[0]) == (high, controlled, conflict)


def test_rule_state_conditions_columns(cfg):
    out = tier1.rule_state_conditions(make_cohort(
        {'A1Cresult': ">8"}, {'A1Cresult': "Norm"}, {'diag_1': "584"}, {'is_first_visit': 1},
        {'diag_2': "428"}, {'action_pioglitazone': "Down"}, {}), cfg)
    assert list(out.columns) == ["R07", "R17", "R11", "R12", "R13", "R14", "R15"]
    assert out.to_numpy().astype(int).tolist() == [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
    ]


@BOTH_OPTIONS
def test_rule_state_conditions_contain_every_firing(cfg, comp):
    """A rule is non-zero only on its eligible visits, for any action."""
    c = with_tier1(cfg, compliance_reward=comp)
    df = make_cohort({'diag_1': "428", 'is_first_visit': 1, 'A1Cresult': "Norm",
                      'action_metformin': "Steady", 'action_rosiglitazone': "Up", 'action_insulin': "Up"},
                     {'A1Cresult': ">8", 'action_pioglitazone': "Steady", 'action_insulin': "Down"},
                     {'diag_1': "585", 'max_glu_serum': "Norm"},
                     {'A1Cresult': ">8", 'max_glu_serum': "Norm", 'action_insulin': "Up"},
                     {'A1Cresult': "Norm", 'action_insulin': "Up", 'age': "[40-50)"},      # young (D38)
                     {})
    scores = tier1.compute_tier1(df, c)
    eligible = tier1.rule_state_conditions(df, c)
    for rule in eligible.columns:
        fired = scores.filter(regex=f"^{rule}__").ne(0).any(axis=1)
        assert fired.any() or rule not in ("R07", "R12", "R13", "R14", "R15", "R17"), rule
        assert not (fired & ~eligible[rule]).any(), rule


def test_lab_source(cfg):
    out = tier1.lab_source(make_cohort(
        {'A1Cresult': ">8"}, {'max_glu_serum': ">300"}, {'A1Cresult': ">7", 'max_glu_serum': ">200"},
        {'A1Cresult': "Norm"}, {'max_glu_serum': "Norm"}, {'A1Cresult': "Norm", 'max_glu_serum': "Norm"},
        {'A1Cresult': ">8", 'max_glu_serum': "Norm"}, {},
        {'A1Cresult': ">8", 'max_glu_serum': "Norm", 'age': "[50-60)"}), cfg)          # young CONFLICT
    assert out['R07'].tolist() == ["A1C only", "glucose only", "both agree", "", "", "", "CONFLICT", "",
                                   "CONFLICT"]
    assert out['R17'].tolist() == ["", "", "", "A1C only", "glucose only", "both agree", "CONFLICT", "",
                                   ""]


# --- check_rewards ------------------------------------------------------------

ROWS = [
    {'readmitted': "NO"},                                                     # 0: nothing eligible
    {'readmitted': ">30", 'A1Cresult': "Norm", 'action_insulin': "Down"},     # 1: CONTROLLED, no Up
    {'readmitted': "<30", 'A1Cresult': "Norm", 'action_insulin': "Up"},       # 2: CONTROLLED, insulin Up
    {'readmitted': ">30", 'is_first_visit': 1},                              # 3: first visit
    {'readmitted': "NO", 'action_rosiglitazone': "Steady",
     'action_insulin': "Steady"},                                            # 4: TZD given, insulin Steady
    {'readmitted': "NO", 'A1Cresult': ">8", 'max_glu_serum': "Norm"},       # 5: CONFLICT
    {'readmitted': "NO", 'A1Cresult': "Norm", 'age': "[50-60)"},            # 6: CONTROLLED, young (D38)
]


def _built(reward_cfg, preprocess_cfg, comp):
    rcfg = copy.deepcopy(reward_cfg)
    rcfg['tier1']['compliance_reward'] = comp
    cohort = make_cohort(*ROWS)
    rewards = build_rewards(cohort, rcfg, preprocess_cfg)
    check_rewards(rewards, cohort, rcfg, preprocess_cfg)                     # baseline passes
    return rewards, cohort, rcfg


@pytest.fixture
def built(reward_cfg, preprocess_cfg):
    """A valid Option 2 reward table."""
    return _built(reward_cfg, preprocess_cfg, False)


@pytest.fixture
def built_option1(reward_cfg, preprocess_cfg):
    """A valid Option 1 reward table."""
    return _built(reward_cfg, preprocess_cfg, True)


def _set(rewards, row, rule, drug, value):
    """Set <rule>__<drug> and keep the rule, drug and tier1 totals consistent (check 4)."""
    delta = value - float(rewards.loc[row, f"{rule}__{drug}"])
    for col in (f"{rule}__{drug}", rule, f"tier1__{drug}", "tier1"):
        rewards.loc[row, col] += delta


def _fails(built, preprocess_cfg, match):
    rewards, cohort, rcfg = built
    with pytest.raises(ValueError, match=match):
        check_rewards(rewards, cohort, rcfg, preprocess_cfg)


def test_check_3_value_not_a_share(built, preprocess_cfg):
    _set(built[0], 2, "R17", "insulin", -0.7)                                # not 0 or -1/j
    _set(built[0], 2, "R17", "glipizide", -0.3)                              # total stays -1
    _fails(built, preprocess_cfg, "check 3: R17__insulin has values outside")


def test_check_4_tier1_not_the_sum(built, preprocess_cfg):
    built[0].loc[0, 'tier1'] += 1
    _fails(built, preprocess_cfg, "check 4: tier1 !=")


def test_check_5_rule_total_not_integer(built_option1, preprocess_cfg):
    rewards = built_option1[0]
    assert rewards.loc[3, 'R12__rosiglitazone'] == pytest.approx(0.5)        # both No: +0.5 each
    _set(rewards, 3, "R12", "rosiglitazone", 0.0)                            # R12 total 0.5
    _fails(built_option1, preprocess_cfg, "check 5: R12 is not in")


def test_check_6_penalty_precedence(built_option1, preprocess_cfg):
    rewards = built_option1[0]
    assert rewards.loc[2, 'R17__insulin'] == -1
    _set(rewards, 2, "R17", "glipizide", 1.0)                                # undo precedence
    _fails(built_option1, preprocess_cfg, "check 6: R17 has a drug < 0 and another > 0")


def test_check_6b_unequal_shares(built, preprocess_cfg):
    rewards = built[0]
    for drug, value in [("insulin", -0.5), ("glipizide", -0.25), ("glyburide", -0.25)]:
        _set(rewards, 2, "R17", drug, value)                                 # each a 1/j share, sum -1
    _fails(built, preprocess_cfg, "check 6b: R17 has unequal negative shares on 1 visits")


@pytest.mark.parametrize("row, rule, drug, value", [
    (0, "R11", "metformin", -1.0),            # no RCS
    (0, "R12", "rosiglitazone", -1.0),        # not a first visit
    (0, "R15", "insulin", -1.0),              # no TZD
    (5, "R07", "insulin", -1.0),              # CONFLICT
    (5, "R17", "insulin", -1.0),              # CONFLICT
    (6, "R17", "insulin", -1.0),              # CONTROLLED, aged [50-60) (D38)
])
def test_check_7_rule_outside_scope(built, preprocess_cfg, row, rule, drug, value):
    _set(built[0], row, rule, drug, value)
    _fails(built, preprocess_cfg, f"check 7: {rule} is non-zero on 1 visits")


def test_check_8_r07_and_r17_insulin_together(built, preprocess_cfg):
    _set(built[0], 2, "R07", "insulin", 1.0)
    _fails(built, preprocess_cfg, "check 8: R07 and R17__insulin")


@pytest.mark.parametrize("row, rule, drug, value, match", [
    (0, "R11", "metformin", 1.0, "check 9: R11 > 0"),
    (3, "R12", "pioglitazone", 1.0, "check 9: R12 > 0"),
    (4, "R15", "insulin", 1.0, "check 9: R15 > 0 on 1 visits where insulin is not Down"),
])
def test_check_9_positive_under_option2(built, preprocess_cfg, row, rule, drug, value, match):
    _set(built[0], row, rule, drug, value)
    _fails(built, preprocess_cfg, match)


def test_check_9_positive_allowed_under_option1(built_option1, preprocess_cfg):
    rewards, cohort, rcfg = built_option1
    assert rewards['R11'].eq(0).all() and rewards.loc[3, 'R12'] == pytest.approx(1.0)
    check_rewards(rewards, cohort, rcfg, preprocess_cfg)


def test_check_9b_r17_penalty_without_up(built, preprocess_cfg):
    _set(built[0], 1, "R17", "insulin", -1.0)                                # insulin Down (D32)
    _fails(built, preprocess_cfg, "check 9b: R17 < 0 on 1 visits")


def test_check_10_tier2_range_and_scale(built, preprocess_cfg):
    rewards, cohort, rcfg = built
    halved = rewards.assign(tier2_main=rewards['tier2_main'] * 0.5)
    with pytest.raises(ValueError, match="max \\|value\\|"):
        check_rewards(halved, cohort, rcfg, preprocess_cfg)
    rewards.loc[0, 'tier2_run2'] = 1.5
    _fails(built, preprocess_cfg, "outside \\[-1, 1\\]")


def test_summary_names_settings_and_scopes(built, preprocess_cfg):
    rewards, cohort, rcfg = built
    text = summarise_rewards(rewards, cohort, {'train': {100, 101, 102}, 'val': {103}, 'test': {104, 105}},
                             rcfg, preprocess_cfg)
    for part in ["`compliance_reward: false`", "`scoring: per_rule`", "`a1c_high: ['>7', '>8']`",
                 "`ages.older_adult: [60-70) … [90-100)`",
                 "### cohort", "### train", "### val", "### test", "R07 × R15", "R17: CONFLICT"]:
        assert part in text, part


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
