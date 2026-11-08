"""
Tests for src/transitions (Spec S6 v2).

A hand-made 3-patient split (3 + 1 + 2 visits, 3 state columns) and a matching mini
rewards table with float Tier-1 values: transition layout, link flags, action decoding,
the Tier-1 stratum, the reward-build guards (D35) and check_transitions failures.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.action_space import ACTION_COLS
from src.transitions import (
    build_transitions,
    check_transitions,
    load_rewards,
    load_split,
    load_transitions,
    save_meta,
    save_transitions,
    split_summary,
)
from src.transitions.builder import sha256_file

ROOT = Path(__file__).resolve().parent.parent
DRUGS = [col.removeprefix("action_") for col in ACTION_COLS]
RULES = ["R07", "R11", "R12", "R13", "R14", "R15", "R17"]
STATE = ["s0", "s1", "s2"]
LEVELS = ["No", "Down", "Steady", "Up"]
SPLIT = "mini"

# Visits in chronological order: patient 101 has 3, patient 102 has 1, patient 103 has 2.
PATIENTS = [101, 101, 101, 102, 103, 103]
ENCOUNTERS = [10, 20, 30, 15, 25, 35]
# Float Tier-1 per visit, as {rule: total} and {drug: share}; shares sum to the total.
TIER1 = [
    ({}, {}),                                                    # 0
    ({"R07": 0.5}, {"insulin": 0.5}),                            # 0.5
    ({"R17": -1.0}, {"insulin": -0.5, "glipizide": -0.5}),       # -1
    ({}, {}),                                                    # 0
    ({"R11": 1e-7}, {"metformin": 1e-7}),                        # below fires_tol
    ({"R12": -1.0}, {"rosiglitazone": -0.5, "pioglitazone": -0.5}),  # -1
]
TIER2_MAIN = [0.5, -0.5, -1.0, 0.5, 0.5, -1.0]


@pytest.fixture(scope="module")
def preprocess_cfg():
    return yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())


def make_split() -> pd.DataFrame:
    """Split rows (shuffled, so the builder must sort), one flagged visit: encounter 20."""
    rows = []
    for i, (pat, enc) in enumerate(zip(PATIENTS, ENCOUNTERS)):
        row = {"encounter_id": enc, "patient_nbr": pat,
               **{c: float(10 * i + j) for j, c in enumerate(STATE)},
               "missing_data_flag": 0, "regimen_change_flag": int(enc == 20)}
        # action label of drug j at visit i: LEVELS[(i + j) % 4]
        row.update({col: LEVELS[(i + j) % 4] for j, col in enumerate(ACTION_COLS)})
        rows.append(row)
    return pd.DataFrame(rows).iloc[[3, 0, 5, 2, 4, 1]].reset_index(drop=True)


def make_rewards() -> pd.DataFrame:
    rows = []
    for pat, enc, (rules, shares), t2 in zip(PATIENTS, ENCOUNTERS, TIER1, TIER2_MAIN):
        row = {"encounter_id": enc, "patient_nbr": pat}
        row.update({r: rules.get(r, 0.0) for r in RULES})
        row.update({f"tier1__{d}": shares.get(d, 0.0) for d in DRUGS})
        row["tier1"] = sum(rules.values())
        row["tier2_main"] = t2
        rows.append(row)
    return pd.DataFrame(rows)


def write_inputs(tmp_path: Path, split: pd.DataFrame, rewards: pd.DataFrame, compliance=False) -> None:
    """Write the mini split, rewards.csv, rewards_meta.json and feature_columns.json under tmp_path."""
    (tmp_path / SPLIT).mkdir(exist_ok=True)
    split.to_csv(tmp_path / SPLIT / f"{SPLIT}.csv", index=False)
    rdir = tmp_path / "rewards"
    rdir.mkdir(exist_ok=True)
    rewards.to_csv(rdir / "rewards.csv", index=False)
    meta = {"tier1": {"compliance_reward": compliance}, "rewards_sha256": sha256_file(rdir / "rewards.csv")}
    (rdir / "rewards_meta.json").write_text(json.dumps(meta))
    (tmp_path / "feature_columns.json").write_text(
        json.dumps({"state_columns": STATE, "action_columns": ACTION_COLS}))


@pytest.fixture
def cfg(tmp_path, preprocess_cfg):
    write_inputs(tmp_path, make_split(), make_rewards())
    return {
        "splits_dir": str(tmp_path),
        "feature_columns": str(tmp_path / "feature_columns.json"),
        "rewards_dir": str(tmp_path / "rewards"),
        "output_dir": str(tmp_path / "transitions"),
        "splits": [SPLIT],
        "tier2_variants": ["main"],
        "rules": RULES,
        "link_flags": ["missing_data_flag", "regimen_change_flag"],
        "s2_weight": 0.5,
        "fires_tol": 1e-6,
        "sum_tol": 1e-5,
        "dtype_state": "float32",
        "preprocess": preprocess_cfg,
    }


@pytest.fixture
def feature_cols(cfg):
    return json.loads(Path(cfg['feature_columns']).read_text())


@pytest.fixture
def df(cfg):
    rewards, _ = load_rewards(cfg)
    return load_split(SPLIT, rewards, cfg)


@pytest.fixture
def data(df, feature_cols, cfg):
    return build_transitions(df, feature_cols, cfg)


# ---------------------------------------------------------------- layout

def test_layout(data):
    assert data['encounter_id'].tolist() == ENCOUNTERS
    assert data['patient_nbr'].tolist() == PATIENTS
    assert data['episode_id'].tolist() == [0, 0, 0, 1, 2, 2]
    assert data['t'].tolist() == [0, 1, 2, 0, 0, 1]
    assert data['done'].tolist() == [0, 0, 1, 1, 0, 1]
    assert data['state'].shape == data['next_state'].shape == (6, 3)
    for key, dtype in [("encounter_id", np.int64), ("episode_id", np.int32), ("t", np.int16),
                       ("state", np.float32), ("action", np.int8), ("done", np.uint8),
                       ("tier1_per_rule", np.float32), ("tier1_fires", np.uint8)]:
        assert data[key].dtype == dtype, key


def test_next_state_and_terminal_rows(data):
    state, nxt = data['state'], data['next_state']
    np.testing.assert_array_equal(nxt[[0, 1, 4]], state[[1, 2, 5]])
    np.testing.assert_array_equal(nxt[[2, 3, 5]], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(state[0], [0.0, 1.0, 2.0])     # visit 10 = first hand-made row


def test_flagged_visit_marks_the_visit_before(data):
    # encounter 20 (row 1) is flagged -> encounter 10 (row 0) has an unreliable link
    assert data['link_flag_next'].tolist() == [1, 0, 0, 0, 0, 0]
    assert data['weight_s2'].tolist() == [0.5, 1, 1, 1, 1, 1]
    assert data['done_s3'].tolist() == [1, 0, 1, 1, 0, 1]


def test_link_flag_never_crosses_patients(tmp_path, cfg, feature_cols):
    split = make_split()
    split['regimen_change_flag'] = 0
    split.loc[split['encounter_id'] == 25, 'missing_data_flag'] = 1    # first visit of patient 103
    write_inputs(tmp_path, split, make_rewards())
    rewards, _ = load_rewards(cfg)
    df = load_split(SPLIT, rewards, cfg)
    data = build_transitions(df, feature_cols, cfg)
    assert data['link_flag_next'].sum() == 0          # row before it is patient 102's terminal visit
    check_transitions(data, df, cfg)


def test_action_decoding(data, df):
    expected = [[(i + j) % 4 for j in range(8)] for i in range(6)]
    assert data['action'].tolist() == expected
    decoded = np.asarray(LEVELS, dtype=object)[data['action']]
    np.testing.assert_array_equal(decoded, df[ACTION_COLS].to_numpy(dtype=object))


def test_rewards_and_tier1_fires(data):
    np.testing.assert_allclose(data['tier1'], [0, 0.5, -1, 0, 1e-7, -1], atol=1e-9)
    assert data['tier1_fires'].tolist() == [0, 1, 1, 0, 0, 1]
    assert data['tier1_per_rule'][1, RULES.index("R07")] == 0.5
    assert data['tier1_per_drug'][2, DRUGS.index("glipizide")] == -0.5
    np.testing.assert_allclose(data['tier2_main'], TIER2_MAIN)


def test_checks_pass_and_summary(data, df, cfg):
    check_transitions(data, df, cfg)
    s = split_summary(data)
    assert (s['n'], s['patients'], s['terminal'], s['bootstrapped']) == (6, 3, 3, 3)
    assert (s['link_flag_next'], s['tier1_fires']) == (1, 3)


# ---------------------------------------------------------------- guards

def test_load_rewards_requires_meta(cfg):
    (Path(cfg['rewards_dir']) / "rewards_meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="rewards_meta.json"):
        load_rewards(cfg)


def test_load_rewards_refuses_stale_hash(cfg):
    path = Path(cfg['rewards_dir']) / "rewards.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Stale reward build"):
        load_rewards(cfg)


def test_load_rewards_refuses_option1(tmp_path, cfg):
    write_inputs(tmp_path, make_split(), make_rewards(), compliance=True)
    with pytest.raises(ValueError, match="Option 2 rewards only"):
        load_rewards(cfg)


def test_load_split_guards(cfg):
    rewards, _ = load_rewards(cfg)
    with pytest.raises(ValueError, match="no reward row"):
        load_split(SPLIT, rewards[rewards['encounter_id'] != 30], cfg)
    with pytest.raises(ValueError, match="row count"):
        load_split(SPLIT, pd.concat([rewards, rewards.iloc[[0]]]), cfg)
    wrong = rewards.assign(patient_nbr=rewards['patient_nbr'].where(rewards['encounter_id'] != 30, 999))
    with pytest.raises(ValueError, match="patient_nbr differs"):
        load_split(SPLIT, wrong, cfg)


@pytest.mark.parametrize("corrupt, match", [
    (lambda d, f, c: d.drop(columns="s1"), "State columns missing"),
    (lambda d, f, c: d.assign(s1=d['s1'].where(d.index != 2)), "with NaN"),
    (lambda d, f, c: d.assign(s1="x"), "Non-numeric"),
    (lambda d, f, c: d.assign(action_insulin="Maybe"), "outside status_levels"),
    (lambda d, f, c: (f.__setitem__('action_columns', ACTION_COLS[::-1]), d)[1], "Action columns disagree"),
    (lambda d, f, c: d.drop(columns="R15"), "do not match the rule columns"),
    (lambda d, f, c: (c.__setitem__('tier2_variants', ["main", "run2"]), d)[1], "tier2_run2"),
])
def test_build_transitions_raises(df, feature_cols, cfg, corrupt, match):
    f, c = copy.deepcopy(feature_cols), copy.deepcopy(cfg)
    bad = corrupt(df.copy(), f, c)
    with pytest.raises(ValueError, match=match):
        build_transitions(bad, f, c)


@pytest.mark.parametrize("number, corrupt", [
    (3, lambda d: d['next_state'].__setitem__((0, 1), 99.0)),
    (5, lambda d: d['action'].__setitem__((1, 0), (d['action'][1, 0] + 1) % 4)),
    (5, lambda d: d['action'].__setitem__((1, 0), 7)),
    (6, lambda d: d['tier1_per_drug'].__setitem__((1, 1), 0.6)),
    (6, lambda d: d['tier1_per_rule'].__setitem__((2, 6), -0.5)),
    (10, lambda d: d['tier1_fires'].__setitem__(0, 1)),
    (10, lambda d: d['tier1_fires'].__setitem__(1, 0)),
])
def test_check_transitions_detects_corruption(data, df, cfg, number, corrupt):
    bad = {k: v.copy() for k, v in data.items()}
    corrupt(bad)
    with pytest.raises(AssertionError, match=f"check {number}:"):
        check_transitions(bad, df, cfg)


def test_save_and_load_transitions_refuse_stale_inputs(data, feature_cols, cfg):
    save_transitions(data, SPLIT, cfg)
    save_meta({SPLIT: split_summary(data)}, feature_cols, {"tier1": {"compliance_reward": False}}, cfg)
    loaded = load_transitions(SPLIT, cfg)
    assert set(loaded) == set(data)
    for key in data:
        np.testing.assert_array_equal(loaded[key], data[key])

    path = Path(cfg['rewards_dir']) / "rewards.csv"
    path.write_bytes(path.read_bytes().replace(b"0.5", b"0.6", 1))
    with pytest.raises(ValueError, match="Stale transitions"):
        load_transitions(SPLIT, cfg)
