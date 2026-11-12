"""
Tests for src/transitions (Spec S6 v2, Spec P7).

A hand-made 3-patient split (3 + 1 + 2 visits, 3 state columns) and a matching mini
rewards table with float Tier-1 values: transition layout, link flags, action decoding,
the Tier-1 stratum, the reward-build guards (D35), check_transitions failures, paths from
the project root (D39), the Tier-2 scale record (D40), the .npz hashes (D41) and the
preview table.
"""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.action_space import ACTION_COLS
from src.transitions import (
    PROJECT_ROOT,
    build_transitions,
    builder,
    check_transitions,
    load_rewards,
    load_split,
    load_transitions,
    project_path,
    save_meta,
    save_transitions,
    split_summary,
)
from src.transitions.builder import sha256_file

ROOT = Path(__file__).resolve().parent.parent
DRUGS = [action_column.removeprefix("action_") for action_column in ACTION_COLS]
RULES = ["R07", "R11", "R12", "R13", "R14", "R15", "R17"]
STATE = ["s0", "s1", "s2"]
LEVELS = ["No", "Down", "Steady", "Up"]
SPLIT = "train"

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


def load_script(script_name: str):
    """Import scripts/<script_name>.py by file path (scripts/ is not an installed package)."""
    spec = importlib.util.spec_from_file_location(script_name, ROOT / "scripts" / f"{script_name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def preprocess_cfg():
    return yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())


def make_split() -> pd.DataFrame:
    """Split rows (shuffled, so the builder must sort), one flagged visit: encounter 20."""
    rows = []
    for row_position, (patient, encounter) in enumerate(zip(PATIENTS, ENCOUNTERS)):
        row = {"encounter_id": encounter, "patient_nbr": patient,
               **{column: float(10 * row_position + column_position)
                  for column_position, column in enumerate(STATE)},
               "missing_data_flag": 0, "regimen_change_flag": int(encounter == 20)}
        # action label of drug j at visit i: LEVELS[(i + j) % 4]
        row.update({action_column: LEVELS[(row_position + drug_position) % 4]
                    for drug_position, action_column in enumerate(ACTION_COLS)})
        rows.append(row)
    return pd.DataFrame(rows).iloc[[3, 0, 5, 2, 4, 1]].reset_index(drop=True)


def make_rewards() -> pd.DataFrame:
    rows = []
    for patient, encounter, (rule_totals, drug_shares), tier2_main in zip(PATIENTS, ENCOUNTERS, TIER1, TIER2_MAIN):
        row = {"encounter_id": encounter, "patient_nbr": patient}
        row.update({rule: rule_totals.get(rule, 0.0) for rule in RULES})
        row.update({f"tier1__{drug}": drug_shares.get(drug, 0.0) for drug in DRUGS})
        row["tier1"] = sum(rule_totals.values())
        row["tier2_main"] = tier2_main
        rows.append(row)
    return pd.DataFrame(rows)


def write_inputs(project_root: Path, split: pd.DataFrame, rewards: pd.DataFrame, compliance=False) -> None:
    """Write the mini split, rewards.csv, rewards_meta.json and feature_columns.json under project_root."""
    (project_root / SPLIT).mkdir(exist_ok=True)
    split.to_csv(project_root / SPLIT / f"{SPLIT}.csv", index=False)
    rewards_dir = project_root / "rewards"
    rewards_dir.mkdir(exist_ok=True)
    rewards.to_csv(rewards_dir / "rewards.csv", index=False)
    rewards_meta = {"tier1": {"compliance_reward": compliance},
                    "rewards_sha256": sha256_file(rewards_dir / "rewards.csv")}
    (rewards_dir / "rewards_meta.json").write_text(json.dumps(rewards_meta))
    (project_root / "feature_columns.json").write_text(
        json.dumps({"state_columns": STATE, "action_columns": ACTION_COLS}))


@pytest.fixture
def cfg(tmp_path, monkeypatch, preprocess_cfg):
    """Config with paths relative to a temporary project root (D39)."""
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    write_inputs(tmp_path, make_split(), make_rewards())
    return {
        "splits_dir": ".",
        "feature_columns": "feature_columns.json",
        "rewards_dir": "rewards",
        "output_dir": "transitions",
        "splits": [SPLIT],
        "tier2_variants": ["main"],
        "rules": RULES,
        "link_flags": ["missing_data_flag", "regimen_change_flag"],
        "unreliable_link_loss_weight": 0.5,
        "fires_tol": 1e-6,
        "sum_tol": 1e-5,
        "dtype_state": "float32",
        "preprocess": preprocess_cfg,
    }


@pytest.fixture
def feature_cols(cfg):
    return json.loads(project_path(cfg['feature_columns']).read_text())


@pytest.fixture
def df(cfg):
    rewards, _ = load_rewards(cfg)
    return load_split(SPLIT, rewards, cfg)


@pytest.fixture
def data(df, feature_cols, cfg):
    return build_transitions(df, feature_cols, cfg)


@pytest.fixture
def saved(data, feature_cols, cfg):
    """data written as <SPLIT>.npz plus transitions_meta.json; returns the meta."""
    save_transitions(data, SPLIT, cfg)
    meta_path = save_meta({SPLIT: split_summary(data)}, feature_cols, {"tier1": {"compliance_reward": False}}, cfg)
    return json.loads(meta_path.read_text())


# ---------------------------------------------------------------- layout

def test_layout(data):
    assert data['encounter_id'].tolist() == ENCOUNTERS
    assert data['patient_nbr'].tolist() == PATIENTS
    assert data['episode_id'].tolist() == [0, 0, 0, 1, 2, 2]
    assert data['visit_index'].tolist() == [0, 1, 2, 0, 0, 1]
    assert "t" not in data
    assert data['done'].tolist() == [0, 0, 1, 1, 0, 1]
    assert data['state'].shape == data['next_state'].shape == (6, 3)
    for key, dtype in [("encounter_id", np.int64), ("episode_id", np.int32), ("visit_index", np.int16),
                       ("state", np.float32), ("action", np.int8), ("done", np.uint8),
                       ("tier1_per_rule", np.float32), ("tier1_fires", np.uint8)]:
        assert data[key].dtype == dtype, key


def test_next_state_and_terminal_rows(data):
    state, next_state = data['state'], data['next_state']
    np.testing.assert_array_equal(next_state[[0, 1, 4]], state[[1, 2, 5]])
    np.testing.assert_array_equal(next_state[[2, 3, 5]], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(state[0], [0.0, 1.0, 2.0])     # visit 10 = first hand-made row


def test_flagged_visit_marks_the_visit_before(data):
    # encounter 20 (row 1) is flagged -> encounter 10 (row 0) has an unreliable link
    assert data['next_link_unreliable'].tolist() == [1, 0, 0, 0, 0, 0]
    assert data['link_loss_weight'].tolist() == [0.5, 1, 1, 1, 1, 1]
    assert data['done_cut_at_link'].tolist() == [1, 0, 1, 1, 0, 1]


def test_npz_uses_clear_field_names(data, saved, cfg):
    with np.load(project_path(cfg['output_dir']) / f"{SPLIT}.npz") as npz_file:
        npz_keys = set(npz_file.files)
    assert {"next_link_unreliable", "link_loss_weight", "done_cut_at_link"} <= npz_keys
    assert not {"link_flag_next", "weight_s2", "done_s3"} & npz_keys


def test_link_flag_never_crosses_patients(tmp_path, cfg, feature_cols):
    split = make_split()
    split['regimen_change_flag'] = 0
    split.loc[split['encounter_id'] == 25, 'missing_data_flag'] = 1    # first visit of patient 103
    write_inputs(tmp_path, split, make_rewards())
    rewards, _ = load_rewards(cfg)
    split_with_rewards = load_split(SPLIT, rewards, cfg)
    transitions = build_transitions(split_with_rewards, feature_cols, cfg)
    assert transitions['next_link_unreliable'].sum() == 0          # row before it is patient 102's terminal visit
    check_transitions(transitions, split_with_rewards, cfg)


def test_action_decoding(data, df):
    expected = [[(row_position + drug_position) % 4 for drug_position in range(8)] for row_position in range(6)]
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
    summary = split_summary(data)
    assert (summary['n'], summary['patients'], summary['terminal'], summary['bootstrapped']) == (6, 3, 3, 3)
    assert (summary['next_link_unreliable'], summary['tier1_fires']) == (1, 3)


# ---------------------------------------------------------------- guards

def test_load_rewards_requires_meta(cfg):
    (project_path(cfg['rewards_dir']) / "rewards_meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="rewards_meta.json"):
        load_rewards(cfg)


def test_load_rewards_refuses_stale_hash(cfg):
    rewards_path = project_path(cfg['rewards_dir']) / "rewards.csv"
    rewards_path.write_text(rewards_path.read_text() + "\n")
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
    wrong_patient = rewards['patient_nbr'].where(rewards['encounter_id'] != 30, 999)
    with pytest.raises(ValueError, match="patient_nbr differs"):
        load_split(SPLIT, rewards.assign(patient_nbr=wrong_patient), cfg)


@pytest.mark.parametrize("corrupt, match", [
    (lambda split, features, config: split.drop(columns="s1"), "State columns missing"),
    (lambda split, features, config: split.assign(s1=split['s1'].where(split.index != 2)), "with NaN"),
    (lambda split, features, config: split.assign(s1="x"), "Non-numeric"),
    (lambda split, features, config: split.assign(action_insulin="Maybe"), "outside status_levels"),
    (lambda split, features, config: (features.__setitem__('action_columns', ACTION_COLS[::-1]), split)[1],
     "Action columns disagree"),
    (lambda split, features, config: split.drop(columns="R15"), "do not match the rule columns"),
    (lambda split, features, config: (config.__setitem__('tier2_variants', ["main", "run2"]), split)[1],
     "tier2_run2"),
])
def test_build_transitions_raises(df, feature_cols, cfg, corrupt, match):
    features, config = copy.deepcopy(feature_cols), copy.deepcopy(cfg)
    corrupted_split = corrupt(df.copy(), features, config)
    with pytest.raises(ValueError, match=match):
        build_transitions(corrupted_split, features, config)


@pytest.mark.parametrize("number, corrupt", [
    (3, lambda arrays: arrays['next_state'].__setitem__((0, 1), 99.0)),
    (5, lambda arrays: arrays['action'].__setitem__((1, 0), (arrays['action'][1, 0] + 1) % 4)),
    (5, lambda arrays: arrays['action'].__setitem__((1, 0), 7)),
    (6, lambda arrays: arrays['tier1_per_drug'].__setitem__((1, 1), 0.6)),
    (6, lambda arrays: arrays['tier1_per_rule'].__setitem__((2, 6), -0.5)),
    (10, lambda arrays: arrays['tier1_fires'].__setitem__(0, 1)),
    (10, lambda arrays: arrays['tier1_fires'].__setitem__(1, 0)),
])
def test_check_transitions_detects_corruption(data, df, cfg, number, corrupt):
    corrupted = {key: array.copy() for key, array in data.items()}
    corrupt(corrupted)
    with pytest.raises(AssertionError, match=f"check {number}:"):
        check_transitions(corrupted, df, cfg)


# ---------------------------------------------------------------- saving and loading

def test_save_and_load_transitions_refuse_stale_inputs(data, saved, cfg):
    loaded = load_transitions(SPLIT, cfg)
    assert set(loaded) == set(data)
    for key in data:
        np.testing.assert_array_equal(loaded[key], data[key])

    rewards_path = project_path(cfg['rewards_dir']) / "rewards.csv"
    rewards_path.write_bytes(rewards_path.read_bytes().replace(b"0.5", b"0.6", 1))
    with pytest.raises(ValueError, match="Stale transitions"):
        load_transitions(SPLIT, cfg)


def test_project_path():
    absolute_path = Path("/some/absolute/file.csv")
    assert project_path(absolute_path) == absolute_path
    assert project_path("configs/transitions.yaml") == PROJECT_ROOT / "configs/transitions.yaml"
    assert PROJECT_ROOT == ROOT


def test_load_transitions_from_another_directory(tmp_path, monkeypatch, data, saved, cfg):
    assert all(not Path(path).is_absolute() for path in saved['input_sha256'])     # meta stays relative
    other_directory = tmp_path / "notebooks"
    other_directory.mkdir()
    monkeypatch.chdir(other_directory)
    loaded = load_transitions(SPLIT, cfg)
    np.testing.assert_array_equal(loaded['state'], data['state'])


def test_load_transitions_refuses_changed_npz(saved, cfg):
    assert set(saved['transitions_sha256']) == {SPLIT}
    npz_path = project_path(cfg['output_dir']) / f"{SPLIT}.npz"
    with open(npz_path, "ab") as npz_file:
        npz_file.write(b"\0")
    with pytest.raises(ValueError, match="changed since transitions_meta.json was written"):
        load_transitions(SPLIT, cfg)


def test_load_transitions_unknown_split(saved, cfg):
    with pytest.raises(KeyError, match="no hash for val.npz"):
        load_transitions("val", cfg)


def test_rewards_meta_records_tier2_scale(tmp_path):
    build_rewards_script = load_script("build_rewards")
    reward_cfg = yaml.safe_load((ROOT / "configs" / "reward.yaml").read_text())
    (tmp_path / "rewards.csv").write_text("encounter_id,tier1\n1,0.0\n")
    build_rewards_script.write_rewards_meta(tmp_path, reward_cfg)
    rewards_meta = json.loads((tmp_path / "rewards_meta.json").read_text())
    assert rewards_meta['tier2']['scale'] == "max_abs"
    assert rewards_meta['rewards_sha256'] == sha256_file(tmp_path / "rewards.csv")


def test_preview_table(data, saved):
    preview_script = load_script("preview_transitions")
    table = preview_script.transitions_to_table(data, saved, number_of_rows=200)
    one_dimensional_keys = [key for key, array in data.items() if array.ndim == 1]

    assert len(table) == 6
    assert table.shape[1] == len(one_dimensional_keys) + 2 * len(STATE) + 8 + 8 + len(RULES)
    assert set(STATE) <= set(table.columns)
    assert {f"next__{state_column}" for state_column in STATE} <= set(table.columns)
    assert [rule for rule in RULES if rule in table.columns] == RULES
    for action_column in ACTION_COLS:
        assert set(table[action_column]) <= set(LEVELS)
    assert table.loc[1, "action_metformin"] == "Down"                     # index 1 at row 1
    assert table.loc[2, "tier1__glipizide"] == -0.5
