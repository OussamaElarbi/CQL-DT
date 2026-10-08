"""
Tests for src/preprocessing/feature_engineering.py and src/action_space.py.

Run from the repo root: python -m pytest tests
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.action_space import ACTION_COLS, ACTION_NAMES, PREV_ACTION_COLS, build_action_space
from src.preprocessing import feature_engineering as fe
from src.state_space import get_state_columns
from tests.legacy import feature_engineering_1240ab7 as legacy

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/preprocess.yaml").read_text())

# old column name (commit 1240ab7) -> new column name
RENAME = {
    "R_k": "rolling_avg_time_in_hospital",
    "A1c_trend": "a1c_trend",
    **{f"a_{j}": col for j, col in enumerate(ACTION_COLS, start=1)},
    **{f"prev_action{j}": col for j, col in enumerate(PREV_ACTION_COLS, start=1)},
}
NEW_COLS = {
    *ACTION_COLS, "action_id", *PREV_ACTION_COLS, "rolling_avg_time_in_hospital",
    "a1c_trend", "comorbidity_trend", "prev_readmission_window",
}


def toy_data(n_patients=40, seed=0):
    """Shuffled encounter-level toy data with every column the features use."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_patients + 1):
        for e in range(rng.integers(1, 6)):
            rows.append({
                "patient_nbr": p,
                "encounter_id": p * 100 + e,
                "time_in_hospital": int(rng.integers(1, 15)),
                "A1Cresult": rng.choice(["None", "Norm", ">7", ">8"], p=[0.4, 0.2, 0.2, 0.2]),
                "number_diagnoses": int(rng.choice([5, 7, 8, 9, 9, 9, 12])),
                "readmitted": rng.choice(["<30", ">30", "NO"]),
                **{d: rng.choice(fe.ACTION_LEVELS) for d in CFG["raw_drug_columns"]},
                "change": rng.choice(["Ch", "No"]),
                "diabetesMed": rng.choice(["Yes", "No"]),
            })
    # explicit cases: patient 900 goes 9 -> 9 (AtCeiling), A1C '>8' -> 'Norm' (Improving)
    for e, (a1c, ndiag) in enumerate([(">8", 9), ("Norm", 9)]):
        rows.append({**rows[0], "patient_nbr": 900, "encounter_id": 90000 + e,
                     "A1Cresult": a1c, "number_diagnoses": ndiag})
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.fixture
def df():
    return toy_data()


# ---------------------------------------------------------------- before/after

def test_add_temporal_features_matches_legacy_apart_from_names(df):
    old = legacy.add_temporal_features(df).rename(columns=RENAME)
    new = fe.add_temporal_features(df)
    pd.testing.assert_frame_equal(old, new)


@pytest.mark.parametrize("new_fn, old_fn, kwargs", [
    (fe.add_rolling_avg_time_in_hospital, legacy.add_rolling_avg_time_in_hospital, {}),
    (fe.add_glycemic_trend, legacy.add_glycemic_trend, {}),
    (fe.add_comorbidity_trend, legacy.add_comorbidity_trend, {}),
    (fe.add_prev_readmission_window, legacy.add_prev_readmission_window, {}),
])
def test_each_step_matches_legacy_on_shuffled_rows(df, new_fn, old_fn, kwargs):
    old = old_fn(df, **kwargs).rename(columns=RENAME)
    new = new_fn(df, **kwargs)
    pd.testing.assert_frame_equal(old, new)
    assert new.index.equals(df.index)                       # original row order kept


def test_action_steps_match_legacy(df):
    old = legacy.add_previous_action(legacy.build_action_space(df)).rename(columns=RENAME)
    new = fe.add_previous_action(build_action_space(df))
    pd.testing.assert_frame_equal(old, new)


# ---------------------------------------------------------------- naming

def test_output_column_names(df):
    out = fe.add_temporal_features(df)
    assert set(out.columns) - set(df.columns) == NEW_COLS
    assert ACTION_COLS == [f"action_{n}" for n in ACTION_NAMES]
    assert PREV_ACTION_COLS == [f"prev_action_{n}" for n in ACTION_NAMES]
    for col in NEW_COLS:
        assert col == col.lower() and " " not in col


# ---------------------------------------------------------------- leakage

def test_last_encounter_readmitted_does_not_change_prev_readmission_window(df):
    base = fe.add_prev_readmission_window(df)["prev_readmission_window"]
    last = df.groupby("patient_nbr")["encounter_id"].transform("max") == df["encounter_id"]
    for new_label in ["<30", ">30", "NO"]:
        changed = df.assign(readmitted=df["readmitted"].where(~last, new_label))
        out = fe.add_prev_readmission_window(changed)["prev_readmission_window"]
        pd.testing.assert_series_equal(base, out)


def test_current_readmitted_never_read(df):
    # each value must equal the PREVIOUS encounter's mapped label
    out = fe.add_prev_readmission_window(df).sort_values(["patient_nbr", "encounter_id"])
    prev = out.groupby("patient_nbr")["readmitted"].shift(1).map(fe.PREV_READMISSION_WINDOW_MAP)
    expected = prev.fillna("NoPriorHistory")
    assert (out["prev_readmission_window"].astype(object) == expected).all()


def test_state_excludes_current_action_and_medication_columns(df):
    out = fe.add_temporal_features(df)
    # placeholders for the non-temporal state columns the toy data lacks
    for col in set(CFG["onehot_columns"] + CFG["scale_columns"]) - set(out.columns):
        out[col] = 0
    state = set(get_state_columns(out, CFG))
    forbidden = {*ACTION_COLS, "action_id", "change", "diabetesMed", "readmitted",
                 *CFG["raw_drug_columns"]}
    assert not state & forbidden


# ---------------------------------------------------------------- cases

def test_ceiling_and_first_encounter_cases(df):
    out = fe.add_temporal_features(df).set_index("encounter_id")
    assert out.loc[90000, "comorbidity_trend"] == "NoPriorHistory"
    assert out.loc[90001, "comorbidity_trend"] == "AtCeiling"         # 9 -> 9
    assert out.loc[90001, "a1c_trend"] == "Improving"                 # '>8' -> 'Norm'

    first = out.sort_values(["patient_nbr", "encounter_id"]).groupby("patient_nbr").head(1)
    assert (first["comorbidity_trend"] == "NoPriorHistory").all()
    assert (first["prev_readmission_window"] == "NoPriorHistory").all()
    assert (first["a1c_trend"] == "NotMeasured").all()
    assert (first["rolling_avg_time_in_hospital"] == 0).all()
    for col in PREV_ACTION_COLS:
        assert (first[col] == "NoPriorHistory").all()


def test_fixed_categories(df):
    out = fe.add_temporal_features(df.head(3))                 # too few rows to see every level
    expected = {
        "a1c_trend": fe.GLYCEMIC_TREND_CATEGORIES,
        "comorbidity_trend": fe.COMORBIDITY_TREND_CATEGORIES,
        "prev_readmission_window": fe.PREV_READMISSION_WINDOW_CATEGORIES,
        **{c: fe.PREV_ACTION_CATEGORIES for c in PREV_ACTION_COLS},
        **{c: fe.ACTION_LEVELS for c in ACTION_COLS},
    }
    for col, cats in expected.items():
        assert list(out[col].cat.categories) == cats, col


# ---------------------------------------------------------------- validation

def test_per_patient_validation(df):
    with pytest.raises(KeyError):
        fe.add_comorbidity_trend(df.drop(columns="number_diagnoses"))
    with pytest.raises(ValueError, match="NaN"):
        fe.add_comorbidity_trend(df.assign(number_diagnoses=np.nan))
    with pytest.raises(ValueError, match="Duplicate"):
        fe.add_comorbidity_trend(pd.concat([df, df.head(1)]))
    with pytest.raises(ValueError, match="outside"):
        fe.add_prev_readmission_window(df.assign(readmitted="maybe"))
    with pytest.raises(KeyError, match="action-space"):
        fe.add_previous_action(df)
