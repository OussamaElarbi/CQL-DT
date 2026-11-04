"""Tests for src/preprocessing/filtering (Spec P5): encounter-level type-1 exclusion (D1 revised)."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.preprocessing import filtering
from src.preprocessing.feature_engineering import add_data_quality_flags

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())


@pytest.mark.parametrize("codes, expected", [
    (["250.01", "Unknown", "Unknown"], True),     # type 1 alone
    (["250.03", "250.02", "Unknown"], False),     # type 1 + type 2 in the same encounter
    (["250.41", "428", "Unknown"], True),         # type 1 with a non-diabetes code
    (["250", "Unknown", "Unknown"], False),       # untyped, no 4th/5th digit
    (["250.6", "Unknown", "Unknown"], False),     # untyped, no 5th digit
    (["401", "428", "V58"], False),               # no 250 code
])
def test_type1_only_encounters(cfg, codes, expected):
    row = pd.DataFrame([dict(zip(cfg['grouping']['diag_columns'], codes))])
    assert filtering.type1_only_encounters(row, cfg).tolist() == [expected]


def test_removed_type1_encounter_flags_next_visit(cfg):
    """[type-2, type-1-only, type-2]: two encounters kept, the last one has missing_data_flag = 1."""
    base = {'patient_nbr': 1, 'discharge_disposition_id': 1, 'admission_type_id': 1,
            'admission_source_id': 7, 'age': "[50-60)", 'number_inpatient': 0, 'change': "No",
            **{drug: "No" for drug in cfg['kept_medications']}}
    df = pd.DataFrame([
        {**base, 'encounter_id': 10, 'diag_1': "250.02", 'diag_2': "401", 'diag_3': "428"},
        {**base, 'encounter_id': 20, 'diag_1': "250.01", 'diag_2': "401", 'diag_3': "428"},
        {**base, 'encounter_id': 30, 'diag_1': "250.00", 'diag_2': "401", 'diag_3': "428"},
    ])

    df = filtering.add_raw_visit_index(df)
    df, report = filtering.apply_inclusion_exclusion_criteria(df, cfg)
    assert report[0]['step'] == "Type-1-only encounters (D1)"
    assert df['encounter_id'].tolist() == [10, 30]

    df = add_data_quality_flags(df, cfg).sort_values('encounter_id')
    assert df['is_first_visit'].tolist() == [1, 0]
    assert df['missing_data_flag'].tolist() == [0, 1]


@pytest.mark.parametrize("change, raw_index, inpatient, expected", [
    ("No", [1, 2], [0, 0], (0, 1)),    # adjacent, out-of-hospital start
    ("No", [1, 3], [0, 0], (1, 0)),    # start across a removed visit
    ("No", [1, 2], [0, 2], (1, 0)),    # start across an inpatient jump
    ("Ch", [1, 2], [0, 0], (0, 0)),    # in-hospital start
])
def test_regimen_change_flag_adjacent_only(cfg, change, raw_index, inpatient, expected):
    """metformin "No" -> "Steady": regimen_change_flag only when the two visits are adjacent (D5 revised)."""
    base = {'patient_nbr': 1, **{drug: "No" for drug in cfg['kept_medications']}}
    df = pd.DataFrame([
        {**base, 'encounter_id': 10, 'change': "No", 'metformin': "No",
         '_raw_visit_index': raw_index[0], 'number_inpatient': inpatient[0]},
        {**base, 'encounter_id': 20, 'change': change, 'metformin': "Steady",
         '_raw_visit_index': raw_index[1], 'number_inpatient': inpatient[1]},
    ])

    df = add_data_quality_flags(df, cfg).sort_values('encounter_id')
    first, second = df.iloc[0], df.iloc[1]
    assert (first['missing_data_flag'], first['regimen_change_flag']) == (0, 0)
    assert (second['missing_data_flag'], second['regimen_change_flag']) == expected
