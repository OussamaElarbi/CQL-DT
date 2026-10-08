"""
Temporal feature engineering for the diabetic readmission dataset.

Every feature is computed per patient in encounter_id order and uses only
the current and earlier encounters, so no future information leaks into E_t.
"""

import numpy as np
import pandas as pd

from tests.legacy.action_space_1240ab7 import build_action_space

GLYCEMIC_TREND_CATEGORIES = ["NotMeasured", "Improving", "Stable", "Worsening"]
A1C_SEVERITY = {"Norm": 1, ">7": 2, ">8": 3}
ACTION_LEVELS = ["No", "Down", "Steady", "Up"]
PREV_ACTION_CATEGORIES = ["NoPriorHistory", *ACTION_LEVELS]
COMORBIDITY_TREND_CATEGORIES = ["NoPriorHistory", "AtCeiling", "Increasing", "Stable", "Decreasing"]
# readmitted label of the previous encounter -> prev_readmission_window level
PREV_READMISSION_WINDOW_MAP = {"<30": "Within30", ">30": "After30", "NO": "Unknown"}
PREV_READMISSION_WINDOW_CATEGORIES = ["NoPriorHistory", "Within30", "After30", "Unknown"]
# grouped sub-action columns produced by the action-space step (Eq. 3.27);
# order defines PrevAction_1..PrevAction_5
ACTION_COLS = ["a_1", "a_2", "a_3", "a_4", "a_5"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run every temporal feature step in order.

    Rows are first sorted by (patient_nbr, encounter_id), so the output is in
    chronological order per patient.

    1. build_action_space -> a_1..a_5 and action_id (Eq. 3.20-3.28).
    2. add_previous_action -> prev_action1..prev_action5.
    3. add_rolling_avg_time_in_hospital -> R_k.
    4. add_glycemic_trend on A1Cresult -> A1c_trend.
    5. add_comorbidity_trend on number_diagnoses -> comorbidity_trend.
    6. add_prev_readmission_window on readmitted -> prev_readmission_window.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after filtering.

    Returns
    -------
    pd.DataFrame
        Sorted copy of df with the temporal feature columns added.
    """
    df = df.sort_values(['patient_nbr', 'encounter_id']).copy()

    df = build_action_space(df)               # a_1..a_5 + action_id (Eq. 3.20–3.28)
    df = add_previous_action(df)              # needs a_1..a_5 from the step above
    df = add_rolling_avg_time_in_hospital(df)
    df = add_glycemic_trend(df, col='A1Cresult', out_col='A1c_trend', severity_map=A1C_SEVERITY)            
    df = add_comorbidity_trend(df)
    df = add_prev_readmission_window(df)                     # previous encounter's readmitted only
    return df


def add_rolling_avg_time_in_hospital(
    df: pd.DataFrame,
    k: int = 3,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
    los_col: str = "time_in_hospital",
    out_col: str = "R_k",
) -> pd.DataFrame:
    """
    Rolling mean length of stay over the patient's previous k encounters.

    R_k at encounter t is the mean of los_col over encounters
    max(1, t-k)..t-1; the current encounter is excluded. It is 0 at a
    patient's first encounter, which has no history.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe.
    k : int, default 3
        Window size; must be >= 1.
    patient_col, order_col : str
        Patient identifier and chronological ordering columns.
    los_col : str, default 'time_in_hospital'
        Length-of-stay column; must contain no NaN.
    out_col : str, default 'R_k'
        Name of the output column.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with a float out_col column.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If k < 1, los_col contains NaN, or (patient_col, order_col) pairs
        are duplicated.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    required = {patient_col, order_col, los_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df[los_col].isna().any():
        raise ValueError(f"{los_col} contains NaN; impute before calling.")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # shift(1) excludes the current encounter, so the window covers only the
    # previous min(t-1, k) encounters; the first encounter's window is empty
    # (NaN) and is set to 0
    out[out_col] = (
        out.groupby(patient_col)[los_col]
        .transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
        .fillna(0)
        .astype(float)
    )

    return out.sort_values("_pos").drop(columns="_pos")


def add_glycemic_trend(
    df: pd.DataFrame,
    col: str = "A1Cresult",
    out_col: str = "glycemic_trend",
    severity_map: dict | None = None,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
) -> pd.DataFrame:
    """
    Change in a lab result's severity between consecutive encounters.

    Each encounter is compared with the patient's previous encounter:
    - 'Improving' / 'Stable' / 'Worsening': both encounters were tested and
      severity went down / stayed the same / went up.
    - 'NotMeasured': either encounter was untested, or this is the
      patient's first encounter.
    An encounter counts as untested when its value is not a key of
    severity_map (e.g. 'None' or NaN).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe.
    col : str, default 'A1Cresult'
        Lab result column.
    out_col : str, default 'glycemic_trend'
        Name of the output column.
    severity_map : dict, optional
        Result label -> ordinal severity. Defaults to A1C_SEVERITY.
    patient_col, order_col : str
        Patient identifier and chronological ordering columns.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with a categorical out_col
        column over GLYCEMIC_TREND_CATEGORIES.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If (patient_col, order_col) pairs are duplicated.
    """
    severity_map = A1C_SEVERITY if severity_map is None else severity_map
    required = {patient_col, order_col, col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")
    # no NaN check: pandas reads the string 'None' as NaN, meaning "not tested"

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # map() leaves anything outside severity_map ('None', NaN) as NaN, so
    # severity is NaN exactly when the encounter was untested
    severity = out[col].map(severity_map)
    tested = severity.notna().astype(int)
    grp = pd.DataFrame({"tested": tested, "severity": severity}).groupby(out[patient_col])
    # first encounter has no previous row -> prev_tested is NaN, never == 1
    prev_tested = grp["tested"].shift(1)
    prev_severity = grp["severity"].shift(1)

    delta = severity - prev_severity
    comparable = (tested == 1) & (prev_tested == 1)
    trend = np.select(
        [comparable & (delta < 0), comparable & (delta == 0), comparable & (delta > 0)],
        ["Improving", "Stable", "Worsening"],
        default="NotMeasured",
    )
    # fixed categories so one-hot encoding yields the same columns on any split
    out[out_col] = pd.Categorical(trend, categories=GLYCEMIC_TREND_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")


def add_previous_action(
    df: pd.DataFrame,
    action_cols: list[str] | None = None,
    out_prefix: str = "prev_action",
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
) -> pd.DataFrame:
    """
    Previous encounter's sub-action levels, one column per sub-action.

    {out_prefix}j at encounter t is action_cols[j-1] at the patient's
    encounter t-1, or 'NoPriorHistory' at the patient's first encounter.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after build_action_space.
    action_cols : list[str], optional
        Sub-action columns, in output order. Defaults to ACTION_COLS.
    out_prefix : str, default 'prev_action'
        Output columns are named {out_prefix}1..{out_prefix}n.
    patient_col, order_col : str
        Patient identifier and chronological ordering columns.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with categorical columns over
        PREV_ACTION_CATEGORIES.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If (patient_col, order_col) pairs are duplicated, or an action
        column contains NaN or values outside ACTION_LEVELS.
    """
    action_cols = ACTION_COLS if action_cols is None else action_cols
    required = {patient_col, order_col, *action_cols}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"Missing required columns: {sorted(missing)}; "
            "run the action-space construction (Eq. 3.27) first."
        )
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")
    for col in action_cols:
        if df[col].isna().any():
            raise ValueError(f"{col} contains NaN; action-space step must fill every row.")
        invalid = set(df[col].astype(object).unique()) - set(ACTION_LEVELS)
        if invalid:
            raise ValueError(f"{col} has values outside {ACTION_LEVELS}: {sorted(map(str, invalid))}")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    for j, col in enumerate(action_cols, start=1):
        # cast to object so fillna can insert a label outside the input's
        # categories; the first encounter of each patient has no previous row
        prev = (
            out[col].astype(object)
            .groupby(out[patient_col])
            .shift(1)
            .fillna("NoPriorHistory")
        )
        # fixed categories so one-hot encoding yields the same columns on any split
        out[f"{out_prefix}{j}"] = pd.Categorical(prev, categories=PREV_ACTION_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")

def add_comorbidity_trend(
    df: pd.DataFrame,
    col: str = "number_diagnoses",
    cap: int = 9,
    out_col: str = "comorbidity_trend",
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
) -> pd.DataFrame:
    """
    Direction of change in the diagnosis count between consecutive encounters.

    Each encounter is compared with the patient's previous encounter, and the
    first matching label (in this priority order) is assigned:
    - 'NoPriorHistory': the patient's first encounter.
    - 'AtCeiling': both encounters are at cap. The raw data truncates
      number_diagnoses at 9, so 9 -> 9 hides any real increase and is kept
      apart from 'Stable'.
    - 'Increasing' / 'Stable' / 'Decreasing': the count went up / stayed the
      same / went down.
    Only the label is output, not the numeric delta.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe.
    col : str, default 'number_diagnoses'
        Diagnosis count column; must contain no NaN.
    cap : int, default 9
        Ceiling value at which col is truncated in the raw data.
    out_col : str, default 'comorbidity_trend'
        Name of the output column.
    patient_col, order_col : str
        Patient identifier and chronological ordering columns.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with a categorical out_col
        column over COMORBIDITY_TREND_CATEGORIES.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If col contains NaN, or (patient_col, order_col) pairs are duplicated.
    """
    required = {patient_col, order_col, col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df[col].isna().any():
        raise ValueError(f"{col} contains NaN; impute before calling.")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # first encounter has no previous row -> prev is NaN
    prev = out.groupby(patient_col)[col].shift(1)
    delta = out[col] - prev
    # np.select picks the first matching condition, so order sets the priority
    trend = np.select(
        [prev.isna(), (out[col] == cap) & (prev == cap), delta > 0, delta == 0, delta < 0],
        ["NoPriorHistory", "AtCeiling", "Increasing", "Stable", "Decreasing"],
        default="NoPriorHistory",
    )
    # fixed categories so one-hot encoding yields the same columns on any split
    out[out_col] = pd.Categorical(trend, categories=COMORBIDITY_TREND_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")


def add_prev_readmission_window(
    df: pd.DataFrame,
    label_col: str = "readmitted",
    out_col: str = "prev_readmission_window",
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
) -> pd.DataFrame:
    """
    Readmission gap recorded at the patient's previous encounter.

    prev_readmission_window at encounter t is mapped from label_col at encounter t-1 via
    PREV_READMISSION_WINDOW_MAP:
    - 'NoPriorHistory': the patient's first encounter.
    - 'Within30': previous label '<30'.
    - 'After30': previous label '>30'.
    - 'Unknown': previous label 'NO'.
    Only the previous encounter's label is used. label_col at the current
    encounter E_t is the reward label, so reading it here would leak the
    outcome into the state.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe.
    label_col : str, default 'readmitted'
        Readmission label column, with values in PREV_READMISSION_WINDOW_MAP.
    out_col : str, default 'prev_readmission_window'
        Name of the output column.
    patient_col, order_col : str
        Patient identifier and chronological ordering columns.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with a categorical out_col
        column over PREV_READMISSION_WINDOW_CATEGORIES.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If (patient_col, order_col) pairs are duplicated, or label_col
        contains NaN or values outside PREV_READMISSION_WINDOW_MAP.
    """
    required = {patient_col, order_col, label_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df[label_col].isna().any():
        raise ValueError(f"{label_col} contains NaN.")
    invalid = set(df[label_col].astype(object).unique()) - set(PREV_READMISSION_WINDOW_MAP)
    if invalid:
        raise ValueError(f"{label_col} has values outside {list(PREV_READMISSION_WINDOW_MAP)}: {sorted(map(str, invalid))}")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # shift(1) so only E_{t-1}'s label is read, never E_t's (reward label);
    # the first encounter has no previous row -> NaN -> 'NoPriorHistory'
    prev_label = out[label_col].astype(object).groupby(out[patient_col]).shift(1)
    gap = prev_label.map(PREV_READMISSION_WINDOW_MAP).fillna("NoPriorHistory")
    # fixed categories so one-hot encoding yields the same columns on any split
    out[out_col] = pd.Categorical(gap, categories=PREV_READMISSION_WINDOW_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")


if __name__ == "__main__":
    # rows are shuffled to check that the original order is restored
    data = {
        "patient_nbr":      [1,   2,   1,   3,   2,   3,   1],
        "encounter_id":     [102, 201, 101, 301, 202, 302, 103],
        "number_diagnoses": [9,   7,   9,   9,   9,   7,   9],
    }
    df_example = pd.DataFrame(data)
    df_with_trend = add_comorbidity_trend(df_example)
    print(df_with_trend.sort_values(["patient_nbr", "encounter_id"])[["patient_nbr", "encounter_id", "number_diagnoses", "comorbidity_trend"]])

    expected = {
        101: "NoPriorHistory",  # first encounter
        102: "AtCeiling",       # 9 -> 9
        103: "AtCeiling",       # 9 -> 9
        201: "NoPriorHistory",
        202: "Increasing",      # 7 -> 9
        301: "NoPriorHistory",
        302: "Decreasing",      # 9 -> 7
    }
    got = dict(zip(df_with_trend["encounter_id"], df_with_trend["comorbidity_trend"]))
    assert got == expected, got
    assert df_with_trend["encounter_id"].tolist() == data["encounter_id"]
    assert list(df_with_trend["comorbidity_trend"].cat.categories) == COMORBIDITY_TREND_CATEGORIES
    print("add_comorbidity_trend: all checks passed")

    gap_data = {
        "patient_nbr":  [1,     2,     1,     1,     2],
        "encounter_id": [102,   201,   101,   103,   202],
        "readmitted":   [">30", "NO",  "<30", "NO",  "<30"],
    }
    df_gap = add_prev_readmission_window(pd.DataFrame(gap_data))
    print(df_gap.sort_values(["patient_nbr", "encounter_id"]))

    expected_gap = {
        101: "NoPriorHistory",  # first encounter
        102: "Within30",        # previous label '<30'
        103: "After30",         # previous label '>30'
        201: "NoPriorHistory",
        202: "Unknown",         # previous label 'NO'
    }
    got_gap = dict(zip(df_gap["encounter_id"], df_gap["prev_readmission_window"]))
    assert got_gap == expected_gap, got_gap
    assert df_gap["encounter_id"].tolist() == gap_data["encounter_id"]
    # leakage check: changing E_t's own label must not change its prev_readmission_window
    leak = pd.DataFrame(gap_data).assign(readmitted=["NO", "<30", "<30", ">30", "NO"])
    assert add_prev_readmission_window(leak).set_index("encounter_id").loc[102, "prev_readmission_window"] == "Within30"
    print("add_prev_readmission_window: all checks passed")
