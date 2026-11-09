"""
Temporal feature engineering for the diabetic readmission dataset.

Every feature is computed per patient in encounter_id order and uses only
the current and earlier encounters, so no future information leaks into E_t.

- add_data_quality_flags: is_first_visit (aux) and the binary state
  features missing_data_flag and regimen_change_flag (D5). Runs before
  build_action_space, on the raw drug columns.
- add_temporal_features: prev_action_*, rolling_avg_time_in_hospital and
  prev_readmission_window. Runs after build_action_space.
- mask_unreliable_history: sets prev_action_* and prev_readmission_window
  to 'Unknown' on visits with a data-quality flag (D12). Last step of
  add_temporal_features.
add_glycemic_trend and add_comorbidity_trend are kept for traceability but
are not used in the pipeline (D9).

Output column names are descriptive snake_case; thesis symbols (R_k, a_t,
...) stay in the thesis.
"""

import numpy as np
import pandas as pd

from src.action_space import ACTION_COLS, PREV_ACTION_COLS, STATUS_LEVELS

GLYCEMIC_TREND_CATEGORIES = ["NotMeasured", "Improving", "Stable", "Worsening"]
A1C_SEVERITY = {"Norm": 1, ">7": 2, ">8": 3}
# "Unknown" last so the existing one-hot column order is kept (D12a)
PREV_ACTION_CATEGORIES = ["NoPriorHistory", *STATUS_LEVELS, "Unknown"]
COMORBIDITY_TREND_CATEGORIES = ["NoPriorHistory", "AtCeiling", "Increasing", "Stable", "Decreasing"]
# readmitted label of the previous encounter -> prev_readmission_window level
PREV_READMISSION_WINDOW_MAP = {"<30": "Within30", ">30": "After30", "NO": "Unknown"}
PREV_READMISSION_WINDOW_CATEGORIES = ["NoPriorHistory", "Within30", "After30", "Unknown"]


def add_data_quality_flags(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Flag first visits, likely missing admissions and out-of-stay regimen changes (D5, D6).

    Each encounter t is compared with the patient's previous KEPT encounter
    t-1 (rows in (patient_nbr, encounter_id) order):

    - is_first_visit: 1 at the patient's first kept encounter, else 0.
    - missing_data_flag: 1 if number_inpatient[t] - number_inpatient[t-1] > 1
      (more than one inpatient admission in between, at most one of which can
      be t-1, so an admission is missing from the data), or
      _raw_visit_index[t] - _raw_visit_index[t-1] > 1 (an encounter between
      them was removed by the cohort exclusions).
    - regimen_change_flag: 1 if any cfg['kept_medications'] drug switches
      between "No" and not-"No" from t-1 to t while change[t] == "No", i.e.
      the regimen changed outside the recorded stay (GP, clinic or the
      patient), and missing_data_flag[t] == 0. Across a missing admission
      the switch may have happened during that admission, so only
      missing_data_flag is set (D5 revised). The two flags are therefore
      never both 1.

    Both flags are 0 at the first visit. All three columns are int8.
    is_first_visit is an aux column (D6), not a state feature.
    _raw_visit_index is dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe after filtering, with the raw (unscaled)
        number_inpatient, the raw kept drug columns, change and
        _raw_visit_index (filtering.add_raw_visit_index).
    cfg : dict
        Parsed preprocess.yaml, with a 'kept_medications' key.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with the three flag columns
        added and _raw_visit_index removed.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If number_inpatient or _raw_visit_index contains NaN, or
        (patient_nbr, encounter_id) pairs are duplicated.
    """
    meds = list(cfg['kept_medications'])

    def fn(out, grouped):
        first = grouped.cumcount() == 0
        # the first visit has no previous row -> NaN, and NaN > 1 is False
        inpatient_jump = (out['number_inpatient'] - grouped['number_inpatient'].shift(1)) > 1
        visit_removed = (out['_raw_visit_index'] - grouped['_raw_visit_index'].shift(1)) > 1
        missing = (inpatient_jump | visit_removed) & ~first

        active = out[meds].ne("No").astype("int8")
        switched = active.ne(active.groupby(out['patient_nbr']).shift(1)).any(axis=1)
        # NaN != x is True: mask first; D5 (revised): adjacent visits only
        regimen = switched & out['change'].eq("No") & ~first & ~missing

        return {'is_first_visit': first.astype("int8"),
                'missing_data_flag': missing.astype("int8"),
                'regimen_change_flag': regimen.astype("int8")}

    out = _per_patient(df, fn, required=[*meds, 'change', 'number_inpatient', '_raw_visit_index'],
                       no_nan=['number_inpatient', '_raw_visit_index'])
    return out.drop(columns='_raw_visit_index')


def add_temporal_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Run every temporal feature step in order.

    Rows are first sorted by (patient_nbr, encounter_id), so the output is in
    chronological order per patient. Input must already contain ACTION_COLS:
    build_action_space (8 drug-level sub-actions, D10) is called in scripts/preprocess.py,
    not here.

    1. add_previous_action -> PREV_ACTION_COLS.
    2. add_rolling_avg_time_in_hospital -> rolling_avg_time_in_hospital (R_k).
    3. add_prev_readmission_window on readmitted -> prev_readmission_window.
    4. mask_unreliable_history -> 'Unknown' in PREV_ACTION_COLS and
       prev_readmission_window on flagged visits (D12). Needs
       missing_data_flag and regimen_change_flag (add_data_quality_flags).

    a1c_trend (add_glycemic_trend) and comorbidity_trend
    (add_comorbidity_trend) are no longer built (D9): both assume
    consecutive encounters are adjacent in time, but inter-encounter
    intervals are unobserved and admissions may be missing.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after filtering and build_action_space.
    cfg : dict
        Parsed preprocess.yaml, with a 'history_masking' key (step 4).

    Returns
    -------
    pd.DataFrame
        Sorted copy of df with the temporal feature columns added.
    """
    df = df.sort_values(['patient_nbr', 'encounter_id']).copy()

    df = add_previous_action(df)              # needs action_<name> from the step above
    df = add_rolling_avg_time_in_hospital(df)
    df = add_prev_readmission_window(df)                     # previous encounter's readmitted only
    df = mask_unreliable_history(df, cfg)                    # after every history feature (D12)
    return df


def mask_unreliable_history(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Replace history features that are unreliable on flagged visits (D12).

    Each cfg['history_masking']['rules'] entry maps a target to a list of
    flag columns; the target is set to cfg['history_masking']['value']
    ('Unknown') on rows where any of those flags is 1. The target
    'prev_action' means every column in PREV_ACTION_COLS; any other key is
    a column name.

    - D12a: prev_action_* -> 'Unknown' if missing_data_flag == 1 or
      regimen_change_flag == 1. With a missing admission, the t-1 discharge
      regimen is not the regimen the patient arrived with; with an
      out-of-stay regimen change, it is out of date.
    - D12b: prev_readmission_window -> 'Unknown' if missing_data_flag == 1
      only. The t-1 label then describes the gap to the missing admission,
      not to visit t. With regimen_change_flag alone the visits are still
      adjacent, so the label stays valid. 'Unknown' already means "gap not
      known" (previous label 'NO').
    - D12c: rolling_avg_time_in_hospital is not masked. It is numeric (it
      cannot take 'Unknown') and still averages real stays; both flags are
      state features, so the network can discount it.

    First visits have both flags at 0, so 'NoPriorHistory' is never masked.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the flag columns
        (add_data_quality_flags) and the target columns (add_previous_action,
        add_prev_readmission_window).
    cfg : dict
        Parsed preprocess.yaml, with a 'history_masking' key.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with the target columns
        masked and kept categorical over their fixed categories.

    Raises
    ------
    KeyError
        If a flag or target column is missing.
    ValueError
        If value is not a category of a target column.
    """
    mcfg = cfg['history_masking']
    value = mcfg['value']
    # fixed categories of every maskable column, so one-hot columns stay identical
    categories = {'prev_readmission_window': PREV_READMISSION_WINDOW_CATEGORIES,
                  **{col: PREV_ACTION_CATEGORIES for col in PREV_ACTION_COLS}}

    out = df.copy()
    for target, flags in mcfg['rules'].items():
        cols = PREV_ACTION_COLS if target == 'prev_action' else [target]
        _require_columns(out, [*flags, *cols])
        mask = out[flags].eq(1).any(axis=1)
        for col in cols:
            cats = categories.get(col)
            if cats is None or value not in cats:
                raise ValueError(f"{value!r} is not a category of {col}: {cats}")
            masked = out[col].astype(object).where(~mask, value)
            out[col] = pd.Categorical(masked, categories=cats)
    return out


def _require_columns(df, cols, hint=""):
    """Raise KeyError if any of cols is missing from df."""
    missing = set(cols) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}{hint}")


def _per_patient(df, fn, required, no_nan=(),
                 patient_col="patient_nbr", order_col="encounter_id"):
    """
    Validate, sort per patient, apply fn, restore original row order.

    fn(out, grouped) receives the copy sorted chronologically per patient and
    out.groupby(patient_col), and returns a dict of new column name ->
    Series aligned with out.

    Raises
    ------
    KeyError
        If any of required, patient_col or order_col is missing.
    ValueError
        If a column in no_nan contains NaN, or (patient_col, order_col)
        pairs are duplicated.
    """
    _require_columns(df, {patient_col, order_col, *required})
    for col in no_nan:
        if df[col].isna().any():
            raise ValueError(f"{col} contains NaN; impute before calling.")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    new_cols = fn(out, out.groupby(patient_col))
    for name, values in new_cols.items():
        out[name] = values

    return out.sort_values("_pos").drop(columns="_pos")


def add_rolling_avg_time_in_hospital(
    df: pd.DataFrame,
    k: int = 3,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
    los_col: str = "time_in_hospital",
    out_col: str = "rolling_avg_time_in_hospital",
) -> pd.DataFrame:
    """
    Rolling mean length of stay over the patient's previous k encounters.

    The value at encounter t (R_k in the thesis) is the mean of los_col over
    encounters max(1, t-k)..t-1; the current encounter is excluded. It is 0
    at a patient's first encounter, which has no history.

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
    out_col : str, default 'rolling_avg_time_in_hospital'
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

    def fn(out, grouped):
        # shift(1) excludes the current encounter, so the window covers only the
        # previous min(t-1, k) encounters; the first encounter's window is empty
        # (NaN) and is set to 0
        rolling = (
            grouped[los_col]
            .transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
            .fillna(0)
            .astype(float)
        )
        return {out_col: rolling}

    return _per_patient(df, fn, required=[los_col], no_nan=[los_col],
                        patient_col=patient_col, order_col=order_col)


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

    Not used in the pipeline (D9: inter-encounter intervals unobserved).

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

    def fn(out, grouped):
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
        return {out_col: pd.Categorical(trend, categories=GLYCEMIC_TREND_CATEGORIES)}

    # no NaN check: untested encounters ('None' or NaN) map to "not tested"
    return _per_patient(df, fn, required=[col],
                        patient_col=patient_col, order_col=order_col)


def add_previous_action(
    df: pd.DataFrame,
    action_cols: list[str] | None = None,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
) -> pd.DataFrame:
    """
    Previous encounter's sub-action levels, one column per sub-action.

    prev_<col> at encounter t is <col> at the patient's
    encounter t-1, or 'NoPriorHistory' at the patient's first encounter.
    Flagged visits are set to 'Unknown' afterwards by mask_unreliable_history
    (D12a).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after build_action_space.
    action_cols : list[str], optional
        Sub-action columns, in output order. Defaults to ACTION_COLS
        (the 8 drug-level sub-actions, action_metformin ... action_pioglitazone,
        D10). Writes prev_<col> for each (prev_action_metformin ...
        prev_action_pioglitazone).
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
        column contains NaN or values outside STATUS_LEVELS.
    """
    action_cols = ACTION_COLS if action_cols is None else action_cols
    _require_columns(
        df, {patient_col, order_col, *action_cols},
        hint="; run action_space.build_action_space first.",
    )
    for col in action_cols:
        if df[col].isna().any():
            raise ValueError(f"{col} contains NaN; action-space step must fill every row.")
        invalid = set(df[col].astype(object).unique()) - set(STATUS_LEVELS)
        if invalid:
            raise ValueError(f"{col} has values outside {STATUS_LEVELS}: {sorted(map(str, invalid))}")

    def fn(out, grouped):
        new_cols = {}
        for col in action_cols:
            # cast to object so fillna can insert a label outside the input's
            # categories; the first encounter of each patient has no previous row
            prev = (
                out[col].astype(object)
                .groupby(out[patient_col])
                .shift(1)
                .fillna("NoPriorHistory")
            )
            # fixed categories so one-hot encoding yields the same columns on any split
            new_cols[f"prev_{col}"] = pd.Categorical(prev, categories=PREV_ACTION_CATEGORIES)
        return new_cols

    return _per_patient(df, fn, required=action_cols,
                        patient_col=patient_col, order_col=order_col)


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

    Not used in the pipeline (D9: inter-encounter intervals unobserved).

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
    def fn(out, grouped):
        # first encounter has no previous row -> prev is NaN
        prev = grouped[col].shift(1)
        delta = out[col] - prev
        # np.select picks the first matching condition, so order sets the priority
        trend = np.select(
            [prev.isna(), (out[col] == cap) & (prev == cap), delta > 0, delta == 0, delta < 0],
            ["NoPriorHistory", "AtCeiling", "Increasing", "Stable", "Decreasing"],
            default="NoPriorHistory",
        )
        # fixed categories so one-hot encoding yields the same columns on any split
        return {out_col: pd.Categorical(trend, categories=COMORBIDITY_TREND_CATEGORIES)}

    return _per_patient(df, fn, required=[col], no_nan=[col],
                        patient_col=patient_col, order_col=order_col)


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
    'Unknown' is also set on visits with missing_data_flag == 1 by
    mask_unreliable_history (D12b).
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
    _require_columns(df, {patient_col, order_col, label_col})
    if df[label_col].isna().any():
        raise ValueError(f"{label_col} contains NaN.")
    invalid = set(df[label_col].astype(object).unique()) - set(PREV_READMISSION_WINDOW_MAP)
    if invalid:
        raise ValueError(f"{label_col} has values outside {list(PREV_READMISSION_WINDOW_MAP)}: "
                         f"{sorted(map(str, invalid))}")

    def fn(out, grouped):
        # shift(1) so only E_{t-1}'s label is read, never E_t's (reward label);
        # the first encounter has no previous row -> NaN -> 'NoPriorHistory'
        prev_label = out[label_col].astype(object).groupby(out[patient_col]).shift(1)
        gap = prev_label.map(PREV_READMISSION_WINDOW_MAP).fillna("NoPriorHistory")
        # fixed categories so one-hot encoding yields the same columns on any split
        return {out_col: pd.Categorical(gap, categories=PREV_READMISSION_WINDOW_CATEGORIES)}

    return _per_patient(df, fn, required=[label_col],
                        patient_col=patient_col, order_col=order_col)
