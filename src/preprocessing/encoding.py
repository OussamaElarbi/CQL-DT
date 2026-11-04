"""
Categorical encoding of the state and the action (Phase 5).

Nothing here is fit on the data. Admission/discharge codes are grouped with
the config maps, diagnoses with ICD9_GROUPS (based on Strack et al. 2014), and
every one-hot column uses a category list fixed in advance. The admission
groups follow the merged config from diagnostic D5: type 7 (Trauma Center)
is Emergency, and unlisted admission sources fall back to Unknown, so
neither column has an Other level. The same
functions are applied to every split, so all splits get identical columns,
including a column for each level that is absent from a split.

Config is loaded from configs/preprocess.yaml (the 'grouping',
'grouping_fallback', 'categories', 'onehot_columns' and 'action_space'
keys).
"""

import pandas as pd

from src.action_space import PREV_ACTION_COLS
from src.preprocessing.feature_engineering import (
    PREV_ACTION_CATEGORIES,
    PREV_READMISSION_WINDOW_CATEGORIES,
)

# ICD-9 diagnosis groups: Strack et al. (2014), Table 2, with HeartFailure
# (428), RenalFailure (584-586), COPD (490-496) and Septicaemia (038) as
# their own groups (D4), so rewards R11, R13 and R14 are observable in the
# state. Inclusive ranges on the integer part of an ICD-9 code.
# _group_icd9 returns the FIRST label whose ranges contain the code, so
# check order matters: the four specific groups overlap Circulatory,
# Genitourinary, Respiratory and Other by design and are listed first so
# they win. 403/404 (hypertensive kidney disease) stay in Circulatory.
# Any other numeric code, and every V/E code, is 'Other'; a missing code
# ('Unknown' after handle_missing_values) is 'Unknown'.
ICD9_GROUPS = {
    "HeartFailure": [(428, 428)],
    "RenalFailure": [(584, 586)],
    "COPD": [(490, 496)],
    "Septicaemia": [(38, 38)],                  # 038.x, stored as '38' in the raw data
    "Circulatory": [(390, 459), (785, 785)],
    "Respiratory": [(460, 519), (786, 786)],
    "Digestive": [(520, 579), (787, 787)],
    "Diabetes": [(250, 250)],                   # 250.xx
    "Injury": [(800, 999)],
    "Musculoskeletal": [(710, 739)],
    "Genitourinary": [(580, 629), (788, 788)],
    "Neoplasms": [(140, 239)],
}

# label sets produced by feature_engineering.py (a1c_trend and
# comorbidity_trend were dropped from the state, D9)
ENGINEERED_CATEGORIES = {
    "prev_readmission_window": PREV_READMISSION_WINDOW_CATEGORIES,
    **{col: PREV_ACTION_CATEGORIES for col in PREV_ACTION_COLS},
}


def apply_grouping(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Replace raw admission, discharge and diagnosis codes with group labels.

    Each column keeps its name, so cfg['onehot_columns'] is unchanged.

    - Admission/discharge ID columns (keys of cfg['grouping_fallback']) are
      cast to int and looked up in cfg['grouping'][col]. Unlisted or missing
      codes get cfg['grouping_fallback'][col].
    - Diagnosis columns (cfg['grouping']['diag_columns']) are grouped with
      ICD9_GROUPS (_group_icd9).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw codes.
    cfg : dict
        Parsed preprocess.yaml, with 'grouping' and 'grouping_fallback' keys.

    Returns
    -------
    pd.DataFrame
        Copy of df with the grouped columns holding string labels.

    Raises
    ------
    KeyError
        If a grouped column is missing from df.
    ValueError
        If a code is listed in two groups, an ID is not numeric, a diagnosis
        code is not a valid ICD-9 code, or a
        grouped column ends with NaN or a label outside its allowed set.
    """
    labels = grouped_labels(cfg)
    missing = set(labels) - set(df.columns)
    if missing:
        raise KeyError(f"Grouped columns missing from df: {sorted(missing)}")

    out = df.copy()
    for col, fallback in cfg['grouping_fallback'].items():
        out[col] = _group_codes(out[col], cfg['grouping'][col], fallback, col)
    for col in cfg['grouping']['diag_columns']:
        out[col] = _group_diag(out[col], col)

    for col, allowed in labels.items():
        if out[col].isna().any():
            raise ValueError(f"{col} contains NaN after grouping.")
        invalid = set(out[col].unique()) - set(allowed)
        if invalid:
            raise ValueError(f"{col} has labels outside {allowed} after grouping: {sorted(map(str, invalid))}")
    return out


def grouped_labels(cfg: dict) -> dict[str, list[str]]:
    """
    Allowed labels of every grouped column, in one-hot category order.

    ID columns: the group names in config order, then the fallback if it is
    not already a group. Diagnosis columns: the ICD9_GROUPS labels, then
    'Other' and 'Unknown'.
    """
    labels = {
        col: list(dict.fromkeys([*cfg['grouping'][col], fallback]))
        for col, fallback in cfg['grouping_fallback'].items()
    }
    diag_labels = [*ICD9_GROUPS, "Other", "Unknown"]
    for col in cfg['grouping']['diag_columns']:
        labels[col] = diag_labels
    return labels


def _group_codes(series: pd.Series, groups: dict, fallback: str, col: str) -> pd.Series:
    """Map integer codes to their group label; unlisted or missing codes -> fallback."""
    code_to_label = {}
    for label, codes in groups.items():
        for code in codes:
            if int(code) in code_to_label:
                raise ValueError(f"{col}: code {code} is in both {code_to_label[int(code)]} and {label}.")
            code_to_label[int(code)] = label
    try:
        codes = pd.to_numeric(series)                 # IDs may be int or str
    except (ValueError, TypeError) as e:
        raise ValueError(f"{col} has non-numeric codes; was it grouped already?") from e
    return codes.map(code_to_label).fillna(fallback).astype(object)


def _group_diag(series: pd.Series, col: str) -> pd.Series:
    """Group ICD-9 codes with _group_icd9; missing codes -> 'Unknown'."""
    mapping = {}
    for code in series.dropna().unique():             # ~700 unique codes, not ~45k rows
        try:
            mapping[code] = _group_icd9(code)
        except ValueError:
            raise ValueError(f"{col} has an invalid ICD-9 code: {code!r}") from None
    return series.map(mapping).fillna("Unknown").astype(object)


def _group_icd9(code) -> str:
    """
    Group label of one ICD-9 code.

    'Unknown' -> 'Unknown'; V/E codes -> 'Other'; otherwise the integer part
    (428.5 -> 428) is looked up in ICD9_GROUPS's ranges in order, and the first
    matching label is returned, falling back to 'Other'.
    Raises ValueError if the code is not numeric.
    """
    code = str(code).strip()
    if code == "Unknown":
        return "Unknown"
    if code[:1] in ("V", "E"):
        return "Other"
    x = int(float(code))
    for label, ranges in ICD9_GROUPS.items():
        if any(lo <= x <= hi for lo, hi in ranges):
            return label
    return "Other"


def group_icd9(code) -> str:
    """Public entry point to _group_icd9, used by src.rewards (D4 groups)."""
    return _group_icd9(code)


def get_category_lists(cfg: dict) -> dict[str, list[str]]:
    """
    Fixed one-hot category list for every column in cfg['onehot_columns'].

    Grouped columns use grouped_labels, engineered columns use
    ENGINEERED_CATEGORIES, and the remaining raw columns use
    cfg['categories'].

    Returns
    -------
    dict[str, list[str]]
        Column -> category list, in cfg['onehot_columns'] order.

    Raises
    ------
    KeyError
        If a one-hot column has no category list.
    ValueError
        If cfg['categories'] redefines a grouped or engineered column.
    """
    derived = {**grouped_labels(cfg), **ENGINEERED_CATEGORIES}
    redefined = set(cfg['categories']) & set(derived)
    if redefined:
        raise ValueError(f"cfg['categories'] redefines derived category lists: {sorted(redefined)}")
    cats = {**derived, **cfg['categories']}

    missing = set(cfg['onehot_columns']) - set(cats)
    if missing:
        raise KeyError(f"One-hot columns without a category list: {sorted(missing)}")
    return {col: list(cats[col]) for col in cfg['onehot_columns']}


def _onehot(df: pd.DataFrame, col: str, categories: list) -> pd.DataFrame:
    """One int8 column <col>__<level> per category, in category order."""
    values = df[col].astype(object)
    if values.isna().any():
        raise ValueError(f"{col} contains NaN.")
    # pd.Categorical would turn an unlisted value into NaN, i.e. an all-zero row
    invalid = set(values.unique()) - set(categories)
    if invalid:
        raise ValueError(f"{col} has values outside its category list {categories}: {sorted(map(str, invalid))}")
    cat = pd.Series(pd.Categorical(values, categories=categories), index=df.index)
    return pd.get_dummies(cat, prefix=col, prefix_sep="__", dtype="int8")


def onehot_encode_state(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encode the categorical state columns with fixed category lists.

    Every level gets a column (no drop_first): the Q-network is unaffected
    by collinearity, and a full set of levels is easier to interpret.
    cfg['scale_columns'] are left unscaled for Phase 6.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe after apply_grouping.
    cfg : dict
        Parsed preprocess.yaml, with 'onehot_columns', 'categories',
        'grouping' and 'grouping_fallback' keys.

    Returns
    -------
    pd.DataFrame
        Copy of df with the cfg['onehot_columns'] source columns replaced by
        int8 indicator columns, appended at the end.
    list[str]
        The indicator column names (<col>__<level>), in config column order
        then category order. Identical for every split.

    Raises
    ------
    KeyError
        If a one-hot column is missing from df or has no category list.
    ValueError
        If a one-hot column contains NaN or a value outside its category list.
    """
    cats = get_category_lists(cfg)
    missing = set(cats) - set(df.columns)
    if missing:
        raise KeyError(f"One-hot columns missing from df: {sorted(missing)}")

    dummies = [_onehot(df, col, levels) for col, levels in cats.items()]
    out = pd.concat([df.drop(columns=list(cats)), *dummies], axis=1)
    return out, [name for d in dummies for name in d.columns]


def encode_actions(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encode the eight drug-level sub-action columns built by build_action_space (D10).

    Each sub-action gets one int8 column per level in
    cfg['action_space']['status_levels'] (8 x 4 = 32 columns). The
    categorical action_<name> columns are kept, so the joint action index
    for a standard discrete CQL can still be derived without re-running
    the pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the action_<name> columns.
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key.

    Returns
    -------
    pd.DataFrame
        Copy of df with the indicator columns action_<name>__<level>
        appended.
    list[str]
        The 32 indicator column names, in sub-action order then level order.

    Raises
    ------
    KeyError
        If an action column is missing from df.
    ValueError
        If an action column contains NaN or a value outside status_levels,
        or a row does not have exactly one 1 per sub-action.
    """
    acfg = cfg['action_space']
    action_cols = list(acfg['sub_actions'])
    missing = set(action_cols) - set(df.columns)
    if missing:
        raise KeyError(f"Action columns missing from df: {sorted(missing)}")

    encoded = pd.concat([_onehot(df, col, acfg['status_levels']) for col in action_cols], axis=1)
    bad_rows = (encoded.sum(axis=1) != len(action_cols)).sum()
    if bad_rows:
        raise ValueError(f"{bad_rows} rows do not have exactly one level per sub-action.")
    return pd.concat([df, encoded], axis=1), list(encoded.columns)
