"""
Diagnosis-group flags for the reward rules.

Codes are grouped with encoding.group_icd9, the grouping used for the state
(D4), so a rule and the network see the same diagnosis groups.
"""

import pandas as pd

from src.preprocessing.encoding import ICD9_GROUPS, group_icd9


def diag_group_flags(df: pd.DataFrame, diag_columns: list[str], groups: list[str]) -> pd.Series:
    """
    True where any diagnosis column falls in one of groups.

    Each unique code is grouped once with group_icd9 (as
    encoding._group_diag does). A missing code is 'Unknown', and 'Unknown'
    is never in a group.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with raw ICD-9 codes in diag_columns.
    diag_columns : list[str]
        Diagnosis columns, e.g. [diag_1, diag_2, diag_3].
    groups : list[str]
        Group labels, keys of encoding.ICD9_GROUPS (e.g. ['HeartFailure']).

    Returns
    -------
    pd.Series
        Boolean, aligned with df.

    Raises
    ------
    KeyError
        If a diagnosis column is missing.
    ValueError
        If a group is not in ICD9_GROUPS, or a code is not a valid ICD-9 code.
    """
    unknown_groups = set(groups) - set(ICD9_GROUPS)
    if unknown_groups:
        raise ValueError(f"Not ICD9_GROUPS labels: {sorted(unknown_groups)}")
    missing = set(diag_columns) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    flags = pd.Series(False, index=df.index)
    for col in diag_columns:
        codes = df[col].astype(object).fillna("Unknown")
        mapping = {}
        for code in codes.unique():                   # ~700 unique codes, not ~40k rows
            try:
                mapping[code] = group_icd9(code)
            except ValueError:
                raise ValueError(f"{col} has an invalid ICD-9 code: {code!r}") from None
        flags |= codes.map(mapping).isin(groups)
    return flags
