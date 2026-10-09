"""
State-vector column selection for the offline RL formulation.

Config is loaded from configs/preprocess.yaml.
"""

import pandas as pd


def drop_non_state_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Drop columns that describe the current action a_t (Section 3.4.5, Table 3.9).

    The cfg['drop_non_state'] columns are recorded DURING the current
    encounter and reveal the clinician's decision a_t:

    - change and diabetesMed summarise medication activity in the
      encounter, so they are part of the action. In the state they would
      leak the action; in the action space they duplicate the grouped
      sub-actions. Dropped from both.
    - num_medications counts the distinct medications the clinician
      prescribed or administered in the encounter. It leaks how many drugs
      were prescribed, which is part of the action being learned, so it is
      dropped from the state.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe.
    cfg : dict
        Parsed preprocess.yaml, with a 'drop_non_state' key.

    Returns
    -------
    pd.DataFrame
        Copy of df without the cfg['drop_non_state'] columns.

    Raises
    ------
    KeyError
        If any column to drop is missing from df.
    """
    to_drop = cfg['drop_non_state']
    missing = set(to_drop) - set(df.columns)
    if missing:
        raise KeyError(f"Columns to drop missing from df: {sorted(missing)}")

    return df.drop(columns=to_drop)


def get_state_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """
    Columns allowed into the state vector (before encoding/scaling).

    Everything describing the current action (a_t), the reward label, or
    identifiers is excluded. Raises if any of them would leak into the state.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe after feature engineering.
    cfg : dict
        Parsed preprocess.yaml, with 'state_exclude' (a list of column
        groups), 'onehot_columns' and 'scale_columns' keys.

    Returns
    -------
    list[str]
        cfg['onehot_columns'] followed by cfg['scale_columns'].

    Raises
    ------
    KeyError
        If any configured state column is missing from df.
    ValueError
        If a configured state column appears in cfg['state_exclude'].
    """
    excluded = {col for group in cfg['state_exclude'] for col in group}
    wanted = cfg['onehot_columns'] + cfg['scale_columns']

    missing = set(wanted) - set(df.columns)
    if missing:
        raise KeyError(f"State columns missing from df: {sorted(missing)}")

    leaked = set(wanted) & excluded
    if leaked:
        raise ValueError(f"Excluded columns configured as state features: {sorted(leaked)}")

    return wanted