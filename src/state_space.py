"""
State-vector column selection for the offline RL formulation.

Config is loaded from configs/preprocess.yaml.
"""

import pandas as pd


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