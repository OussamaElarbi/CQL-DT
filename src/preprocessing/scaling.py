"""
Standardisation of the numeric state features (Phase 6).

This is the only preprocessing step that learns from the data. The scaler
is fit on the train split only and then applied unchanged to train, val
and test, so no validation or test statistics reach the model.

Config is loaded from configs/preprocess.yaml (the 'scale_columns' and
'scaler_path' keys).
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _check_scale_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """Raise KeyError if a column is missing, ValueError if one contains NaN."""
    missing = set(cols) - set(df.columns)
    if missing:
        raise KeyError(f"Scale columns missing from df: {sorted(missing)}")
    has_nan = [col for col in cols if df[col].isna().any()]
    if has_nan:
        raise ValueError(f"Scale columns contain NaN: {has_nan}")


def fit_scaler(train_df: pd.DataFrame, cfg: dict) -> StandardScaler:
    """
    Fit a StandardScaler on the train split's cfg['scale_columns'].

    Never pass val or test here. The fitted scaler is saved to
    cfg['scaler_path']; its column order is kept in
    scaler.feature_names_in_.

    Parameters
    ----------
    train_df : pd.DataFrame
        The train split.
    cfg : dict
        Parsed preprocess.yaml, with 'scale_columns', 'scaler_path',
        'binary_columns' and 'aux_columns' keys.

    Returns
    -------
    StandardScaler
        Scaler fit on train_df[cfg['scale_columns']].

    Raises
    ------
    KeyError
        If a scale column is missing from train_df.
    ValueError
        If a scale column contains NaN, or is a binary or aux column
        (cfg['binary_columns'], cfg['aux_columns']), which are never scaled.
    """
    cols = list(cfg['scale_columns'])
    never_scaled = set(cols) & set(cfg['binary_columns'] + cfg['aux_columns'])
    if never_scaled:
        raise ValueError(f"Binary/aux columns listed in scale_columns: {sorted(never_scaled)}")
    _check_scale_columns(train_df, cols)
    scaler = StandardScaler().fit(train_df[cols])

    path = Path(cfg['scaler_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    return scaler


def scale_features(df: pd.DataFrame, scaler: StandardScaler, cfg: dict) -> pd.DataFrame:
    """
    Standardise cfg['scale_columns'] with an already fitted scaler.

    Only transform is called, never fit, so train, val and test are scaled
    with the same train statistics. Columns are overwritten in place, keeping
    their names and positions.

    Parameters
    ----------
    df : pd.DataFrame
        Any split.
    scaler : StandardScaler
        Scaler returned by fit_scaler.
    cfg : dict
        Parsed preprocess.yaml, with a 'scale_columns' key.

    Returns
    -------
    pd.DataFrame
        Copy of df with the scale columns standardised, as float32.

    Raises
    ------
    KeyError
        If a scale column is missing from df.
    ValueError
        If cfg['scale_columns'] differs from the columns, or column order,
        the scaler was fit on, or a scale column contains NaN.
    """
    cols = list(cfg['scale_columns'])
    fitted = list(getattr(scaler, 'feature_names_in_', []))
    if cols != fitted:
        raise ValueError(f"scale_columns {cols} differ from the scaler's fitted columns {fitted}.")
    _check_scale_columns(df, cols)

    out = df.copy()
    scaled = scaler.transform(out[cols]).astype("float32")
    out[cols] = pd.DataFrame(scaled, index=out.index, columns=cols)
    return out
