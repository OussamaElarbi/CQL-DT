"""
Pipeline checks: cohort rules before the split, and end-of-pipeline checks
on the encoded and scaled splits (after Phase 6).

Config is loaded from configs/preprocess.yaml.
"""

import pandas as pd

from src.action_space import PREV_ACTION_COLS
from src.preprocessing.filtering import type1_only_encounters

# diagnosis groups split out of Strack et al. (2014) for the rewards (D4)
REWARD_DIAG_GROUPS = ["HeartFailure", "RenalFailure", "COPD", "Septicaemia"]
# engineered features removed from the state (D9)
DROPPED_FEATURE_PREFIXES = ("a1c_trend", "comorbidity_trend")
FLAG_COLUMNS = ["is_first_visit", "missing_data_flag", "regimen_change_flag"]


def check_cohort_rules(df: pd.DataFrame, cfg: dict) -> None:
    """
    Check the cohort exclusions and data-quality flags before the split.

    Run after feature_engineering.add_data_quality_flags and before
    build_action_space, while the raw diagnosis codes and drug columns are
    still present.

    - No encounter is type-1-only (D1, encounter level), recomputed with
      filtering.type1_only_encounters.
    - If cfg['include']['primary_diagnosis_diabetes'] (D24), every diag_1
      is a 250.xx code.
    - is_first_visit, missing_data_flag and regimen_change_flag are in
      {0, 1}, and both flags are 0 whenever is_first_visit is 1.
    - missing_data_flag and regimen_change_flag are never both 1 (D5
      revised).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level cohort with the raw diagnosis codes, the raw drug
        columns and the flag columns.
    cfg : dict
        Parsed preprocess.yaml, with 'exclude', 'include' and 'grouping'
        keys.

    Raises
    ------
    ValueError
        If any check fails.
    """
    bad = type1_only_encounters(df, cfg)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} type-1-only encounters remain (D1).")
    if cfg['include']['primary_diagnosis_diabetes']:
        not_dm = ~df['diag_1'].astype(str).str.match(r'^250(\.|$)')
        if not_dm.any():
            raise ValueError(f"{int(not_dm.sum())} encounters have a diag_1 that is not 250.xx (D24).")

    for col in FLAG_COLUMNS:
        invalid = set(df[col].unique()) - {0, 1}
        if invalid:
            raise ValueError(f"{col} has values outside {{0, 1}}: {sorted(invalid)}")
    first = df['is_first_visit'] == 1
    flagged_first = int((first & ((df['missing_data_flag'] == 1) | (df['regimen_change_flag'] == 1))).sum())
    if flagged_first:
        raise ValueError(f"{flagged_first} first visits have a data-quality flag set.")
    both = int(((df['missing_data_flag'] == 1) & (df['regimen_change_flag'] == 1)).sum())
    if both:
        raise ValueError(f"{both} visits have both missing_data_flag and regimen_change_flag set (D5 revised).")

    print(f"Cohort checks passed: {len(df)} encounters, {df['patient_nbr'].nunique()} patients.")


def check_history_masking(df: pd.DataFrame, cfg: dict) -> None:
    """
    Check the history masking of flagged visits (D12).

    Run after feature_engineering.add_temporal_features, on the cohort
    before the split. 'Unknown' is cfg['history_masking']['value'].

    - Rows with missing_data_flag or regimen_change_flag: every
      prev_action_* is 'Unknown' (D12a).
    - Rows with missing_data_flag: prev_readmission_window is 'Unknown'
      (D12b).
    - Rows with no flag: no prev_action_* is 'Unknown', so 'Unknown' only
      comes from masking.
    - Rows with is_first_visit == 1: every prev_action_* and
      prev_readmission_window is 'NoPriorHistory'.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level cohort with the flag columns, PREV_ACTION_COLS and
        prev_readmission_window.
    cfg : dict
        Parsed preprocess.yaml, with a 'history_masking' key.

    Raises
    ------
    ValueError
        If any check fails.
    """
    value = cfg['history_masking']['value']
    prev_action = df[PREV_ACTION_COLS].astype(object)
    missing = df['missing_data_flag'] == 1
    flagged = missing | (df['regimen_change_flag'] == 1)
    first = df['is_first_visit'] == 1

    checks = {
        f"flagged rows with a prev_action_* not {value!r}": flagged & prev_action.ne(value).any(axis=1),
        f"missing_data_flag rows with prev_readmission_window not {value!r}":
            missing & df['prev_readmission_window'].astype(object).ne(value),
        f"unflagged rows with a prev_action_* == {value!r}": ~flagged & prev_action.eq(value).any(axis=1),
        "first visits with history not 'NoPriorHistory'":
            first & (prev_action.ne("NoPriorHistory").any(axis=1)
                     | df['prev_readmission_window'].astype(object).ne("NoPriorHistory")),
    }
    for name, bad in checks.items():
        if bad.any():
            raise ValueError(f"{int(bad.sum())} {name}.")

    print(f"History masking checks passed: {int(flagged.sum())} flagged visits masked "
          f"({int(missing.sum())} with missing_data_flag).")


def check_final_splits(splits: dict[str, pd.DataFrame], state_cols: list[str],
                       action_cols: list[str], cfg: dict, tol: float = 1e-3) -> None:
    """
    Check that the splits are ready to build transitions from.

    - All splits have identical columns in identical order.
    - No NaN in state_cols or action_cols in any split.
    - train[cfg['scale_columns']] has mean ~0 and std ~1 (population std,
      as StandardScaler). Val/test are not checked: they are scaled with
      train statistics, so they are not expected to be exactly 0/1.
    - No state column is an action column (action_*; prev_action_* is
      allowed) or is listed in cfg['state_exclude'] (identifiers, the
      readmitted label, the action).
    - The patient sets of the splits are pairwise disjoint.
    - Every patient has at least cfg['min_encounters_per_patient']
      encounters in its split (needed to form a transition).
    - cfg['aux_columns'] (change, is_first_visit) are in every split and
      not in state_cols (D6).
    - diag_{1,2,3}__<group> exists for every REWARD_DIAG_GROUPS group (D4).
    - No column starting with a DROPPED_FEATURE_PREFIXES prefix is in a
      split or in state_cols (D9).
    - prev_action_<drug>__Unknown is in state_cols for every drug (D12a).

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        Split name -> dataframe, e.g. {'train': ..., 'val': ..., 'test': ...}.
    state_cols, action_cols : list[str]
        Final state and action feature names.
    cfg : dict
        Parsed preprocess.yaml, with 'scale_columns', 'state_exclude',
        'aux_columns', 'grouping', 'split' and 'min_encounters_per_patient'
        keys.
    tol : float, default 1e-3
        Absolute tolerance for the train mean/std check (the scaled columns
        are float32).

    Raises
    ------
    ValueError
        If any check fails.
    """
    names = list(splits)
    reference = list(splits[names[0]].columns)
    for name in names[1:]:
        if list(splits[name].columns) != reference:
            raise ValueError(f"{name} columns differ from {names[0]} columns.")

    for name, split in splits.items():
        nan_cols = [col for col in state_cols + action_cols if split[col].isna().any()]
        if nan_cols:
            raise ValueError(f"{name} has NaN in: {nan_cols}")

    train_scaled = splits['train'][cfg['scale_columns']].astype("float64")
    means = train_scaled.mean()
    stds = train_scaled.std(ddof=0)
    off = means.index[(means.abs() > tol) | ((stds - 1).abs() > tol)]
    if len(off):
        raise ValueError(f"train scale columns not standardised: {list(off)}\n"
                         f"mean:\n{means[off]}\nstd:\n{stds[off]}")

    excluded = {col for group in cfg['state_exclude'] for col in group} | set(cfg['aux_columns'])
    leaked = [col for col in state_cols if col.startswith("action_") or col in excluded]
    if leaked:
        raise ValueError(f"Action, label or identifier columns in the state: {leaked}")

    group_by = cfg['split']['group_by']
    patient_sets = {name: set(split[group_by]) for name, split in splits.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if patient_sets[a] & patient_sets[b]:
                raise ValueError(f"{a} and {b} share patients.")

    min_enc = cfg['min_encounters_per_patient']
    for name, split in splits.items():
        counts = split[group_by].value_counts()
        short = counts[counts < min_enc]
        if len(short):
            raise ValueError(f"{name}: {len(short)} patients have fewer than {min_enc} encounters.")

    missing_aux = set(cfg['aux_columns']) - set(reference)
    if missing_aux:
        raise ValueError(f"Aux columns missing from the splits: {sorted(missing_aux)}")

    diag_cols = [f"{col}__{group}" for col in cfg['grouping']['diag_columns']
                 for group in REWARD_DIAG_GROUPS]
    missing_diag = [col for col in diag_cols if col not in reference]
    if missing_diag:
        raise ValueError(f"Diagnosis group columns missing from the splits: {missing_diag}")

    stale = [col for col in reference + list(state_cols) if col.startswith(DROPPED_FEATURE_PREFIXES)]
    if stale:
        raise ValueError(f"Dropped features (D9) still present: {sorted(set(stale))}")

    unknown_cols = [f"{col}__{cfg['history_masking']['value']}" for col in PREV_ACTION_COLS]
    missing_unknown = [col for col in unknown_cols if col not in state_cols]
    if missing_unknown:
        raise ValueError(f"History-masking columns (D12a) missing from the state: {missing_unknown}")

    print(f"Final checks passed: {len(state_cols)} state features, {len(action_cols)} action "
          f"indicators, {len(reference)} columns per split.")
