"""
End-of-pipeline checks on the encoded and scaled splits (after Phase 6).

Config is loaded from configs/preprocess.yaml.
"""

import pandas as pd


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

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        Split name -> dataframe, e.g. {'train': ..., 'val': ..., 'test': ...}.
    state_cols, action_cols : list[str]
        Final state and action feature names.
    cfg : dict
        Parsed preprocess.yaml, with 'scale_columns', 'state_exclude',
        'split' and 'min_encounters_per_patient' keys.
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

    excluded = {col for group in cfg['state_exclude'] for col in group}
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

    print(f"Final checks passed: {len(state_cols)} state features, {len(action_cols)} action "
          f"indicators, {len(reference)} columns per split.")
