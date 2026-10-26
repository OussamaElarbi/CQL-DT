"""
Action space construction for the diabetic readmission dataset (Thesis Eq. 3.24-3.28).

Each encounter's medication statuses are grouped into five sub-actions
(a_1..a_5 in the thesis), stored as the action_<name> columns. The output
is status LABELS only; numeric encoding happens in a later phase.

Config is loaded from configs/preprocess.yaml (the 'action_space' key).
"""

import pandas as pd

# Mirrors cfg['action_space']; Used by feature engineering, which needs the names before any cfg is passed.
STATUS_LEVELS = ["No", "Down", "Steady", "Up"]
ACTION_COLS = [
    "action_metformin",                 # a_1
    "action_insulin",                   # a_2
    "action_repaglinide",               # a_3
    "action_sulfonylureas",             # a_4
    "action_thiazolidinediones",        # a_5
]
PREV_ACTION_COLS = [f"prev_{col}" for col in ACTION_COLS]


def drop_excluded_medications(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Drop the medications excluded by Section 3.4.5, Table 3.9.

    Table 3.9 medications (cfg['drop_medications'], name -> reason) have
    zero or near-zero variance (< 1% of encounters with any non-'No'
    value), were withdrawn from the market (troglitazone, Graham et al.
    2003) or are obsolete under ADA 2008 (tolbutamide). They give the agent
    no learnable signal and would inflate the action space.

    The state-only drops (change, diabetesMed) live in
    `src.state_space.drop_non_state_columns`.

    cfg['kept_medications'] and the keys of cfg['drop_medications'] must
    partition cfg['raw_drug_columns'] exactly (23 names, no overlap, none
    missing), so every raw drug column is either kept or dropped on purpose.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after `handle_missing_values`.
    cfg : dict
        Parsed preprocess.yaml, with 'drop_medications', 'kept_medications'
        and 'raw_drug_columns' keys.

    Returns
    -------
    pd.DataFrame
        Copy of df without the dropped medication columns.

    Raises
    ------
    ValueError
        If kept_medications and drop_medications do not partition
        raw_drug_columns.
    KeyError
        If any column to drop is missing from df.
    """
    raw = cfg['raw_drug_columns']
    kept = cfg['kept_medications']
    dropped = list(cfg['drop_medications'])

    problems = []
    for name, cols in [('raw_drug_columns', raw), ('kept_medications', kept)]:
        dupes = sorted({c for c in cols if cols.count(c) > 1})
        if dupes:
            problems.append(f"duplicates in {name}: {dupes}")
    overlap = sorted(set(kept) & set(dropped))
    if overlap:
        problems.append(f"in both kept_medications and drop_medications: {overlap}")
    unclassified = sorted(set(raw) - set(kept) - set(dropped))
    if unclassified:
        problems.append(f"in raw_drug_columns but neither kept nor dropped: {unclassified}")
    unknown = sorted((set(kept) | set(dropped)) - set(raw))
    if unknown:
        problems.append(f"kept/dropped but not in raw_drug_columns: {unknown}")
    if problems:
        raise ValueError("Medication config mismatch: " + "; ".join(problems))

    # Table 3.9: zero/near-zero variance, withdrawn, obsolete
    missing = set(dropped) - set(df.columns)
    if missing:
        raise KeyError(f"Columns to drop missing from df: {sorted(missing)}")

    return df.drop(columns=dropped)


def _validate_drugs(df: pd.DataFrame, cfg: dict) -> None:
    """Raise ValueError if a drug column is missing or holds values outside status_levels."""
    acfg = cfg['action_space']
    drug_cols = [d for drugs in acfg['sub_actions'].values() for d in drugs]
    missing = set(drug_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required drug columns: {sorted(missing)}")
    for col in drug_cols:
        if df[col].isna().any():
            raise ValueError(f"{col} contains NaN.")
        invalid = set(df[col].astype(object).unique()) - set(acfg['status_levels'])
        if invalid:
            raise ValueError(f"{col} has values outside {acfg['status_levels']}: {sorted(map(str, invalid))}")


def build_action_space(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Build the five grouped sub-action columns (Eq. 3.24-3.28).

    - Single-drug sub-actions copy the drug's status label.
    - Drug-class sub-actions (sulfonylureas, thiazolidinediones) take the
      status of the drug with the highest grouping_priority, pi() in
      Eq. 3.27/3.28: No (0) < Steady (1) < Down (2) < Up (3).

    The priority differs from the plain ordinal dose scale
    (No < Down < Steady < Up) on purpose. Under the ordinal max, one drug
    held Steady masks another drug of the same class being titrated Down,
    and the class reads as unchanged. The sub-action should record whether
    the clinician adjusted the class, so any adjustment (Down or Up)
    outranks no adjustment (Steady). Up wins a within-class Up/Down
    conflict. pi() is used only inside the group max; the output keeps the
    ordinal status_levels as its categories.

    After filtering.exclude_same_class_concurrent (D2) no encounter has
    more than one active (non-"No") drug in a class, so the max() only
    selects that single drug and no within-class conflict remains. This is
    checked: a class with two active drugs raises.

    Raw medication statuses are fully represented by the action_* columns
    (and later prev_action_*). They are dropped here, by the only function
    that consumes them, so they cannot reach the state or the encoder.
    No joint action id or numeric column is created.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe containing every drug column listed in
        cfg['action_space']['sub_actions'], with values in status_levels.
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key holding
        'status_levels', 'grouping_priority' and 'sub_actions', and a
        'kept_medications' key listing the raw drug columns to drop.

    Returns
    -------
    pd.DataFrame
        Copy of df with the 8 raw medication columns
        (cfg['kept_medications']) removed and the 5 categorical action_*
        columns added, in cfg['action_space']['sub_actions'] order, over
        status_levels.

    Raises
    ------
    ValueError
        If a drug column is missing, contains NaN, or has values outside
        status_levels, or an encounter has more than one active drug in a
        class (exclude_same_class_concurrent did not run).
    """
    _validate_drugs(df, cfg)
    acfg = cfg['action_space']
    for col, drugs in acfg['sub_actions'].items():
        n_multi = int((df[drugs].ne("No").sum(axis=1) > 1).sum())
        if n_multi:
            raise ValueError(f"{col}: {n_multi} encounters have more than one active drug; "
                             "run filtering.exclude_same_class_concurrent first.")
    priority = acfg['grouping_priority']
    label = {p: status for status, p in priority.items()}

    out = df.copy()
    # computed per encounter E_t, no lag, so row order is irrelevant
    for col, drugs in acfg['sub_actions'].items():
        if len(drugs) == 1:
            status = out[drugs[0]].astype(object)
        else:
            status = out[drugs].apply(lambda s: s.astype(object).map(priority)).max(axis=1).map(label)
        # fixed categories so later encoding yields the same columns on any split
        out[col] = pd.Categorical(status, categories=acfg['status_levels'])
    # raw statuses now live in action_*; dropping them here keeps them out
    # of the state and the encoder
    return out.drop(columns=cfg['kept_medications'])


def get_action_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """
    Columns that make up the action a_t (Eq. 3.20-3.28), in sub-action order.

    The five action_<name> columns (a_1..a_5) are the clinician's decision at
    encounter E_t. Raises if any of them is configured as a state feature,
    since the state must not contain the action it is used to choose.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe after build_action_space.
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key ('sub_actions',
        'status_levels') and 'onehot_columns', 'scale_columns' and
        'binary_columns' keys.

    Returns
    -------
    list[str]
        The keys of cfg['action_space']['sub_actions'], i.e. ACTION_COLS.

    Raises
    ------
    KeyError
        If any action column is missing from df.
    ValueError
        If the configured sub-actions differ from ACTION_COLS, an action
        column is configured as a state feature, or an action column holds
        NaN or values outside status_levels.
    """
    acfg = cfg['action_space']
    wanted = list(acfg['sub_actions'])

    if wanted != ACTION_COLS:
        raise ValueError(f"cfg sub_actions {wanted} differ from ACTION_COLS {ACTION_COLS}.")

    missing = set(wanted) - set(df.columns)
    if missing:
        raise KeyError(f"Action columns missing from df: {sorted(missing)}")

    leaked = set(wanted) & set(cfg['onehot_columns'] + cfg['scale_columns'] + cfg['binary_columns'])
    if leaked:
        raise ValueError(f"Action columns configured as state features: {sorted(leaked)}")

    for col in wanted:
        if df[col].isna().any():
            raise ValueError(f"{col} contains NaN.")
        invalid = set(df[col].astype(object).unique()) - set(acfg['status_levels'])
        if invalid:
            raise ValueError(f"{col} has values outside {acfg['status_levels']}: {sorted(map(str, invalid))}")

    return wanted


def report_grouping_conflicts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Print, per drug-class sub-action, how often the grouping rule matters.

    Kept as a check: after filtering.exclude_same_class_concurrent (D2)
    every count is 0.

    - down_masked_by_steady: a Down and a Steady (and no Up) in the same
      encounter. φ (grouping_priority) resolves these to Down; the count is
      how many encounters a plain ordinal max would have hidden as Steady.
    - up_and_down: an Up and a Down in the same encounter, resolved as Up.

    df is not modified.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw drug columns.
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key.

    Returns
    -------
    pd.DataFrame
        One row per multi-drug sub-action, columns down_masked_by_steady
        and up_and_down.

    Raises
    ------
    ValueError
        As for build_action_space.
    """
    _validate_drugs(df, cfg)
    rows = {}
    for col, drugs in cfg['action_space']['sub_actions'].items():
        if len(drugs) == 1:
            continue
        has = {s: df[drugs].eq(s).any(axis=1) for s in ("Down", "Steady", "Up")}
        rows[col] = {
            "down_masked_by_steady": int((has["Down"] & has["Steady"] & ~has["Up"]).sum()),
            "up_and_down": int((has["Up"] & has["Down"]).sum()),
        }
    counts = pd.DataFrame.from_dict(rows, orient="index")
    print("Within-class grouping conflicts (encounters; down_masked_by_steady is "
          f"resolved to Down by φ):\n{counts.to_string()}")
    return counts
