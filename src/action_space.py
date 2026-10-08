"""
Action space construction for the diabetic readmission dataset (Thesis Eq. 3.24-3.28).

Each encounter's medication statuses are grouped into five sub-actions
(a_1..a_5 in the thesis), stored as the action_<name> columns. The output
is status LABELS only; numeric encoding happens in a later phase.

Config is loaded from configs/preprocess.yaml (the 'action_space' key).
"""

import pandas as pd

# Mirrors cfg['action_space']; tests check the two stay in sync. Used by
# feature engineering, which needs the names before any cfg is passed.
STATUS_LEVELS = ["No", "Down", "Steady", "Up"]
ACTION_COLS = [
    "action_metformin",                 # a_1
    "action_insulin",                   # a_2
    "action_repaglinide",               # a_3
    "action_sulfonylureas",             # a_4
    "action_thiazolidinediones",        # a_5
]
PREV_ACTION_COLS = [f"prev_{col}" for col in ACTION_COLS]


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
        status_levels.
    """
    _validate_drugs(df, cfg)
    acfg = cfg['action_space']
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


def report_grouping_conflicts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Print, per drug-class sub-action, how often the grouping rule matters.

    - down_masked_by_steady: a Down and a Steady (and no Up) in the same
      encounter. A plain ordinal max returns Steady; grouping_priority
      keeps Down.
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
    print(f"Within-class grouping conflicts (encounters):\n{counts.to_string()}")
    return counts
