"""
Action space construction for the diabetic readmission dataset (Thesis Eq. 3.20-3.28).

Each encounter's medication changes are grouped into five sub-actions
(a_1..a_5 in the thesis), stored as the action_<name> columns and combined
into one discrete action_id. Thesis symbols stay in the thesis; column
names are derived from ACTION_NAMES.
"""

import numpy as np
import pandas as pd

RANK = {"No": 0, "Down": 1, "Steady": 2, "Up": 3}
LABEL = {v: k for k, v in RANK.items()}
ACTION_LEVELS = list(RANK)                                  # ordered by rank

# sub-action name -> source drug columns; groups with >1 drug collapse via
# max rank. This is the single definition of the sub-action names: dict order
# is a_1..a_5 (thesis) and the base-4 digit order of action_id.
SUB_ACTION_DRUGS = {
    "metformin": ["metformin"],                                         # a_1
    "insulin": ["insulin"],                                             # a_2
    "repaglinide": ["repaglinide"],                                     # a_3
    "sulfonylureas": ["glimepiride", "glyburide", "glipizide"],         # a_4
    "thiazolidinediones": ["rosiglitazone", "pioglitazone"],            # a_5
}
ACTION_NAMES = list(SUB_ACTION_DRUGS)
ACTION_PREFIX = "action_"
PREV_ACTION_PREFIX = "prev_action_"
ACTION_COLS = [f"{ACTION_PREFIX}{name}" for name in ACTION_NAMES]
PREV_ACTION_COLS = [f"{PREV_ACTION_PREFIX}{name}" for name in ACTION_NAMES]
N_ACTIONS = len(RANK) ** len(SUB_ACTION_DRUGS)              # 4**5 = 1024


def build_action_space(
    df: pd.DataFrame,
    sub_action_drugs: dict[str, list[str]] | None = None,
    out_col: str = "action_id",
) -> pd.DataFrame:
    """
    Build the grouped sub-action columns and the joint action_id (Eq. 3.20-3.28).

    One column action_<name> is added per sub-action in sub_action_drugs
    (a_1..a_5 in the thesis map to ACTION_COLS, in order).

    - Each sub-action takes one level from ACTION_LEVELS, ordered by RANK
      ('No' < 'Down' < 'Steady' < 'Up').
    - Sub-actions covering more than one drug (sulfonylureas, TZDs) take the
      highest-ranked level across their drugs.
    - action_id encodes the sub-actions as a base-4 number, in
      sub_action_drugs order, with the first (a_1, metformin) as the least
      significant digit; with the default grouping this gives
      N_ACTIONS = 4**5 = 1024 joint actions.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe containing every drug column listed in
        sub_action_drugs, with values in ACTION_LEVELS.
    sub_action_drugs : dict[str, list[str]], optional
        Sub-action name -> source drug columns. Defaults to SUB_ACTION_DRUGS.
        Output columns are named action_<name>.
    out_col : str, default 'action_id'
        Name of the joint action column.

    Returns
    -------
    pd.DataFrame
        Copy of df with one categorical action_<name> column per sub-action
        and an int64 out_col column.

    Raises
    ------
    KeyError
        If any drug column is missing from df.
    ValueError
        If a drug column has values outside ACTION_LEVELS (including NaN).
    """
    sub_action_drugs = SUB_ACTION_DRUGS if sub_action_drugs is None else sub_action_drugs
    drug_cols = [c for cols in sub_action_drugs.values() for c in cols]
    missing = set(drug_cols) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required drug columns: {sorted(missing)}")
    for col in drug_cols:
        # NaN is not a RANK key, so it is reported here too
        invalid = set(df[col].astype(object).unique()) - set(RANK)
        if invalid:
            raise ValueError(f"{col} has values outside {ACTION_LEVELS}: {sorted(map(str, invalid))}")

    out = df.copy()
    action_id = np.zeros(len(out), dtype=np.int64)
    # computed per encounter E_t, no lag, so row order is irrelevant
    for j, (name, cols) in enumerate(sub_action_drugs.items()):
        rank = out[cols].apply(lambda s: s.astype(object).map(RANK)).max(axis=1).astype(int)
        # fixed categories so one-hot encoding yields the same columns on any split
        out[f"{ACTION_PREFIX}{name}"] = pd.Categorical(rank.map(LABEL), categories=ACTION_LEVELS)
        action_id += rank.to_numpy() * len(RANK) ** j       # base-4 digit j (first sub-action least significant)
    out[out_col] = action_id

    return out
