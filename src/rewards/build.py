"""
Reward table for the Phase 3 cohort (D13): build, check and summarise.

Rewards are computed from preprocessed_data.csv (before encoding) and kept
in a separate file keyed by encounter_id, so a rule or Tier-2 change never
requires re-running preprocessing. λ is applied at training time (D16).

Config is loaded from configs/reward.yaml, plus kept_medications,
drug_classes and grouping.diag_columns from configs/preprocess.yaml.
"""

import numpy as np
import pandas as pd

from src.rewards.tier1 import (
    LINKED_POSITIVE_RULES,
    LINKED_RULES,
    RULE_VALUES,
    _linked,
    compute_tier1,
)
from src.rewards.tier2 import compute_tier2


def rule_config(reward_cfg: dict, preprocess_cfg: dict) -> dict:
    """Reward config plus kept_medications, drug_classes and diag_columns from preprocess.yaml."""
    return {**reward_cfg,
            'kept_medications': list(preprocess_cfg['kept_medications']),
            'drug_classes': preprocess_cfg['drug_classes'],
            'diag_columns': list(preprocess_cfg['grouping']['diag_columns'])}


def build_rewards(cohort: pd.DataFrame, reward_cfg: dict, preprocess_cfg: dict) -> pd.DataFrame:
    """
    Tier-1 and Tier-2 rewards for every cohort visit.

    Parameters
    ----------
    cohort : pd.DataFrame
        Phase 3 cohort (preprocessed_data.csv), read so that 'None' stays a
        string.
    reward_cfg : dict
        Parsed reward.yaml.
    preprocess_cfg : dict
        Parsed preprocess.yaml.

    Returns
    -------
    pd.DataFrame
        encounter_id, patient_nbr, the Tier-1 columns
        (tier1.compute_tier1), then the tier2_<variant> columns, in cohort
        row order with a fresh RangeIndex.
    """
    cfg = rule_config(reward_cfg, preprocess_cfg)
    tier1 = compute_tier1(cohort, cfg)
    tier2 = compute_tier2(cohort['readmitted'], cfg)
    return pd.concat([cohort[['encounter_id', 'patient_nbr']], tier1, tier2],
                     axis=1).reset_index(drop=True)


def check_rewards(rewards: pd.DataFrame, cohort: pd.DataFrame, reward_cfg: dict) -> None:
    """
    Check the reward table against the cohort.

    1. One row per cohort encounter_id, no duplicates.
    2. No NaN.
    3. Every <rule>__<drug> value is in tier1.RULE_VALUES[rule]: R07
       {0, 1}; R13, R14 {-1, 0, 1}; all others {-1, 0}.
    4. tier1 == sum of the rule totals == sum of tier1__<drug>, and each
       rule total == sum of its drug columns.
    5. R12, R15p and the +1 branch of R13/R14 are 0 on every non-linked
       visit (D17).
    6. R07 and R17__insulin are never both non-zero on one visit.
    7. Every tier2_* lies in [-1, 1], with max |value| exactly 1.

    Parameters
    ----------
    rewards : pd.DataFrame
        Output of build_rewards.
    cohort : pd.DataFrame
        The cohort rewards was built from.
    reward_cfg : dict
        Parsed reward.yaml.

    Raises
    ------
    ValueError
        If any check fails.
    """
    rules = reward_cfg['tier1']['rules']

    # 1
    if rewards['encounter_id'].duplicated().any():
        raise ValueError("Duplicate encounter_id in rewards.")
    if len(rewards) != len(cohort) or set(rewards['encounter_id']) != set(cohort['encounter_id']):
        raise ValueError(f"rewards ({len(rewards)} rows) does not match the cohort's "
                         f"encounter_id set ({len(cohort)} rows).")
    # 2
    nan_cols = rewards.columns[rewards.isna().any()].tolist()
    if nan_cols:
        raise ValueError(f"NaN in rewards: {nan_cols}")
    # 3
    for rule, drugs in rules.items():
        for drug in drugs:
            col = f"{rule}__{drug}"
            bad = set(rewards[col].unique()) - RULE_VALUES[rule]
            if bad:
                raise ValueError(f"{col} has values outside {sorted(RULE_VALUES[rule])}: {sorted(bad)}")
    # 4
    for rule, drugs in rules.items():
        if not rewards[rule].eq(rewards[[f"{rule}__{d}" for d in drugs]].sum(axis=1)).all():
            raise ValueError(f"{rule} != sum of its drug columns.")
    by_rule = rewards[list(rules)].sum(axis=1)
    by_drug = rewards[[c for c in rewards.columns if c.startswith("tier1__")]].sum(axis=1)
    if not (rewards['tier1'].eq(by_rule) & rewards['tier1'].eq(by_drug)).all():
        raise ValueError("tier1 != sum of rule totals or != sum of tier1__<drug>.")
    # 5
    linked = _linked(cohort.set_index('encounter_id').loc[rewards['encounter_id']], reward_cfg).to_numpy()
    for rule in LINKED_RULES + LINKED_POSITIVE_RULES:
        cols = [f"{rule}__{d}" for d in rules[rule]]
        fired = rewards[cols].ne(0) if rule in LINKED_RULES else rewards[cols].eq(1)
        n = int((fired.any(axis=1).to_numpy() & ~linked).sum())
        if n:
            raise ValueError(f"{rule} fires on {n} non-linked visits (D17).")
    # 6
    both = int((rewards['R07'].ne(0) & rewards['R17__insulin'].ne(0)).sum())
    if both:
        raise ValueError(f"R07 and R17__insulin both fire on {both} visits.")
    # 7
    for col in [c for c in rewards.columns if c.startswith("tier2_")]:
        values = rewards[col].astype("float64")
        if values.abs().gt(1).any():
            raise ValueError(f"{col} has values outside [-1, 1].")
        if not np.isclose(values.abs().max(), 1.0):
            raise ValueError(f"{col}: max |value| is {values.abs().max()}, not 1.")

    print(f"Reward checks passed: {len(rewards)} visits, {len(rewards.columns)} columns.")


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table of df, index as the first column."""
    head = [df.index.name or "", *map(str, df.columns)]
    rows = [[str(i), *map(str, r)] for i, r in zip(df.index, df.to_numpy().tolist())]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _rule_counts(rewards: pd.DataFrame, rules: dict) -> dict:
    """Visits with each rule total != 0 (and < 0 / > 0 when both signs exist), and drug-visits per value."""
    counts = {}
    for rule, drugs in rules.items():
        cols = [f"{rule}__{d}" for d in drugs]
        counts[f"{rule} != 0"] = int(rewards[rule].ne(0).sum())
        if {-1, 1} <= RULE_VALUES[rule]:
            counts[f"{rule} < 0"] = int(rewards[rule].lt(0).sum())
            counts[f"{rule} > 0"] = int(rewards[rule].gt(0).sum())
            if len(drugs) > 1:                     # drugs scoring -1 and +1 on one visit net out
                counts[f"{rule}: drugs fire, total 0"] = int(
                    (rewards[cols].ne(0).any(axis=1) & rewards[rule].eq(0)).sum())
        for col in cols:
            for value in sorted(RULE_VALUES[rule] - {0}):
                counts[f"{col} = {value:+d}"] = int(rewards[col].eq(value).sum())
    nonzero = rewards[list(rules)].ne(0).any(axis=1)
    counts["any rule != 0"] = int(nonzero.sum())
    counts["any rule != 0 (% of visits)"] = f"{100 * nonzero.mean():.1f}%"
    return counts


def summarise_rewards(rewards: pd.DataFrame, cohort: pd.DataFrame, split_ids: dict) -> str:
    """
    Markdown summary of the rewards, for the cohort and each split.

    Rule rows count visits with the rule total != 0 (split into < 0 and
    > 0 for R13/R14), and drug-visits per <rule>__<drug> and non-zero
    value. Two drugs of one rule scoring -1 and +1 on a visit net out to a
    total of 0; such visits are counted in a separate row. Then the tier1
    distribution and the Tier-2 value counts per variant.

    Parameters
    ----------
    rewards : pd.DataFrame
        Output of build_rewards.
    cohort : pd.DataFrame
        The cohort rewards was built from (for the visit count).
    split_ids : dict[str, set]
        Split name -> patient_nbr set, e.g. from
        <processed_dir>/<name>/<name>_patients.csv.

    Returns
    -------
    str
        The summary, in Markdown.
    """
    rules = {}                                     # rule -> drugs, from the <rule>__<drug> columns
    for col in rewards.columns:
        rule, _, drug = col.partition("__")
        if rule in RULE_VALUES and drug:
            rules.setdefault(rule, []).append(drug)
    scopes = {'cohort': rewards}
    scopes.update({name: rewards[rewards['patient_nbr'].isin(ids)] for name, ids in split_ids.items()})

    sizes = pd.DataFrame({name: {'visits': len(r), 'patients': r['patient_nbr'].nunique()}
                          for name, r in scopes.items()})
    rule_table = pd.DataFrame({name: _rule_counts(r, rules) for name, r in scopes.items()})
    tier1_table = pd.DataFrame({name: r['tier1'].value_counts() for name, r in scopes.items()}
                               ).sort_index().fillna(0).astype(int)
    tier2_cols = [c for c in rewards.columns if c.startswith("tier2_")]
    tier2_table = pd.concat(
        {col: pd.DataFrame({name: r[col].value_counts() for name, r in scopes.items()})
         for col in tier2_cols}).fillna(0).astype(int)
    tier2_table.index = [f"{col} = {value:g}" for col, value in tier2_table.index]
    for table, name in [(rule_table, "rule"), (tier1_table, "tier1"), (sizes, "")]:
        table.index.name = name

    return "\n\n".join([
        "# Reward summary (Spec S5)",
        f"Cohort: {len(cohort)} visits; splits from <processed_dir>/<split>/<split>_patients.csv.",
        _md_table(sizes),
        "## Tier-1 rules\n\n"
        "`<rule> != 0` = visits with a non-zero rule total; `<rule>__<drug> = ±1` = drug-visits "
        "with that score. `drugs fire, total 0` = visits where two drugs of the rule score -1 and +1.",
        _md_table(rule_table),
        "## Tier-1 total (`tier1`)",
        _md_table(tier1_table),
        "## Tier-2 (scaled by max |value|)",
        _md_table(tier2_table),
    ]) + "\n"
