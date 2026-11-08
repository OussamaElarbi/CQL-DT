"""
Reward table for the Phase 3 cohort (D13): build, check and summarise.

Rewards are computed from preprocessed_data.csv (before encoding) and kept
in a separate file keyed by encounter_id, so a rule or Tier-2 change never
requires re-running preprocessing. λ is applied at training time (D16).

Config is loaded from configs/reward.yaml, plus kept_medications,
drug_classes, grouping.diag_columns and categories.age from
configs/preprocess.yaml.
"""

import numpy as np
import pandas as pd

from src.rewards.tier1 import (
    RULE_KIND,
    _lab_states,
    compute_tier1,
    lab_source,
    rule_signs,
    rule_state_conditions,
)
from src.rewards.tier2 import compute_tier2

TOL = 1e-6                                       # float32 shares and sums (checks 3, 4, 6b)
LAB_SOURCES = ["A1C only", "glucose only", "both agree", "CONFLICT"]
INSULIN_ACTIONS = ["Up", "Down", "Steady", "No"]


def rule_config(reward_cfg: dict, preprocess_cfg: dict) -> dict:
    """Reward config plus kept_medications, drug_classes, diag_columns and age_bands from preprocess.yaml."""
    return {**reward_cfg,
            'kept_medications': list(preprocess_cfg['kept_medications']),
            'drug_classes': preprocess_cfg['drug_classes'],
            'diag_columns': list(preprocess_cfg['grouping']['diag_columns']),
            'age_bands': list(preprocess_cfg['categories']['age'])}          # D38 validation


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
        encounter_id, patient_nbr, the float32 Tier-1 columns
        (tier1.compute_tier1), then the tier2_<variant> columns, in cohort
        row order with a fresh RangeIndex.
    """
    cfg = rule_config(reward_cfg, preprocess_cfg)
    tier1 = compute_tier1(cohort, cfg)
    tier2 = compute_tier2(cohort['readmitted'], cfg)
    return pd.concat([cohort[['encounter_id', 'patient_nbr']], tier1, tier2],
                     axis=1).reset_index(drop=True)


def _aligned_cohort(rewards: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Cohort rows in the order of rewards['encounter_id'], with a fresh RangeIndex."""
    return cohort.set_index('encounter_id').loc[rewards['encounter_id']].reset_index()


def _drug_cols(rule, rules):
    return [f"{rule}__{d}" for d in rules[rule]]


def check_rewards(rewards: pd.DataFrame, cohort: pd.DataFrame, reward_cfg: dict,
                  preprocess_cfg: dict) -> None:
    """
    Check the reward table against the cohort (Spec S5c Part 4, S5c-A Part 3).

    1. One row per cohort encounter_id, no duplicates.
    2. No NaN.
    3. Every <rule>__<drug> value is 0 or +-1/j for some j in 1..(drugs in
       the rule) (sharing, D28), with its sign in tier1.rule_signs.
    4. Each rule total == sum of its drug columns; tier1 == sum of the rule
       totals == sum of tier1__<drug> (tolerance TOL).
    5. Every rule total is exactly -1, 0 or 1 (rule scoring, D27).
    6. Penalty precedence (D28): no visit has one drug of a rule < 0 and
       another > 0.
    6b. Equal sharing (D28): on each visit, the negative columns of a rule
       are all equal, and so are its positive columns.
    7. Scope (tier1.rule_state_conditions): a rule's drug columns are non-zero
       only on its eligible visits (R17: CONTROLLED and OLDER, D38); R07 and
       R17 are 0 on CONFLICT.
    8. R07 and R17__insulin are never both non-zero on one visit.
    9. With compliance_reward false: no proscriptive column is > 0, and
       R15 > 0 only where a(insulin) == 'Down'.
    9b. R17 is never < 0 on a visit where no R17 drug is 'Up' (D32).
    10. Every tier2_* lies in [-1, 1], with max |value| exactly 1.

    The checks run in the order 1, 2, 4, 8, 9, 6, 3, 5, 6b, 7, 9b, 10, so
    that each one can fail on its own: check 3 implies the proscriptive
    half of check 9, check 7 implies check 8, and checks 4, 5, 6 and 6b
    together imply check 3 (so 3 runs before 5 and 6b). Every error
    message starts with the check number.

    Parameters
    ----------
    rewards : pd.DataFrame
        Output of build_rewards.
    cohort : pd.DataFrame
        The cohort rewards was built from.
    reward_cfg : dict
        Parsed reward.yaml, as used for the build.
    preprocess_cfg : dict
        Parsed preprocess.yaml.

    Raises
    ------
    ValueError
        If any check fails.
    """
    cfg = rule_config(reward_cfg, preprocess_cfg)
    rules = cfg['tier1']['rules']

    # 1
    if rewards['encounter_id'].duplicated().any():
        raise ValueError("check 1: duplicate encounter_id in rewards.")
    if len(rewards) != len(cohort) or set(rewards['encounter_id']) != set(cohort['encounter_id']):
        raise ValueError(f"check 1: rewards ({len(rewards)} rows) does not match the cohort's "
                         f"encounter_id set ({len(cohort)} rows).")
    # 2
    nan_cols = rewards.columns[rewards.isna().any()].tolist()
    if nan_cols:
        raise ValueError(f"check 2: NaN in rewards: {nan_cols}")
    coh = _aligned_cohort(rewards, cohort)

    # 4
    def close(a, b):
        return np.isclose(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"), rtol=0, atol=TOL)

    for rule in rules:
        if not close(rewards[rule], rewards[_drug_cols(rule, rules)].sum(axis=1)).all():
            raise ValueError(f"check 4: {rule} != sum of its drug columns.")
    by_rule = rewards[list(rules)].sum(axis=1)
    by_drug = rewards[[c for c in rewards.columns if c.startswith("tier1__")]].sum(axis=1)
    if not (close(rewards['tier1'], by_rule) & close(rewards['tier1'], by_drug)).all():
        raise ValueError("check 4: tier1 != sum of rule totals or != sum of tier1__<drug>.")
    # 8
    both = int((rewards['R07'].ne(0) & rewards['R17__insulin'].ne(0)).sum())
    if both:
        raise ValueError(f"check 8: R07 and R17__insulin both non-zero on {both} visits.")
    # 9
    if not cfg['tier1']['compliance_reward']:
        for rule in rules:
            if RULE_KIND[rule] == "proscriptive":
                n = int(rewards[_drug_cols(rule, rules)].gt(0).any(axis=1).sum())
                if n:
                    raise ValueError(f"check 9: {rule} > 0 on {n} visits with compliance_reward false.")
        not_down = coh['action_insulin'].astype(object).ne("Down").to_numpy()
        n = int((rewards['R15'].gt(0).to_numpy() & not_down).sum())
        if n:
            raise ValueError(f"check 9: R15 > 0 on {n} visits where insulin is not Down.")
    # 6
    for rule in rules:
        cols = rewards[_drug_cols(rule, rules)]
        n = int((cols.lt(0).any(axis=1) & cols.gt(0).any(axis=1)).sum())
        if n:
            raise ValueError(f"check 6: {rule} has a drug < 0 and another > 0 on {n} visits "
                             f"(penalty precedence, D28).")
    # 3
    for rule in rules:
        n_drugs = len(rules[rule])
        allowed = np.array(sorted({0.0} | {s / j for s in rule_signs(rule, cfg) - {0}
                                           for j in range(1, n_drugs + 1)}))
        for col in _drug_cols(rule, rules):
            values = rewards[col].to_numpy(dtype="float64")
            ok = np.isclose(values[:, None], allowed[None, :], rtol=0, atol=TOL).any(axis=1)
            if not ok.all():
                raise ValueError(f"check 3: {col} has values outside {allowed.round(4).tolist()}: "
                                 f"{sorted(set(values[~ok].round(4).tolist()))}")
    # 5
    for rule in rules:
        n = int((~rewards[rule].isin([-1, 0, 1])).sum())
        if n:
            raise ValueError(f"check 5: {rule} is not in {{-1, 0, 1}} on {n} visits (D27).")
    # 6b
    for rule in rules:
        x = rewards[_drug_cols(rule, rules)].to_numpy(dtype="float64")
        for name, mask in (("negative", x < 0), ("positive", x > 0)):
            lo = np.where(mask, x, np.inf).min(axis=1)
            hi = np.where(mask, x, -np.inf).max(axis=1)
            n = int((mask.any(axis=1) & (hi - lo > TOL)).sum())
            if n:
                raise ValueError(f"check 6b: {rule} has unequal {name} shares on {n} visits (D28).")
    # 7
    eligible = rule_state_conditions(coh, cfg)
    _, _, conflict = _lab_states(coh, cfg)
    for rule in rules:
        fired = rewards[_drug_cols(rule, rules)].ne(0).any(axis=1).to_numpy()
        n = int((fired & ~eligible[rule].to_numpy()).sum())
        if n:
            raise ValueError(f"check 7: {rule} is non-zero on {n} visits outside its scope.")
        if rule in ("R07", "R17"):
            n = int((fired & conflict.to_numpy()).sum())
            if n:
                raise ValueError(f"check 7: {rule} is non-zero on {n} CONFLICT visits (D25).")
    # 9b
    any_up = coh[[f"action_{d}" for d in rules['R17']]].astype(object).eq("Up").any(axis=1).to_numpy()
    n = int((rewards['R17'].lt(0).to_numpy() & ~any_up).sum())
    if n:
        raise ValueError(f"check 9b: R17 < 0 on {n} visits with no R17 drug Up (D32).")
    # 10
    for col in [c for c in rewards.columns if c.startswith("tier2_")]:
        values = rewards[col].astype("float64")
        if values.abs().gt(1).any():
            raise ValueError(f"check 10: {col} has values outside [-1, 1].")
        if not np.isclose(values.abs().max(), 1.0):
            raise ValueError(f"check 10: {col}: max |value| is {values.abs().max()}, not 1.")

    print(f"Reward checks passed: {len(rewards)} visits, {len(rewards.columns)} columns.")


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table of df, index as the first column."""
    head = [df.index.name or "", *map(str, df.columns)]
    rows = [[str(i), *map(str, r)] for i, r in zip(df.index, df.to_numpy().tolist())]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def rule_analysis(rewards: pd.DataFrame, eligible: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    One row per rule: eligibility, sign counts, magnitude share and per-drug counts.

    Columns: eligible visits; % of visits; > 0 / < 0 / = 0 (visits among
    the eligible ones; a rule is 0 outside them, check 7); % positive of
    non-zero; Σ|rule| (number of visits with a non-zero rule total, each
    counts 1, D27); share of Σ|tier1|
    (Σ|rule| over the sum of Σ|rule| across rules, so the shares add to
    100%; rules can cancel on a visit, so this sum is >= Σ|tier1|); per
    drug, the number of visits with <rule>__<drug> > 0 and < 0.
    rewards and eligible must share their row order.
    """
    abs_by_rule = {rule: float(rewards[rule].abs().sum()) for rule in rules}
    abs_total = sum(abs_by_rule.values())
    rows = {}
    for rule, drugs in rules.items():
        el = eligible[rule].to_numpy()
        total = rewards[rule].to_numpy()
        pos, neg = int((el & (total > 0)).sum()), int((el & (total < 0)).sum())
        n_el = int(el.sum())
        per_drug = "; ".join(f"{d} +{int(rewards[f'{rule}__{d}'].gt(0).sum()):,} / "
                             f"−{int(rewards[f'{rule}__{d}'].lt(0).sum()):,}" for d in drugs)
        rows[rule] = {
            "eligible": f"{n_el:,}",
            "% of visits": f"{100 * n_el / len(rewards):.1f}%",
            "> 0": f"{pos:,}", "< 0": f"{neg:,}", "= 0": f"{n_el - pos - neg:,}",
            "% positive of non-zero": f"{100 * pos / (pos + neg):.1f}%" if pos + neg else "—",
            "Σ|rule|": f"{abs_by_rule[rule]:,.1f}",
            "share of Σ|tier1|": f"{100 * abs_by_rule[rule] / abs_total:.1f}%" if abs_total else "—",
            "per drug (+ / − visits)": per_drug,
        }
    table = pd.DataFrame(rows).T
    table.index.name = "rule"
    return table


def _lab_source_table(scopes: dict, sources: pd.DataFrame, rewards: pd.DataFrame) -> pd.DataFrame:
    """R07 / R17 visits per lab source (D25), per scope; for the cohort also rule > 0 and < 0."""
    rows = {}
    for rule in ("R07", "R17"):
        for source in LAB_SOURCES:
            mask = sources[rule].eq(source)
            row = {name: int(mask[idx].sum()) for name, idx in scopes.items()}
            row["cohort: > 0"] = int((mask & rewards[rule].gt(0)).sum())
            row["cohort: < 0"] = int((mask & rewards[rule].lt(0)).sum())
            rows[f"{rule}: {source}"] = row
    table = pd.DataFrame(rows).T
    table.index.name = "rule: lab source"
    return table


def _overlap_table(rewards: pd.DataFrame, eligible: pd.DataFrame, insulin: pd.Series) -> pd.DataFrame:
    """D31: visits on HIGH and TZD_GIVEN (R07 and R15 both eligible), by a(insulin), cohort."""
    both = eligible['R07'] & eligible['R15']
    rows = {}
    for action in INSULIN_ACTIONS:
        mask = both & insulin.eq(action)
        r07, r15 = rewards.loc[mask, 'R07'], rewards.loc[mask, 'R15']
        rows[action] = {"visits": int(mask.sum()),
                        "both ≠ 0": int((r07.ne(0) & r15.ne(0)).sum()),
                        "R07": f"{r07.mean():+g}" if mask.any() else "—",
                        "R15": f"{r15.mean():+g}" if mask.any() else "—",
                        "net": f"{(r07 + r15).mean():+g}" if mask.any() else "—"}
    rows["all"] = {"visits": int(both.sum()),
                   "both ≠ 0": int((both & rewards['R07'].ne(0) & rewards['R15'].ne(0)).sum()),
                   "R07": "", "R15": "", "net": ""}
    table = pd.DataFrame(rows).T
    table.index.name = "insulin"
    return table


def _tier1_tables(scopes: dict, tier1: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """tier1 sign counts, mean, min and max per scope; then value counts (rounded to 4 decimals)."""
    stats, counts = {}, {}
    for name, idx in scopes.items():
        x = tier1[idx].astype("float64")
        stats[name] = {"> 0": int(x.gt(0).sum()), "< 0": int(x.lt(0).sum()), "= 0": int(x.eq(0).sum()),
                       "non-zero": f"{100 * x.ne(0).mean():.1f}%", "mean": f"{x.mean():+.3f}",
                       "min": f"{x.min():g}", "max": f"{x.max():g}"}
        counts[name] = x.round(4).value_counts()
    stats = pd.DataFrame(stats)
    counts = pd.DataFrame(counts).sort_index().fillna(0).astype(int)
    counts.index = [f"{v:g}" for v in counts.index]
    stats.index.name, counts.index.name = "tier1", "tier1 value"
    return stats, counts


def summarise_rewards(rewards: pd.DataFrame, cohort: pd.DataFrame, split_ids: dict,
                      reward_cfg: dict, preprocess_cfg: dict) -> str:
    """
    Markdown summary of the rewards, for the cohort and each split (Spec S5c Part 4).

    Header with the active settings (compliance_reward, scoring, a1c_high,
    ages.older_adult), then: the rule analysis (rule_analysis) per scope; the
    R07 / R17 lab-source breakdown; the R07 x R15 insulin overlap (D31);
    the tier1 distribution; the Tier-2 value counts per variant.

    Parameters
    ----------
    rewards : pd.DataFrame
        Output of build_rewards.
    cohort : pd.DataFrame
        The cohort rewards was built from.
    split_ids : dict[str, set]
        Split name -> patient_nbr set, e.g. from
        <processed_dir>/<name>/<name>_patients.csv.
    reward_cfg : dict
        Parsed reward.yaml, as used for the build.
    preprocess_cfg : dict
        Parsed preprocess.yaml.

    Returns
    -------
    str
        The summary, in Markdown.
    """
    cfg = rule_config(reward_cfg, preprocess_cfg)
    rules = cfg['tier1']['rules']
    rewards = rewards.reset_index(drop=True)
    coh = _aligned_cohort(rewards, cohort)
    eligible = rule_state_conditions(coh, cfg)
    sources = lab_source(coh, cfg)

    scopes = {'cohort': pd.Series(True, index=rewards.index)}
    scopes.update({name: rewards['patient_nbr'].isin(ids) for name, ids in split_ids.items()})

    sizes = pd.DataFrame({name: {'visits': int(idx.sum()),
                                 'patients': rewards.loc[idx, 'patient_nbr'].nunique()}
                          for name, idx in scopes.items()})
    analysis = [f"### {name}\n\n" + _md_table(rule_analysis(rewards[idx].reset_index(drop=True),
                                                            eligible[idx].reset_index(drop=True), rules))
                for name, idx in scopes.items()]
    lab_table = _lab_source_table(scopes, sources, rewards)
    overlap = _overlap_table(rewards, eligible, coh['action_insulin'].astype(object))
    tier1_stats, tier1_counts = _tier1_tables(scopes, rewards['tier1'])

    tier2_cols = [c for c in rewards.columns if c.startswith("tier2_")]
    tier2_table = pd.concat(
        {col: pd.DataFrame({name: rewards.loc[idx, col].value_counts() for name, idx in scopes.items()})
         for col in tier2_cols}).fillna(0).astype(int)
    tier2_table.index = [f"{col} = {value:g}" for col, value in tier2_table.index]

    t1 = cfg['tier1']
    bands = cfg['ages']['older_adult']
    return "\n\n".join([
        "# Reward summary (Spec S5, rules S5c, scoring S5c-A)",
        f"**Settings:** `compliance_reward: {str(t1['compliance_reward']).lower()}` "
        f"({'Option 1, compliance +1' if t1['compliance_reward'] else 'Option 2, penalty-only'}) · "
        f"`scoring: {t1['scoring']}` (each rule −1, 0 or +1 per visit, shared among its drugs) · "
        f"`a1c_high: {cfg['labs']['a1c_high']}` · "
        f"`ages.older_adult: {bands[0]} … {bands[-1]}` (R17 scope, D38) · "
        f"enabled: {', '.join(t1['enabled'])}",
        f"Cohort: {len(cohort)} visits; splits from <processed_dir>/<split>/<split>_patients.csv.",
        _md_table(sizes),
        "## Tier-1 rule analysis\n\n"
        "Eligible = `tier1.rule_state_conditions`. `> 0 / < 0 / = 0` count eligible visits by the sign "
        "of the rule total. `Σ|rule|` is the number of visits with a non-zero rule total (each counts "
        "1); `share of Σ|tier1|` "
        "divides it by the sum of `Σ|rule|` over all rules, so the shares add to 100% (rules can "
        "cancel on a visit, so that sum can exceed Σ|tier1|). Per drug: visits with "
        "`<rule>__<drug>` > 0 and < 0 (a rule total is shared among the drugs that caused it, D28).",
        *analysis,
        "## Lab source of HIGH (R07) and CONTROLLED (R17)\n\n"
        "`A1C only`: the A1C sets the state and glucose does not (unmeasured, or not in the "
        "matching set). `glucose only`: the reverse. `both agree`: both labs set it. `CONFLICT` "
        "(D25): A1C and glucose disagree, so R07 and R17 score 0. R17 rows count visits aged ≥ 60 "
        "only (D38), so the R07 and R17 CONFLICT rows differ.",
        _md_table(lab_table),
        "## R07 × R15 insulin overlap (D31, cohort)\n\n"
        "Visits on HIGH and TZD_GIVEN, where both rules can score insulin. R07, R15 and net are "
        "the (constant) scores per insulin action.",
        _md_table(overlap),
        "## Tier-1 total (`tier1`)",
        _md_table(tier1_stats),
        "tier1 is integer-valued; value counts below.",
        _md_table(tier1_counts),
        "## Tier-2 (scaled by max |value|)",
        _md_table(tier2_table),
    ]) + "\n"
