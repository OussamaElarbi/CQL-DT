"""
Tier-1 reward: clinical-guideline rules scored per drug (D14).

Each rule is attributed to one or more drugs and returns one int8 column per
drug, named <rule>__<drug>. Tier-1 is the plain sum of these columns (no
clipping, no scaling), so it stays exactly additive by drug.

Notation, as in Spec S5 Part 1:
- a(d) = action_<d> (status at visit t), p(d) = prev_action_<d> (t-1).
- ACTIVE = {Down, Steady, Up}.
- LINKED (D17): missing_data_flag == 0, regimen_change_flag == 0 and
  is_first_visit == 0. Rules that compare t-1 with t fire only on linked
  visits. The flags are checked directly; the S4 'Unknown' masking is not
  relied on.
- A lab that was not measured ('None') makes a lab condition false; it is
  never treated as normal (D18).

Rule sources and limitations: rule matrix and limitations_log.md
(L08-L11, L13-L16).

Every rule function takes the cohort df and cfg, the reward config
(configs/reward.yaml) merged with kept_medications, drug_classes and
diag_columns from configs/preprocess.yaml (see build.rule_config).
"""

import pandas as pd

from src.rewards.diagnoses import diag_group_flags

ACTIVE = ["Down", "Steady", "Up"]
# scores each <rule>__<drug> column can take (checked by build.check_rewards)
RULE_VALUES = {
    "R07": {0, 1},
    "R11": {-1, 0},
    "R12": {-1, 0},
    "R13": {-1, 0, 1},
    "R14": {-1, 0, 1},
    "R15p": {-1, 0},
    "R17": {-1, 0},
}
# rules whose +1 branch (or whole rule) compares t-1 with t, so needs LINKED
LINKED_RULES = ["R12", "R15p"]
LINKED_POSITIVE_RULES = ["R13", "R14"]
TZD_RULES = ["R12", "R14", "R15p"]       # drugs must be in drug_classes['thiazolidinediones']


def _require(df, cols):
    """Raise KeyError if any of cols is missing from df."""
    missing = set(cols) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")


def _linked(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """LINKED (D17): every cfg['linked_requires']['zero_flags'] flag is 0 and, if set, not a first visit."""
    req = cfg['linked_requires']
    cols = [*req['zero_flags'], *(['is_first_visit'] if req['not_first_visit'] else [])]
    _require(df, cols)
    linked = df[req['zero_flags']].eq(0).all(axis=1)
    if req['not_first_visit']:
        linked &= df['is_first_visit'].eq(0)
    return linked


def _lab(df: pd.DataFrame, col: str, values: list[str]) -> pd.Series:
    """True where col is in values. 'None' (not measured) is never allowed in values (D18)."""
    if "None" in values:
        raise ValueError(f"'None' (not measured) cannot satisfy a lab condition on {col} (D18).")
    _require(df, [col])
    return df[col].astype(object).isin(values)


def _action(df: pd.DataFrame, drug: str) -> pd.Series:
    """a(drug): action_<drug> at visit t, as object."""
    _require(df, [f"action_{drug}"])
    return df[f"action_{drug}"].astype(object)


def _prev(df: pd.DataFrame, drug: str) -> pd.Series:
    """p(drug): prev_action_<drug> (visit t-1), as object."""
    _require(df, [f"prev_action_{drug}"])
    return df[f"prev_action_{drug}"].astype(object)


def _diag(df, cfg, key):
    """Diagnosis-group flag for cfg['diag_groups'][key]."""
    return diag_group_flags(df, cfg['diag_columns'], cfg['diag_groups'][key])


def _changed(df):
    """CH: change == 'Ch' (the medication was changed during the stay)."""
    _require(df, ['change'])
    return df['change'].astype(object).eq("Ch")


def _glucose_high(df, cfg):
    """GLU_HIGH: max_glu_serum in cfg['labs']['glucose_high']."""
    return _lab(df, 'max_glu_serum', cfg['labs']['glucose_high'])


def _scores(rule, cfg, fn):
    """One int8 column per attributed drug: <rule>__<drug> = fn(drug)."""
    return pd.DataFrame({f"{rule}__{drug}": fn(drug).astype("int8")
                         for drug in cfg['tier1']['rules'][rule]})


def _penalty(mask):
    """-1 where mask, else 0 (cast first: -bool_series inverts it in pandas)."""
    return -mask.astype("int8")


def _stop_or_continue(df, drug, hf, linked, changed):
    """
    Shared R13/R14 branches for one drug, given HF.

    -1 if HF and a(drug) in {Steady, Up}; +1 if HF and LINKED and
    p(drug) in ACTIVE and a(drug) == 'No' and CH. The two branches are
    exclusive (the drug is either active or 'No' at t).
    """
    action = _action(df, drug)
    keep = hf & action.isin(["Steady", "Up"])
    stop = hf & linked & _prev(df, drug).isin(ACTIVE) & action.eq("No") & changed
    return stop.astype(int) - keep.astype(int)


def r07(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R07 (+1, insulin): intensify insulin when glucose is poorly controlled.

    Fires when a(insulin) == 'Up' and (A1C_HIGH or GLU_HIGH):
    A1Cresult in cfg['labs']['a1c_high'] (>8) or max_glu_serum in
    cfg['labs']['glucose_high'] (>200, >300; ADA 2008 §VIII.A, L14).
    An unmeasured lab never satisfies the condition (D18).
    """
    high = _lab(df, 'A1Cresult', cfg['labs']['a1c_high']) | _glucose_high(df, cfg)
    return _scores("R07", cfg, lambda d: _action(df, d).eq("Up") & high)


def r11(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R11 (-1, metformin): metformin increased despite a lactic-acidosis risk condition.

    Fires when a(metformin) == 'Up' and RCS: any of diag_1-3 grouped as
    cfg['diag_groups']['r11_conditions'] (RenalFailure, COPD,
    Septicaemia). Renal impairment and hypoxic states are metformin
    contraindications.
    """
    rcs = _diag(df, cfg, 'r11_conditions')
    return _scores("R11", cfg, lambda d: _penalty(_action(df, d).eq("Up") & rcs))


def r12(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R12 (-1, each TZD d): a thiazolidinedione started during the stay.

    Fires when LINKED and p(d) == 'No' and a(d) in {Steady, Up} and CH.
    LINKED (D17) makes sure p(d) == 'No' really is the regimen the patient
    arrived with.
    """
    base = _linked(df, cfg) & _changed(df)
    return _scores("R12", cfg, lambda d: _penalty(base & _prev(df, d).eq("No")
                                                 & _action(df, d).isin(["Steady", "Up"])))


def r13(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R13 (-1 / +1, metformin): metformin in heart failure.

    -1 when HF and a(metformin) in {Steady, Up} (metformin kept or
    increased). +1 when HF and LINKED and p(metformin) in ACTIVE and
    a(metformin) == 'No' and CH (metformin stopped during the stay). HF =
    any of diag_1-3 grouped as cfg['diag_groups']['heart_failure'].
    """
    hf, linked, changed = _diag(df, cfg, 'heart_failure'), _linked(df, cfg), _changed(df)
    return _scores("R13", cfg, lambda d: _stop_or_continue(df, d, hf, linked, changed))


def r14(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R14 (-1 / +1, each TZD d): thiazolidinedione in heart failure.

    Same two branches as R13, with drug d: -1 when HF and a(d) in
    {Steady, Up}; +1 when HF and LINKED and p(d) in ACTIVE and
    a(d) == 'No' and CH. TZDs cause fluid retention and can precipitate
    or worsen heart failure.
    """
    hf, linked, changed = _diag(df, cfg, 'heart_failure'), _linked(df, cfg), _changed(df)
    return _scores("R14", cfg, lambda d: _stop_or_continue(df, d, hf, linked, changed))


def r15p(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R15' (-1, each TZD d): thiazolidinedione increased in a patient on insulin.

    Fires when LINKED and a(d) == 'Up' and p(insulin) in ACTIVE (insulin
    at t-1). TZD plus insulin raises the risk of oedema and heart failure.
    Replaces the original R15, which is not implemented.
    """
    base = _linked(df, cfg) & _prev(df, "insulin").isin(ACTIVE)
    return _scores("R15p", cfg, lambda d: _penalty(base & _action(df, d).eq("Up")))


def r17(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R17 (-1, each secretagogue or insulin): dose increased when glucose is controlled.

    Fires when a(drug) == 'Up' and A1C_NORM and not GLU_HIGH, for insulin,
    glimepiride, glyburide, glipizide and repaglinide. A1C_NORM =
    A1Cresult in cfg['labs']['a1c_norm']; an unmeasured A1C never counts
    as normal (D18). Increasing these drugs at normal A1C risks
    hypoglycaemia. Never fires together with R07 on insulin: A1C_HIGH and
    A1C_NORM are exclusive, and R17 needs no GLU_HIGH.
    """
    controlled = _lab(df, 'A1Cresult', cfg['labs']['a1c_norm']) & ~_glucose_high(df, cfg)
    return _scores("R17", cfg, lambda d: _penalty(_action(df, d).eq("Up") & controlled))


RULES = {"R07": r07, "R11": r11, "R12": r12, "R13": r13, "R14": r14, "R15p": r15p, "R17": r17}


def rule_state_conditions(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    For each rule branch, the part of its condition that depends on the state only.

    True where the branch could fire for some action (Spec E3 Part 1).
    Action terms, such as a(d) == 'Up' and CH, are left out, so a visit
    where a branch fired is always eligible:
    - R07+: A1C_HIGH or GLU_HIGH;
    - R11-: RCS;
    - R12-: LINKED and p(d) == 'No' for some R12 drug d;
    - R13-, R14-: HF;
    - R13+, R14+: HF and LINKED and p(d) in ACTIVE for some drug d of the rule;
    - R15p-: LINKED and p(insulin) in ACTIVE;
    - R17-: A1C_NORM and not GLU_HIGH.

    Parameters
    ----------
    df : pd.DataFrame
        Phase 3 cohort, as for compute_tier1.
    cfg : dict
        Reward config merged as for compute_tier1 (build.rule_config).

    Returns
    -------
    pd.DataFrame
        Boolean columns R07+, R11-, R12-, R13-, R13+, R14-, R14+, R15p-,
        R17-, aligned with df.

    Raises
    ------
    KeyError
        If a required column is missing.
    """
    rules = cfg['tier1']['rules']
    linked, hf, glu_high = _linked(df, cfg), _diag(df, cfg, 'heart_failure'), _glucose_high(df, cfg)

    def any_prev(rule, values):
        """p(d) in values for some drug d of rule."""
        return pd.concat([_prev(df, d).isin(values) for d in rules[rule]], axis=1).any(axis=1)

    return pd.DataFrame({
        "R07+": _lab(df, 'A1Cresult', cfg['labs']['a1c_high']) | glu_high,
        "R11-": _diag(df, cfg, 'r11_conditions'),
        "R12-": linked & any_prev("R12", ["No"]),
        "R13-": hf,
        "R13+": hf & linked & any_prev("R13", ACTIVE),
        "R14-": hf,
        "R14+": hf & linked & any_prev("R14", ACTIVE),
        "R15p-": linked & _prev(df, "insulin").isin(ACTIVE),
        "R17-": _lab(df, 'A1Cresult', cfg['labs']['a1c_norm']) & ~glu_high,
    }, index=df.index)


def compute_tier1(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Every Tier-1 rule column, rule totals, per-drug totals and the Tier-1 sum.

    Every rule in cfg['tier1']['rules'] gets its <rule>__<drug> columns; a
    rule not in cfg['tier1']['enabled'] scores 0 (ablations), so the
    column layout never changes. Then:
    - <rule>: the rule total, summed over its drugs;
    - tier1__<drug> for every cfg['kept_medications'] drug: summed over the
      rules attributed to that drug (0 if none);
    - tier1: the sum over all rules (D14: no clipping, no scaling).

    Parameters
    ----------
    df : pd.DataFrame
        Phase 3 cohort (preprocessed_data.csv): raw labs, raw ICD-9 codes,
        action_* and prev_action_* labels, change and the flag columns.
    cfg : dict
        Reward config merged with kept_medications, drug_classes and
        diag_columns (build.rule_config).

    Returns
    -------
    pd.DataFrame
        int8 columns aligned with df: <rule>__<drug>, <rule>, tier1__<drug>,
        tier1.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If a rule in enabled is not in rules, a rule has no implementation,
        a drug is not in kept_medications, or a TZD rule names a drug that
        is not a thiazolidinedione.
    """
    rules, enabled, kept = cfg['tier1']['rules'], cfg['tier1']['enabled'], cfg['kept_medications']
    not_listed = set(enabled) - set(rules)
    if not_listed:
        raise ValueError(f"Enabled rules not in tier1.rules: {sorted(not_listed)}")
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"No implementation for rules: {sorted(unknown)}")
    for rule, drugs in rules.items():
        bad = set(drugs) - set(kept)
        if bad:
            raise ValueError(f"{rule}: drugs not in kept_medications: {sorted(bad)}")
        if rule in TZD_RULES:
            not_tzd = set(drugs) - set(cfg['drug_classes']['thiazolidinediones'])
            if not_tzd:
                raise ValueError(f"{rule}: drugs not thiazolidinediones: {sorted(not_tzd)}")

    parts = []
    for rule in rules:
        if rule in enabled:
            part = RULES[rule](df, cfg)
            part.index = df.index
        else:
            part = pd.DataFrame(0, index=df.index, dtype="int8",
                                columns=[f"{rule}__{d}" for d in rules[rule]])
        parts.append(part)
    scores = pd.concat(parts, axis=1)

    totals = pd.DataFrame({rule: scores[[f"{rule}__{d}" for d in drugs]].sum(axis=1)
                           for rule, drugs in rules.items()})
    by_drug = pd.DataFrame({
        f"tier1__{drug}": scores[[f"{rule}__{drug}" for rule, drugs in rules.items() if drug in drugs]]
        .sum(axis=1) for drug in kept})
    tier1 = totals.sum(axis=1).rename("tier1")
    return pd.concat([scores, totals, by_drug, tier1], axis=1).astype("int8")
