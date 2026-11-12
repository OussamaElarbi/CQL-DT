"""
Tier-1 reward: clinical-guideline rules scored per rule (Spec S5c, S5c-A; D14, D25-D38).

Each rule is attributed to one or more drugs. A rule function returns one
raw int8 column per drug, <rule>__<drug>, in {-1, 0, +1}. compute_tier1
then scores each rule once per visit (D27) and shares that score among the
drugs that caused it (D28). Rule totals are in {-1, 0, 1}; the output
<rule>__<drug> columns are float32 shares, so Tier-1 stays exactly additive
by drug and by rule.

Notation, as in Spec S5c Part 0-1 (every term is at visit t; no rule uses
t-1, so no rule depends on the S4 masking or on LINKED):
- action_<drug> is the action column of each drug; GIVEN = {Down, Steady, Up}
  (the drug is prescribed).
- Labs (D25), from configs/reward.yaml 'labs':
  HIGH_GLU = max_glu_serum in glucose_high; NORM_GLU = max_glu_serum in
  glucose_norm;
  CONFLICT = (A1C in a1c_above_goal and NORM_GLU) or (A1C in a1c_norm and
  HIGH_GLU);
  HIGH = (A1C in a1c_high or HIGH_GLU) and not CONFLICT;
  CONTROLLED = (A1C in a1c_norm or (A1C == 'None' and NORM_GLU)) and not
  CONFLICT.
  HIGH and CONTROLLED are disjoint. An unmeasured lab ('None') never
  satisfies a condition (D18).
- OLDER = `age` in `ages.older_adult` (D38).
- Score kinds: Violation (−1); Compliance (+1 only when
  tier1.compliance_reward is true, D26); Followed (+1, always).
  Anything else scores 0.
- Rule kinds: prescriptive (R07: Followed and Violation), mixed (R15:
  Followed, Violation and Compliance, D33), proscriptive (all others:
  Violation and Compliance).
- Rule scoring (D27, tier1.scoring 'per_rule'): each rule scores once per
  visit, whatever its number of drugs. Rule total = -1 if any drug of the
  rule is -1; otherwise +1 if any drug is +1; otherwise 0. R12 with both
  TZDs given scores -1, not -2; in Option 1, R12 with neither TZD given
  scores +1, not +2.
- Sharing (D28): the rule total is written into the <rule>__<drug> columns,
  shared equally among the drugs that caused it. Total -1: each of the k
  violating drugs gets -1/k; total +1: each of the m drugs with a +1 gets
  +1/m; every other drug gets 0. A drug the doctor did not give is never
  blamed, and a +1 never survives on a visit where the rule has a -1
  (penalty precedence).
- Rules are additive across rules (D31): R07 and R15 can both score
  insulin on one visit.

R12 (first visit, D30) is the only rule that reads a flag. _linked (D17)
is kept for the diagnostics only. Rule sources and limitations: rule
matrix and limitations_log.md.

Every rule function takes the cohort df and cfg, the reward config
(configs/reward.yaml) merged with kept_medications, drug_classes and
diag_columns from configs/preprocess.yaml (see build.rule_config).
"""

import numpy as np
import pandas as pd

from src.rewards.diagnoses import diag_group_flags

GIVEN = ["Down", "Steady", "Up"]
RULE_KIND = {"R07": "prescriptive", "R11": "proscriptive", "R12": "proscriptive",
             "R13": "proscriptive", "R14": "proscriptive", "R15": "mixed", "R17": "proscriptive"}
SCORINGS = ("per_rule",)
TZD_ONLY_RULES = ["R12", "R14"]          # drugs must be in drug_classes['thiazolidinediones']


def rule_signs(rule: str, cfg: dict) -> set[int]:
    """
    Signs a rule total (and so each of its <rule>__<drug> columns) may take.

    R07 (prescriptive) and R15 (mixed) have a +1 branch that does not
    depend on the switch: {-1, 0, 1}. A proscriptive rule scores +1 only on
    compliance, so {-1, 0, 1} if tier1.compliance_reward, else {-1, 0}.
    """
    if RULE_KIND[rule] in ("prescriptive", "mixed") or cfg['tier1']['compliance_reward']:
        return {-1, 0, 1}
    return {-1, 0}


def _require(df, cols):
    """Raise KeyError if any of cols is missing from df."""
    missing = set(cols) - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")


def _linked(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """
    LINKED (D17): every cfg['linked_requires']['zero_flags'] flag is 0 and, if set, not a first visit.

    No Tier-1 rule uses it since S5c (D30); kept for the diagnostics.
    """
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
    """action_<drug> at visit t, as object."""
    _require(df, [f"action_{drug}"])
    return df[f"action_{drug}"].astype(object)


def _given(df: pd.DataFrame, drug: str) -> pd.Series:
    """action_<drug> in GIVEN: the drug is prescribed at visit t."""
    return _action(df, drug).isin(GIVEN)


def _older(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """OLDER (D38): the raw 'age' band is in cfg['ages']['older_adult']."""
    _require(df, ['age'])
    return df['age'].astype(object).isin(cfg['ages']['older_adult'])


def _diag(df, cfg, key):
    """Diagnosis-group flag for cfg['diag_groups'][key]."""
    return diag_group_flags(df, cfg['diag_columns'], cfg['diag_groups'][key])


def _lab_states(df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    (HIGH, CONTROLLED, CONFLICT) per visit, as in D25 (see the module docstring).

    HIGH and CONTROLLED are disjoint: HIGH needs A1C high or glucose high,
    CONTROLLED needs A1C normal or (A1C unmeasured and glucose normal), and
    the mixed cases are CONFLICT. Disjointness also needs a1c_high and
    a1c_norm to share no level, which is checked here.
    """
    labs = cfg['labs']
    if set(labs['a1c_high']) & set(labs['a1c_norm']):
        raise ValueError("labs.a1c_high and labs.a1c_norm share a level.")
    a1c_high = _lab(df, 'A1Cresult', labs['a1c_high'])
    a1c_above = _lab(df, 'A1Cresult', labs['a1c_above_goal'])
    a1c_norm = _lab(df, 'A1Cresult', labs['a1c_norm'])
    a1c_none = df['A1Cresult'].astype(object).eq("None")
    glu_high = _lab(df, 'max_glu_serum', labs['glucose_high'])
    glu_norm = _lab(df, 'max_glu_serum', labs['glucose_norm'])

    conflict = (a1c_above & glu_norm) | (a1c_norm & glu_high)
    high = (a1c_high | glu_high) & ~conflict
    controlled = (a1c_norm | (a1c_none & glu_norm)) & ~conflict
    return high, controlled, conflict


def lab_source(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Which lab makes each visit HIGH (R07) or CONTROLLED and OLDER (R17), for the summaries.

    Each column is one of 'A1C only' (the A1C sets the state and glucose
    does not), 'glucose only', 'both agree', 'CONFLICT' (D25: the rule is
    switched off) or '' (not eligible, no conflict). R17 rows count OLDER
    visits only (D38): a younger visit is '' under R17, CONFLICT included.

    Returns
    -------
    pd.DataFrame
        Object columns R07 and R17, aligned with df.
    """
    labs = cfg['labs']
    high, controlled, conflict = _lab_states(df, cfg)
    older = _older(df, cfg)
    a1c = {"R07": _lab(df, 'A1Cresult', labs['a1c_high']),
           "R17": _lab(df, 'A1Cresult', labs['a1c_norm'])}
    glu = {"R07": _lab(df, 'max_glu_serum', labs['glucose_high']),
           "R17": _lab(df, 'max_glu_serum', labs['glucose_norm'])}
    out = {}
    for rule, state, conf in (("R07", high, conflict),
                              ("R17", controlled & older, conflict & older)):
        out[rule] = pd.Series(np.select(
            [state & a1c[rule] & glu[rule], state & a1c[rule], state & glu[rule], conf],
            ["both agree", "A1C only", "glucose only", "CONFLICT"], default=""), index=df.index)
    return pd.DataFrame(out)


def _score(violation: pd.Series, compliance: pd.Series, followed: pd.Series | None = None,
           *, cfg: dict) -> pd.Series:
    """
    Raw int8 score: -1 on violation, +1 on followed, +1 on compliance only if tier1.compliance_reward.

    Violation wins where two masks overlap; anything else scores 0.
    """
    plus = compliance & bool(cfg['tier1']['compliance_reward'])
    if followed is not None:
        plus = plus | followed
    return pd.Series(np.where(violation, -1, np.where(plus, 1, 0)), index=violation.index,
                     dtype="int8")


def _scores(rule, cfg, fn):
    """One int8 column per attributed drug: <rule>__<drug> = fn(drug)."""
    return pd.DataFrame({f"{rule}__{drug}": fn(drug) for drug in cfg['tier1']['rules'][rule]})


def r07(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R07 (prescriptive, insulin): insulin when glucose is poorly controlled.

    On HIGH (D25): Followed (+1) when action_insulin in GIVEN, Violation (−1) when
    action_insulin == 'No'. The +1 does not depend on compliance_reward (D26).
    HIGH uses labs.a1c_high, default [>7, >8]: above the A1C goal (D29).

    Source: ADA Standards 2008, S37: "Insulin is the preferred drug to treat
    hyperglycemia in most cases. (E)"; A1C goal <7%, 2008 S19.
    """
    high, _, _ = _lab_states(df, cfg)
    no_compliance = pd.Series(False, index=df.index)            # prescriptive: no Compliance branch
    return _scores("R07", cfg, lambda drug: _score(high & _action(df, drug).eq("No"), no_compliance,
                                                   high & _given(df, drug), cfg=cfg))


def r17(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R17 (proscriptive, insulin and each secretagogue): no dose increase when glucose is controlled.

    On CONTROLLED and OLDER (D25, D38), for insulin, glimepiride, glyburide,
    glipizide and repaglinide: Violation (−1) when action_<drug> == 'Up', Compliance when
    action_<drug> == 'No'. Down and Steady score 0 under both options (D32):
    lowering or keeping a dose at goal does not breach the hypoglycaemia
    caution. Younger visits score 0 under both options.

    Source: ADA Standards 2008, p. S37, section VII.C Older adults:
    "Sulfonylureas, other insulin secretagogues, and insulin can cause
    hypoglycemia... Drugs should be started at the lowest dose and titrated
    up gradually until targets are reached or side effects develop." Age
    threshold: ADA Standards 2007, p. S10, "the elderly (>=65 years of
    age)"; the dataset has 10-year bands only, so [60-70) is the nearest
    approximation (ages 60-64 are scored too).
    """
    _, controlled, _ = _lab_states(df, cfg)
    scope = controlled & _older(df, cfg)
    return _scores("R17", cfg, lambda drug: _score(scope & _action(df, drug).eq("Up"),
                                                   scope & _action(df, drug).eq("No"), cfg=cfg))


def r11(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R11 (proscriptive, metformin): no metformin with a lactic-acidosis risk condition.
    On RCS (any of diag_1-3 grouped as cfg['diag_groups']['r11_conditions']:
    RenalFailure 584-586, COPD 490-496, Septicaemia 038): Violation (−1) when
    action_metformin in GIVEN, Compliance when action_metformin == 'No'.

    Source: renal impairment and hypoxic states are metformin
    contraindications (ADA Standards, hospital section).
    """
    rcs = _diag(df, cfg, 'r11_conditions')
    return _scores("R11", cfg, lambda drug: _score(rcs & _given(df, drug),
                                                   rcs & _action(df, drug).eq("No"), cfg=cfg))


def r12(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R12 (proscriptive, each TZD): no thiazolidinedione at the first visit.

    On is_first_visit == 1 (D30): Violation (−1) when action_<drug> in GIVEN, Compliance when
    action_<drug> == 'No'. With no earlier visit, a TZD given here is taken as
    initiated in the hospital. This is the only rule that reads a flag.

    Source: ADA Standards 2007, S29: thiazolidinediones are "not suitable
    for initiation in the hospital".
    """
    _require(df, ['is_first_visit'])
    first = df['is_first_visit'].eq(1)
    return _scores("R12", cfg, lambda drug: _score(first & _given(df, drug),
                                                   first & _action(df, drug).eq("No"), cfg=cfg))


def _hf_contraindication(df, cfg, rule):
    """Shared R13/R14 body: on HF, Violation when action_<drug> in GIVEN, Compliance when action_<drug> == 'No'."""
    hf = _diag(df, cfg, 'heart_failure')
    return _scores(rule, cfg, lambda drug: _score(hf & _given(df, drug), hf & _action(df, drug).eq("No"),
                                                  cfg=cfg))


def r13(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R13 (proscriptive, metformin): no metformin in heart failure.

    On HF (any of diag_1-3 grouped as cfg['diag_groups']['heart_failure'],
    ICD-9 428): Violation (−1) when action_metformin in GIVEN, Compliance when
    action_metformin == 'No'.

    Source: ADA Standards 2008, S28: "In patients with treated CHF,
    metformin and TZD use are contraindicated. (C)"
    """
    return _hf_contraindication(df, cfg, "R13")


def r14(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R14 (proscriptive, each TZD): no thiazolidinedione in heart failure.

    On HF: Violation (−1) when action_<drug> in GIVEN, Compliance when action_<drug> == 'No'. TZDs cause fluid
    retention and can precipitate or worsen heart failure.

    Source: ADA Standards 2008, S28: "In patients with treated CHF,
    metformin and TZD use are contraindicated. (C)"
    """
    return _hf_contraindication(df, cfg, "R14")


def _tzd_given(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """TZD_GIVEN: action_<drug> in GIVEN for some drug in drug_classes['thiazolidinediones']."""
    return pd.concat([_given(df, d) for d in cfg['drug_classes']['thiazolidinediones']],
                     axis=1).any(axis=1)


def r15(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R15 (mixed, insulin): caution with insulin when a thiazolidinedione is given (D33).

    On TZD_GIVEN (action_rosiglitazone or action_pioglitazone in GIVEN, same visit):
    Followed (+1) when action_insulin == 'Down', always (the doctor is taken to apply
    the caution; the reason for the reduction is not recorded); Violation (−1) when
    action_insulin == 'Up'; Compliance when action_insulin == 'No'; Steady scores 0.
    Replaces the S5 rule R15' (TZD increased in a patient on insulin).

    Source: ADA Standards 2007, S18: "Caution ... concurrent insulin therapy
    ... is required. (C)". Down branch: pioglitazone (Actos) label §2.2
    (insulin dose "decreased by 10% to 25%") and §5.1 (fluid retention
    "most common ... in combination with insulin").
    """
    tzd = _tzd_given(df, cfg)
    return _scores("R15", cfg, lambda drug: _score(tzd & _action(df, drug).eq("Up"),
                                                   tzd & _action(df, drug).eq("No"),
                                                   tzd & _action(df, drug).eq("Down"), cfg=cfg))


RULES = {"R07": r07, "R11": r11, "R12": r12, "R13": r13, "R14": r14, "R15": r15, "R17": r17}


def rule_state_conditions(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    For each rule, the condition under which it can score a visit (its eligible visits).

    A rule is non-zero only on these visits, for any action:
    - R07: HIGH (D25); R17: CONTROLLED and OLDER (D25, D38);
    - R11: RCS; R12: is_first_visit == 1 (D30); R13, R14: HF;
    - R15: TZD_GIVEN. Unlike the others, this condition depends on the
      TZD action at the same visit, not on the state alone (D31; L18).

    Parameters
    ----------
    df : pd.DataFrame
        Phase 3 cohort, as for compute_tier1.
    cfg : dict
        Reward config merged as for compute_tier1 (build.rule_config).

    Returns
    -------
    pd.DataFrame
        Boolean columns R07, R17, R11, R12, R13, R14, R15, aligned with df.

    Raises
    ------
    KeyError
        If a required column is missing.
    """
    _require(df, ['is_first_visit'])
    high, controlled, _ = _lab_states(df, cfg)
    hf = _diag(df, cfg, 'heart_failure')
    return pd.DataFrame({
        "R07": high,
        "R17": controlled & _older(df, cfg),
        "R11": _diag(df, cfg, 'r11_conditions'),
        "R12": df['is_first_visit'].eq(1),
        "R13": hf,
        "R14": hf,
        "R15": _tzd_given(df, cfg),
    }, index=df.index)


def validate_tier1_config(cfg: dict) -> None:
    """
    Raise ValueError if cfg['tier1'] is not a valid S5c / S5c-A config.

    Checks: no stale tier1.weighting key; scoring in SCORINGS;
    compliance_reward a bool; every enabled rule listed in rules; every rule
    implemented; every drug in kept_medications; R12 and R14 drugs
    thiazolidinediones; R15 exactly [insulin]; if R17 is listed,
    ages.older_adult a non-empty list of known age bands (cfg['age_bands'],
    D38).
    """
    t1, kept = cfg['tier1'], cfg['kept_medications']
    if 'weighting' in t1:
        raise ValueError("tier1.weighting was replaced by tier1.scoring (S5c-A)")
    if t1.get('scoring') not in SCORINGS:
        raise ValueError(f"tier1.scoring must be one of {SCORINGS}, got {t1.get('scoring')!r}")
    if not isinstance(t1.get('compliance_reward'), bool):
        raise ValueError(f"tier1.compliance_reward must be a bool, got {t1.get('compliance_reward')!r}")
    rules, enabled = t1['rules'], t1['enabled']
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
        if rule in TZD_ONLY_RULES:
            not_tzd = set(drugs) - set(cfg['drug_classes']['thiazolidinediones'])
            if not_tzd:
                raise ValueError(f"{rule}: drugs not thiazolidinediones: {sorted(not_tzd)}")
    if "R15" in rules and list(rules["R15"]) != ["insulin"]:
        raise ValueError(f"R15 must be exactly [insulin], got {rules['R15']}")
    if "R17" in rules:
        bands = cfg.get('ages', {}).get('older_adult')
        if not isinstance(bands, list) or not bands:
            raise ValueError(f"ages.older_adult must be a non-empty list of age bands, got {bands!r}")
        unknown = [b for b in bands if b not in cfg['age_bands']]
        if unknown:
            raise ValueError(f"ages.older_adult: unknown age bands {unknown}")


def rule_score(part: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """
    Score one rule once per visit (D27) and share the score among the drugs that caused it (D28).

    Rule total = -1 if any drug of the rule is -1; otherwise +1 if any drug
    is +1; otherwise 0. Shares: on a -1 visit, each of the k violating
    drugs gets -1/k and every other drug 0; on a +1 visit, each of the m
    drugs with a +1 gets +1/m and every other drug 0; otherwise all 0. The
    shares of a visit sum to its total (up to float rounding). Example: R12 with both
    TZDs given scores -1 (-0.5 each), not -2; in Option 1, R12 with
    neither TZD given scores +1 (+0.5 each), not +2.

    Parameters
    ----------
    part : pd.DataFrame
        Raw int8 <rule>__<drug> columns of one rule (raw_scores).

    Returns
    -------
    total : pd.Series
        int8 rule total in {-1, 0, 1}, aligned with part.
    shares : pd.DataFrame
        float64 shares, same index and columns as part.
    """
    x = part.to_numpy()
    neg, pos = x < 0, x > 0
    k = neg.sum(axis=1, keepdims=True)               # number of violating drugs
    m = pos.sum(axis=1, keepdims=True)               # number of drugs with +1
    violated = k > 0
    shares = np.where(violated, np.where(neg, -1.0 / np.maximum(k, 1), 0.0),
                      np.where(pos, 1.0 / np.maximum(m, 1), 0.0))
    total = np.where(violated[:, 0], -1, np.where(m[:, 0] > 0, 1, 0)).astype("int8")
    return (pd.Series(total, index=part.index),
            pd.DataFrame(shares, index=part.index, columns=part.columns))


def raw_scores(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Raw int8 <rule>__<drug> scores for every rule, before rule scoring (D27) and sharing (D28).

    A rule not in cfg['tier1']['enabled'] scores 0. Assumes a validated cfg
    (validate_tier1_config).
    """
    rules, enabled = cfg['tier1']['rules'], cfg['tier1']['enabled']
    parts = []
    for rule in rules:
        if rule in enabled:
            part = RULES[rule](df, cfg)
            part.index = df.index
        else:
            part = pd.DataFrame(0, index=df.index, dtype="int8",
                                columns=[f"{rule}__{d}" for d in rules[rule]])
        parts.append(part)
    return pd.concat(parts, axis=1)


def compute_tier1(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Every Tier-1 rule column, rule totals, per-drug totals and the Tier-1 sum.

    1. Raw int8 scores per rule (rule functions, D26 switch included).
    2. Rule score (D27): each rule scores once per visit, in {-1, 0, 1}
       (rule_score).
    3. Shares (D28): the rule total split equally among the drugs that
       caused it; <rule>__<drug> = that drug's share.
    4. Sums:
       - <rule> = the rule total (= the sum of its drug shares);
       - tier1__<drug> for every cfg['kept_medications'] drug = the sum of
         its shares over the rules attributed to it (0 if none);
       - tier1 = the sum of the rule totals = the sum over tier1__<drug>
         (integer-valued).

    A rule not in cfg['tier1']['enabled'] scores 0 with the same columns
    (ablations), so the column layout never changes.

    Parameters
    ----------
    df : pd.DataFrame
        Phase 3 cohort (preprocessed_data.csv): raw labs, raw ICD-9 codes,
        action_* labels and is_first_visit.
    cfg : dict
        Reward config merged with kept_medications, drug_classes and
        diag_columns (build.rule_config).

    Returns
    -------
    pd.DataFrame
        float32 columns aligned with df: <rule>__<drug>, <rule>,
        tier1__<drug>, tier1.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If the config fails validate_tier1_config.
    """
    validate_tier1_config(cfg)
    rules, kept = cfg['tier1']['rules'], cfg['kept_medications']
    raw = raw_scores(df, cfg)
    shares, totals = [], {}
    for rule, drugs in rules.items():
        totals[rule], part = rule_score(raw[[f"{rule}__{d}" for d in drugs]])
        shares.append(part)
    scores = pd.concat(shares, axis=1)
    totals = pd.DataFrame(totals, index=df.index)
    by_drug = pd.DataFrame({
        f"tier1__{drug}": scores[[f"{rule}__{drug}" for rule, drugs in rules.items() if drug in drugs]]
        .sum(axis=1) for drug in kept})
    tier1 = totals.sum(axis=1).rename("tier1")
    return pd.concat([scores, totals, by_drug, tier1], axis=1).astype("float32")
