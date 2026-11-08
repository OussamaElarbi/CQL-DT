"""
Tier-1 reward: clinical-guideline rules scored per drug (Spec S5c, D14, D25-D33).

Each rule is attributed to one or more drugs. A rule function returns one
raw int8 column per drug, <rule>__<drug>, in {-1, 0, +1}. compute_tier1
then applies penalty precedence (D28) and the per-drug weight (D27), so
the output columns are float32 and Tier-1 stays exactly additive by drug
and by rule.

Notation, as in Spec S5c Part 0-1 (every term is at visit t; no rule uses
t-1, so no rule depends on the S4 masking or on LINKED):
- a(d) = action_<d>; GIVEN = {Down, Steady, Up} (the drug is prescribed).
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
- Score kinds: V = violation (-1); C = compliance (+1 only when
  tier1.compliance_reward is true, D26); F = followed (+1, always).
  Anything else scores 0.
- Rule kinds: prescriptive (R07: F and V), mixed (R15: F, V and C, D33),
  proscriptive (all others: V and C).
- Penalty precedence (D28): if a drug of a rule scores -1 on a visit, the
  +1 of every other drug of that rule on that visit becomes 0.
- Weighting (D27): tier1.weighting 'per_rule' scales each drug of a rule
  by 1 / (number of drugs in the rule), so every rule total lies in
  [-1, 1]; 'none' keeps weight 1.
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
WEIGHTINGS = ("per_rule", "none")
TZD_ONLY_RULES = ["R12", "R14"]          # drugs must be in drug_classes['thiazolidinediones']


def RULE_SIGNS(rule: str, cfg: dict) -> set[int]:
    """
    Raw signs a <rule>__<drug> column may take.

    R07 (prescriptive) and R15 (mixed) have a +1 branch that does not
    depend on the switch: {-1, 0, 1}. A proscriptive rule scores +1 only on
    compliance, so {-1, 0, 1} if tier1.compliance_reward, else {-1, 0}.
    """
    if RULE_KIND[rule] in ("prescriptive", "mixed") or cfg['tier1']['compliance_reward']:
        return {-1, 0, 1}
    return {-1, 0}


def rule_weight(rule: str, cfg: dict) -> float:
    """w (D27): 1 / (number of drugs in the rule) for 'per_rule', 1 for 'none'."""
    if cfg['tier1']['weighting'] == "per_rule":
        return 1.0 / len(cfg['tier1']['rules'][rule])
    return 1.0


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
    """a(drug): action_<drug> at visit t, as object."""
    _require(df, [f"action_{drug}"])
    return df[f"action_{drug}"].astype(object)


def _given(df: pd.DataFrame, drug: str) -> pd.Series:
    """a(drug) in GIVEN: the drug is prescribed at visit t."""
    return _action(df, drug).isin(GIVEN)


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
    Which lab makes each visit HIGH (R07) or CONTROLLED (R17), for the summaries.

    Each column is one of 'A1C only' (the A1C sets the state and glucose
    does not), 'glucose only', 'both agree', 'CONFLICT' (D25: the rule is
    switched off) or '' (not eligible, no conflict).

    Returns
    -------
    pd.DataFrame
        Object columns R07 and R17, aligned with df.
    """
    labs = cfg['labs']
    high, controlled, conflict = _lab_states(df, cfg)
    a1c = {"R07": _lab(df, 'A1Cresult', labs['a1c_high']),
           "R17": _lab(df, 'A1Cresult', labs['a1c_norm'])}
    glu = {"R07": _lab(df, 'max_glu_serum', labs['glucose_high']),
           "R17": _lab(df, 'max_glu_serum', labs['glucose_norm'])}
    out = {}
    for rule, state in (("R07", high), ("R17", controlled)):
        out[rule] = pd.Series(np.select(
            [state & a1c[rule] & glu[rule], state & a1c[rule], state & glu[rule], conflict],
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

    On HIGH (D25): F (+1) when a(insulin) in GIVEN, V (-1) when
    a(insulin) == 'No'. The +1 does not depend on compliance_reward (D26).
    HIGH uses labs.a1c_high, default [>7, >8]: above the A1C goal (D29).

    Source: ADA Standards 2008, S37: "Insulin is the preferred drug to treat
    hyperglycemia in most cases. (E)"; A1C goal <7%, 2008 S19.
    """
    high, _, _ = _lab_states(df, cfg)
    no_compliance = pd.Series(False, index=df.index)            # prescriptive: no C branch
    return _scores("R07", cfg, lambda d: _score(high & _action(df, d).eq("No"), no_compliance,
                                                high & _given(df, d), cfg=cfg))


def r17(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R17 (proscriptive, insulin and each secretagogue): no dose increase when glucose is controlled.

    On CONTROLLED (D25), for insulin, glimepiride, glyburide, glipizide and
    repaglinide: V (-1) when a(d) == 'Up', C when a(d) == 'No'. Down and
    Steady score 0 under both options (D32): lowering or keeping a dose at
    goal does not breach the hypoglycaemia caution.

    Source: ADA Standards 2008, S37: hypoglycaemia caution and insulin
    titration in hospital.
    """
    _, controlled, _ = _lab_states(df, cfg)
    return _scores("R17", cfg, lambda d: _score(controlled & _action(df, d).eq("Up"),
                                                controlled & _action(df, d).eq("No"), cfg=cfg))


def r11(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R11 (proscriptive, metformin): no metformin with a lactic-acidosis risk condition.

    On RCS (any of diag_1-3 grouped as cfg['diag_groups']['r11_conditions']:
    RenalFailure 584-586, COPD 490-496, Septicaemia 038): V (-1) when
    a(metformin) in GIVEN, C when a(metformin) == 'No'.

    Source: renal impairment and hypoxic states are metformin
    contraindications (ADA Standards, hospital section).
    """
    rcs = _diag(df, cfg, 'r11_conditions')
    return _scores("R11", cfg, lambda d: _score(rcs & _given(df, d),
                                                rcs & _action(df, d).eq("No"), cfg=cfg))


def r12(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R12 (proscriptive, each TZD d): no thiazolidinedione at the first visit.

    On is_first_visit == 1 (D30): V (-1) when a(d) in GIVEN, C when
    a(d) == 'No'. With no earlier visit, a TZD given here is taken as
    initiated in the hospital. This is the only rule that reads a flag.

    Source: ADA Standards 2007, S29: thiazolidinediones are "not suitable
    for initiation in the hospital".
    """
    _require(df, ['is_first_visit'])
    first = df['is_first_visit'].eq(1)
    return _scores("R12", cfg, lambda d: _score(first & _given(df, d),
                                                first & _action(df, d).eq("No"), cfg=cfg))


def _hf_contraindication(df, cfg, rule):
    """Shared R13/R14 body: on HF, V when a(d) in GIVEN, C when a(d) == 'No'."""
    hf = _diag(df, cfg, 'heart_failure')
    return _scores(rule, cfg, lambda d: _score(hf & _given(df, d), hf & _action(df, d).eq("No"),
                                               cfg=cfg))


def r13(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R13 (proscriptive, metformin): no metformin in heart failure.

    On HF (any of diag_1-3 grouped as cfg['diag_groups']['heart_failure'],
    ICD-9 428): V (-1) when a(metformin) in GIVEN, C when
    a(metformin) == 'No'.

    Source: ADA Standards 2008, S28: "In patients with treated CHF,
    metformin and TZD use are contraindicated. (C)"
    """
    return _hf_contraindication(df, cfg, "R13")


def r14(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R14 (proscriptive, each TZD d): no thiazolidinedione in heart failure.

    On HF: V (-1) when a(d) in GIVEN, C when a(d) == 'No'. TZDs cause fluid
    retention and can precipitate or worsen heart failure.

    Source: ADA Standards 2008, S28: "In patients with treated CHF,
    metformin and TZD use are contraindicated. (C)"
    """
    return _hf_contraindication(df, cfg, "R14")


def _tzd_given(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """TZD_GIVEN: a(d) in GIVEN for some d in drug_classes['thiazolidinediones']."""
    return pd.concat([_given(df, d) for d in cfg['drug_classes']['thiazolidinediones']],
                     axis=1).any(axis=1)


def r15(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    R15 (mixed, insulin): caution with insulin when a thiazolidinedione is given (D33).

    On TZD_GIVEN (a(rosiglitazone) or a(pioglitazone) in GIVEN, same visit):
    F (+1) when a(insulin) == 'Down', always (the doctor is taken to apply
    the caution; the reason for the reduction is not recorded); V (-1) when
    a(insulin) == 'Up'; C when a(insulin) == 'No'; Steady scores 0.
    Replaces the S5 rule R15' (TZD increased in a patient on insulin).

    Source: ADA Standards 2007, S18: "Caution ... concurrent insulin therapy
    ... is required. (C)". Down branch: pioglitazone (Actos) label §2.2
    (insulin dose "decreased by 10% to 25%") and §5.1 (fluid retention
    "most common ... in combination with insulin").
    """
    tzd = _tzd_given(df, cfg)
    return _scores("R15", cfg, lambda d: _score(tzd & _action(df, d).eq("Up"),
                                                tzd & _action(df, d).eq("No"),
                                                tzd & _action(df, d).eq("Down"), cfg=cfg))


RULES = {"R07": r07, "R11": r11, "R12": r12, "R13": r13, "R14": r14, "R15": r15, "R17": r17}


def rule_state_conditions(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    For each rule, the condition under which it can score a visit (its eligible visits).

    A rule is non-zero only on these visits, for any action:
    - R07: HIGH; R17: CONTROLLED (D25);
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
        "R17": controlled,
        "R11": _diag(df, cfg, 'r11_conditions'),
        "R12": df['is_first_visit'].eq(1),
        "R13": hf,
        "R14": hf,
        "R15": _tzd_given(df, cfg),
    }, index=df.index)


def validate_tier1_config(cfg: dict) -> None:
    """
    Raise ValueError if cfg['tier1'] is not a valid S5c config.

    Checks: weighting in WEIGHTINGS; compliance_reward a bool; every
    enabled rule listed in rules; every rule implemented; every drug in
    kept_medications; R12 and R14 drugs thiazolidinediones; R15 exactly
    [insulin].
    """
    t1, kept = cfg['tier1'], cfg['kept_medications']
    if t1.get('weighting') not in WEIGHTINGS:
        raise ValueError(f"tier1.weighting must be one of {WEIGHTINGS}, got {t1.get('weighting')!r}")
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


def _apply_precedence(part: pd.DataFrame) -> pd.DataFrame:
    """D28: on a visit where some drug of the rule scores -1, set the +1 of its other drugs to 0."""
    violated = part.lt(0).any(axis=1).to_numpy()[:, None]
    return part.mask(violated & part.gt(0).to_numpy(), 0).astype("int8")


def raw_scores(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Raw int8 <rule>__<drug> scores for every rule, after penalty precedence (D28), before weighting.

    A rule not in cfg['tier1']['enabled'] scores 0. Assumes a validated cfg
    (validate_tier1_config).
    """
    rules, enabled = cfg['tier1']['rules'], cfg['tier1']['enabled']
    parts = []
    for rule in rules:
        if rule in enabled:
            part = RULES[rule](df, cfg)
            part.index = df.index
            part = _apply_precedence(part)
        else:
            part = pd.DataFrame(0, index=df.index, dtype="int8",
                                columns=[f"{rule}__{d}" for d in rules[rule]])
        parts.append(part)
    return pd.concat(parts, axis=1)


def compute_tier1(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Every Tier-1 rule column, rule totals, per-drug totals and the Tier-1 sum.

    1. Raw scores per rule (rule functions, D26 switch included).
    2. Penalty precedence within each rule (D28).
    3. Weight w per rule (D27): 1 / (drugs in the rule) for 'per_rule',
       1 for 'none'.
    4. Columns:
       - <rule>__<drug> = raw x w;
       - <rule> = the sum over its drugs (in [-1, 1] with 'per_rule');
       - tier1__<drug> for every cfg['kept_medications'] drug = the sum
         over the rules attributed to that drug (0 if none);
       - tier1 = the sum over rules = the sum over tier1__<drug>.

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
    scores = pd.DataFrame({f"{rule}__{d}": raw[f"{rule}__{d}"].astype("float64") * rule_weight(rule, cfg)
                           for rule, drugs in rules.items() for d in drugs}, index=df.index)

    totals = pd.DataFrame({rule: scores[[f"{rule}__{d}" for d in drugs]].sum(axis=1)
                           for rule, drugs in rules.items()})
    by_drug = pd.DataFrame({
        f"tier1__{drug}": scores[[f"{rule}__{drug}" for rule, drugs in rules.items() if drug in drugs]]
        .sum(axis=1) for drug in kept})
    tier1 = totals.sum(axis=1).rename("tier1")
    return pd.concat([scores, totals, by_drug, tier1], axis=1).astype("float32")
