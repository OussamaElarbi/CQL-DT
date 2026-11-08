"""
Train-set diagnostics for the open design questions (D1-D8).

Reports numbers only: nothing here changes the data, the config or the
pipeline. The decisions are made from the output.

- D1 joint-action coverage -> flat vs factored action; support profile
  (descriptive: support filtering is handled by the behavioural-deviation
  constraint, Eq. 3.47-3.48, not by a count threshold).
- D2 association between sub-actions (descriptive: co-prescription only,
  it does not test outcome additivity).
- D3 marginal action imbalance -> CQL alpha range, minority sampling.
- D4 outcome balance across splits -> stratified split needed? (two-
  proportion z-test on the patient-level <30 share).
- D5 sparse one-hot state columns -> levels to remove or merge.
- D6 trajectory length and transition count (sliding window, Eq. 3.37)
  -> replay buffer size.
- D7 prevalence of the binary state flags (cfg['binary_columns'],
  pipeline decision D5) per split (descriptive).
- D8 aux columns (cfg['aux_columns'], pipeline decision D6): present for
  the rewards, absent from the state.

Reward-design diagnostics (Spec E3; IDs R1-R4 so they do not clash with
D1-D8 or the decisions D1-D22): how often the Tier-1 reward tells the agent
what to do, and four candidate causes when it does not.

- R1 how often each rule branch (sign) fires (descriptive).
- R2 where each rule could score (tier1.rule_state_conditions) vs where
  it did; the linkage budget (descriptive).
- R3 which lab makes a visit HIGH (R07) or CONTROLLED (R17), and how
  often a drug is given without any lab (descriptive).
- R4 action variation and the association of the actions with
  readmission: unadjusted (chi-square, Cramér's V, risk difference and
  ratio) and adjusted for the state (logistic regression, LR test).

Every statistic is computed on the train split, except D4 and D7, which
compare the three splits, and the R4 validation AUC. Each function returns
its result and writes it to <processed_dir>/diagnostics/<id>_<name>.csv (or
.json); write_summary collects the key numbers and decision rules into
SUMMARY.md.

Input: the final splits after Phases 4-6, as written by scripts/preprocess.py
(data/processed/<name>/<name>.csv). R1-R4 also read the Phase 3 cohort
(preprocessed_data.csv: raw labs, raw ICD-9 codes) and the reward table
(rewards/rewards.csv, Spec S5), both restricted to the train patients.
"""

import itertools
import json
import warnings
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from scipy.stats import chi2_contingency, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.rewards.tier1 import GIVEN, RULE_KIND, _linked, lab_source, rule_signs, rule_state_conditions

# decision-rule thresholds (train_diagnostics_spec.md)
COVERAGE_LEVELS = (0.95, 0.99)          # D1: K95, K99
FLAT_K99_MAX = 200                      # D1: K99 <= ~200 -> flat joint action
SUPPORT_LEVELS = (5, 10, 20, 50)        # D1: support profile, joint actions seen >= n times
RARE_CHANGE_SHARE = 0.01                # D3: Down + Up share below this is flagged
STRATIFY_ALPHA = 0.05                   # D4: any p < this -> consider stratifying
RARE_PREVALENCE = 0.001                 # D5: 0 < prevalence < this -> rare
HORIZON = 3                             # D6: sliding-window horizon H (Eq. 3.37)
# Table 3.16 value from the 45,416-visit cohort; update after Table 3.16 is revised
THESIS_REPLAY_BUFFER = 30_263           # D6: thesis Table 3.16

# reward-design thresholds (Spec E3)
JOINT_MIN_VISITS = 20                   # R4c: joint regimens seen fewer times are pooled as 'other'
NEGLIGIBLE_V = 0.1                      # R4: Cramér's V below this -> negligible (Cohen 1988)
# R4d: Claude's judgement thresholds, not from the literature
MIN_DELTA_AUC = 0.01                    # ΔAUC below this and ...
MIN_DELTA_R2 = 0.005                    # ... Δ McFadden R² below this -> no meaningful adjusted association
Z95 = 1.96                              # R4c: 95% Wald intervals
LAB_SOURCES = ["A1C only", "glucose only", "both agree", "CONFLICT"]   # R3, as tier1.lab_source

READMITTED_LEVELS = ["NO", ">30", "<30"]
CHANGE_LEVELS = ["Down", "Up"]


def _out_dir(cfg: dict) -> Path:
    """<processed_dir>/diagnostics, created if missing."""
    path = Path(cfg['processed_dir']) / "diagnostics"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def ensure_action_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Make sure the 5 categorical action_<name> columns are present.

    A missing column is rebuilt from its one-hot columns
    action_<name>__<level> (exactly one 1 per row required).

    Parameters
    ----------
    df : pd.DataFrame
        A final split.
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key.

    Returns
    -------
    pd.DataFrame
        Copy of df with every action_<name> column, as strings.

    Raises
    ------
    KeyError
        If an action column and its one-hot columns are both missing.
    ValueError
        If a one-hot row does not have exactly one 1.
    """
    acfg = cfg['action_space']
    levels = acfg['status_levels']
    out = df.copy()
    for col in acfg['sub_actions']:
        if col in out.columns:
            out[col] = out[col].astype(str)
            continue
        onehot = [f"{col}__{level}" for level in levels]
        missing = set(onehot) - set(out.columns)
        if missing:
            raise KeyError(f"{col} and its one-hot columns are missing: {sorted(missing)}")
        values = out[onehot].to_numpy()
        if not (values.sum(axis=1) == 1).all():
            raise ValueError(f"{col}: one-hot rows without exactly one 1.")
        out[col] = np.asarray(levels, dtype=object)[values.argmax(axis=1)]
    return out


def joint_action_coverage(train: pd.DataFrame, cfg: dict) -> dict:
    """
    D1: how many joint actions cover the train encounters.

    The joint action is the sub-action levels joined with '|'. The full
    frequency table (joint_action, count, share, cum_share; most frequent
    first, ties by name) is written to D1_joint_action_freq.csv, and the
    returned dict to D1_joint_action_coverage.json.

    Returns
    -------
    dict
        n_rows; n_possible (levels ** sub-actions); n_distinct; K95 and K99
        (number of most frequent joint actions reaching 95% / 99% of rows);
        n_singletons (observed once); by_threshold: for each n in
        SUPPORT_LEVELS, n_actions_ge_n and coverage_ge_n (share of rows
        whose joint action is observed at least n times). by_threshold
        describes the support of the data; it is not a masking rule.
    """
    acfg = cfg['action_space']
    cols = list(acfg['sub_actions'])
    joint = train[cols].astype(str).agg("|".join, axis=1)

    freq = (joint.value_counts().rename_axis("joint_action").reset_index()
            .sort_values(["count", "joint_action"], ascending=[False, True], ignore_index=True))
    total = int(freq["count"].sum())
    cum_count = freq["count"].cumsum()
    freq["share"] = freq["count"] / total
    freq["cum_share"] = cum_count / total
    out = _out_dir(cfg)
    freq.to_csv(out / "D1_joint_action_freq.csv", index=False)

    counts = freq["count"]
    result = {
        "n_rows": total,
        "n_possible": len(acfg['status_levels']) ** len(cols),
        "n_distinct": len(freq),
        # integer comparison avoids float error in the cumulative share
        **{f"K{round(p * 100)}": int((cum_count < p * total).sum() + 1) for p in COVERAGE_LEVELS},
        "n_singletons": int((counts == 1).sum()),
        "by_threshold": {
            str(n): {
                "n_actions_ge_n": int((counts >= n).sum()),
                "coverage_ge_n": float(counts[counts >= n].sum() / total),
            }
            for n in SUPPORT_LEVELS
        },
    }
    _write_json(result, out / "D1_joint_action_coverage.json")
    return result


def subaction_dependence(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    D2: Cramér's V for every pair of sub-actions (descriptive).

    V measures co-prescription association between two sub-actions. It does
    not test whether their effects on the outcome are additive, so it does
    not decide flat vs factored Q.

    V = sqrt(chi2 / (N * (min(r, c) - 1))) on the crosstab of the two
    sub-actions, after dropping all-zero rows and columns. chi2 is
    uncorrected (no Yates correction), as in the definition of V. A pair
    whose table has fewer than 2 rows or columns gets NaN.

    Returns
    -------
    pd.DataFrame
        One row per pair (sub_action_a, sub_action_b, cramers_v, chi2,
        p_value, dof, n), sorted by cramers_v descending. Written to
        D2_subaction_cramers_v.csv.
    """
    cols = list(cfg['action_space']['sub_actions'])
    rows = []
    for a, b in itertools.combinations(cols, 2):
        table = pd.crosstab(train[a].astype(str), train[b].astype(str))
        table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
        n = int(table.to_numpy().sum())
        k = min(table.shape)
        if k < 2:
            chi2 = p_value = v = np.nan
            dof = 0
        else:
            chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
            v = np.sqrt(chi2 / (n * (k - 1)))
        rows.append({"sub_action_a": a, "sub_action_b": b, "cramers_v": v,
                     "chi2": chi2, "p_value": p_value, "dof": int(dof), "n": n})

    result = (pd.DataFrame(rows)
              .sort_values("cramers_v", ascending=False, ignore_index=True, na_position="last"))
    result.to_csv(_out_dir(cfg) / "D2_subaction_cramers_v.csv", index=False)
    return result


def subaction_marginals(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    D3: share of each level per sub-action.

    Returns
    -------
    pd.DataFrame
        Levels (status_levels order, 0 included) x sub-actions. Written to
        D3_subaction_marginals.csv.
    """
    acfg = cfg['action_space']
    levels = acfg['status_levels']
    result = pd.DataFrame({
        col: train[col].astype(str).value_counts(normalize=True).reindex(levels, fill_value=0.0)
        for col in acfg['sub_actions']
    })
    result.index.name = "level"
    result.to_csv(_out_dir(cfg) / "D3_subaction_marginals.csv")
    return result


def readmission_by_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                         cfg: dict) -> pd.DataFrame:
    """
    D4: readmitted distribution per split, at encounter and patient level.

    patient_any_<30 of val and test is compared with train by a two-sided
    two-proportion z-test over patients (_two_proportion_z). The
    encounter-level shares are descriptive only: encounters are clustered
    within patients, so they are not independent observations.

    Returns
    -------
    pd.DataFrame
        One row per split: encounters, patients, the encounter-level shares
        of NO, >30 and <30 (enc_<level>), patient_any_<30 (the share of
        patients with at least one <30 encounter), and z_vs_train /
        p_vs_train for val and test (NaN for train). Written to
        D4_readmission_by_split.csv.
    """
    group_by = cfg['split']['group_by']
    rows = {}
    for name, df in {"train": train, "val": val, "test": test}.items():
        label = df['readmitted'].astype(str)
        shares = label.value_counts(normalize=True).reindex(READMITTED_LEVELS, fill_value=0.0)
        rows[name] = {
            "encounters": len(df),
            "patients": df[group_by].nunique(),
            **{f"enc_{level}": shares[level] for level in READMITTED_LEVELS},
            "patient_any_<30": label.eq("<30").groupby(df[group_by]).any().mean(),
        }
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "split"

    share, n = result["patient_any_<30"], result["patients"]
    result["z_vs_train"] = result["p_vs_train"] = np.nan
    for name in ("val", "test"):
        z, p_value = _two_proportion_z(share["train"], n["train"], share[name], n[name])
        result.loc[name, ["z_vs_train", "p_vs_train"]] = [z, p_value]
    result.to_csv(_out_dir(cfg) / "D4_readmission_by_split.csv")
    return result


def _two_proportion_z(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """Two-sided two-proportion z-test with pooled proportion; returns (z, p_value)."""
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    return float(z), float(2 * norm.sf(abs(z)))


def sparse_onehot_columns(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    D5: prevalence of every one-hot state column.

    State one-hot columns are the names containing '__' that do not start
    with 'action_' (prev_action_* are included). all_zero: count == 0;
    rare: 0 < prevalence < RARE_PREVALENCE.

    Returns
    -------
    pd.DataFrame
        column, count, prevalence, all_zero, rare; sorted by prevalence
        ascending (ties by name). Written to D5_onehot_prevalence.csv.
    """
    cols = [c for c in train.columns if "__" in c and not c.startswith("action_")]
    result = pd.DataFrame({
        "column": cols,
        "count": train[cols].sum().to_numpy().astype(int),
        "prevalence": train[cols].mean().to_numpy(),
    })
    result["all_zero"] = result["count"] == 0
    result["rare"] = (result["prevalence"] > 0) & (result["prevalence"] < RARE_PREVALENCE)
    result = result.sort_values(["prevalence", "column"], ignore_index=True)
    result.to_csv(_out_dir(cfg) / "D5_onehot_prevalence.csv", index=False)
    return result


def trajectory_stats(train: pd.DataFrame, cfg: dict) -> dict:
    """
    D6: encounters per patient (T_i) and transition count.

    n_transitions_sliding_window follows thesis Eq. 3.37 with horizon
    H = HORIZON (3): a window of H consecutive encounters slides over each
    trajectory and contributes H - 1 transitions, so a patient with
    T_i >= H gives (T_i - H + 1) * (H - 1) transitions and a patient with
    T_i = 2 gives 1. n_transitions_unique = sum of (T_i - 1) counts each
    consecutive pair once. matches_thesis compares the sliding-window count
    with the replay buffer size in Table 3.16.

    Returns
    -------
    dict
        n_patients, n_encounters, T_describe, T_distribution, horizon,
        n_transitions_sliding_window, n_transitions_unique,
        thesis_replay_buffer and matches_thesis. Written to
        D6_trajectory_stats.json.

    Raises
    ------
    ValueError
        If a patient has fewer than cfg['min_encounters_per_patient']
        encounters.
    """
    T = train.groupby(cfg['split']['group_by']).size()
    if T.min() < cfg['min_encounters_per_patient']:
        raise ValueError(f"A patient has {T.min()} encounters, below "
                         f"min_encounters_per_patient={cfg['min_encounters_per_patient']}.")
    # Eq. 3.37: T_i >= H -> (T_i - H + 1) windows x (H - 1) transitions; shorter -> T_i - 1
    per_patient = np.where(T >= HORIZON, (T - HORIZON + 1) * (HORIZON - 1), T - 1)
    n_sliding = int(per_patient.sum())

    result = {
        "n_patients": int(len(T)),
        "n_encounters": int(T.sum()),
        "T_describe": {k: float(v) for k, v in T.describe().items()},
        "T_distribution": {str(k): int(v) for k, v in T.value_counts().sort_index().items()},
        "horizon": HORIZON,
        "n_transitions_sliding_window": n_sliding,
        "n_transitions_unique": int((T - 1).sum()),
        "thesis_replay_buffer": THESIS_REPLAY_BUFFER,
        "matches_thesis": n_sliding == THESIS_REPLAY_BUFFER,
    }
    _write_json(result, _out_dir(cfg) / "D6_trajectory_stats.json")
    return result


def binary_state_columns(splits: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """
    D7: count and prevalence of every binary state flag, per split (descriptive).

    The flags are cfg['binary_columns'] (missing_data_flag,
    regimen_change_flag; pipeline decision D5). The extra row 'all_flags'
    counts the encounters where every flag is 1 (the overlap).

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        Split name -> final split.
    cfg : dict
        Parsed preprocess.yaml, with a 'binary_columns' key.

    Returns
    -------
    pd.DataFrame
        One row per (column, split): column, split, encounters, count,
        prevalence. Written to D7_binary_flags.csv.
    """
    cols = list(cfg['binary_columns'])
    rows = []
    for name, df in splits.items():
        flags = {col: df[col].eq(1) for col in cols}
        flags["all_flags"] = pd.concat(flags.values(), axis=1).all(axis=1)
        rows.extend({"column": col, "split": name, "encounters": len(df),
                     "count": int(mask.sum()), "prevalence": float(mask.mean())}
                    for col, mask in flags.items())
    result = pd.DataFrame(rows)
    result.to_csv(_out_dir(cfg) / "D7_binary_flags.csv", index=False)
    return result


def aux_columns_check(train: pd.DataFrame, cfg: dict) -> dict:
    """
    D8: the aux columns are in the split files but not in the state.

    Checks, on train: the value counts of change; is_first_visit sums to
    the number of patients (exactly one first visit each); and no
    cfg['aux_columns'] name is in feature_columns.json["state_columns"].

    Parameters
    ----------
    train : pd.DataFrame
        Train split.
    cfg : dict
        Parsed preprocess.yaml, with 'aux_columns', 'processed_dir' and
        'split' keys.

    Returns
    -------
    dict
        change_counts, is_first_visit_sum, n_patients, first_visit_ok,
        aux_columns, aux_in_state, aux_absent_from_state and passed.
        Written to D8_aux_columns.json.
    """
    aux = list(cfg['aux_columns'])
    feature_cols = json.loads((Path(cfg['processed_dir']) / "feature_columns.json").read_text())
    n_patients = int(train[cfg['split']['group_by']].nunique())
    first_sum = int(train["is_first_visit"].sum())
    aux_in_state = sorted(set(aux) & set(feature_cols["state_columns"]))
    result = {
        "change_counts": {str(k): int(v) for k, v in train["change"].value_counts().items()},
        "is_first_visit_sum": first_sum,
        "n_patients": n_patients,
        "first_visit_ok": first_sum == n_patients,
        "aux_columns": aux,
        "aux_missing_from_split": sorted(set(aux) - set(train.columns)),
        "aux_in_state": aux_in_state,
        "aux_absent_from_state": not aux_in_state,
    }
    result["passed"] = (result["first_visit_ok"] and result["aux_absent_from_state"]
                        and not result["aux_missing_from_split"])
    _write_json(result, _out_dir(cfg) / "D8_aux_columns.json")
    return result


# --- Reward-design diagnostics (R1-R4, Spec E3) ----------------------------------

def _fired_branches(rewards: pd.DataFrame, rule_cfg: dict) -> pd.DataFrame:
    """
    Boolean <rule>- / <rule>+ per visit: some <rule>__<drug> column is < 0 / > 0.

    Rules and drugs are read from the <rule>__<drug> columns (rules in
    column order, the - branch before the +); the branches are the non-zero
    tier1.rule_signs of each rule, so a proscriptive rule has no + branch
    under Option 2. The columns are float (weighted): only their sign is
    used. Penalty precedence (D28) means no visit fires both branches of a
    rule.
    """
    rules = {}
    for col in rewards.columns:
        rule, _, drug = col.partition("__")
        if rule in RULE_KIND and drug:
            rules.setdefault(rule, []).append(col)
    out = {}
    for rule, cols in rules.items():
        values = rewards[cols].to_numpy(dtype="float64")
        for sign in sorted(rule_signs(rule, rule_cfg) - {0}):
            out[f"{rule}{'+' if sign > 0 else '-'}"] = (np.sign(values) == sign).any(axis=1)
    return pd.DataFrame(out, index=rewards.index)


def _align(rewards: pd.DataFrame, encounter_ids: pd.Series) -> pd.DataFrame:
    """rewards in the order of encounter_ids, with a fresh RangeIndex; raises if an id is missing."""
    missing = set(encounter_ids) - set(rewards['encounter_id'])
    if missing:
        raise KeyError(f"{len(missing)} encounter_id(s) missing from rewards.")
    return rewards.set_index('encounter_id').loc[encounter_ids].reset_index()


def reward_coverage(rewards_tr: pd.DataFrame, rule_cfg: dict, cfg: dict) -> pd.DataFrame:
    """
    R1: how often the Tier-1 rules fire on train visits (descriptive).

    - branch: visits where each branch fires (_fired_branches);
    - visit: visits with any rule != 0 (any <rule>__<drug> != 0), any
      penalty, any reward, and both a penalty and a reward (from
      different rules, D28);
    - tier1: the distribution of the tier1 sum (float, weighted by D27).

    Parameters
    ----------
    rewards_tr : pd.DataFrame
        rewards.csv rows of the train patients.
    rule_cfg : dict
        Reward config merged by src.rewards.build.rule_config, with the
        settings rewards.csv was built with.
    cfg : dict
        Parsed preprocess.yaml, with 'processed_dir'.

    Returns
    -------
    pd.DataFrame
        section, item, visits, share (of train visits). Written to
        R1_reward_coverage.csv.
    """
    fired = _fired_branches(rewards_tr, rule_cfg)
    penalty = fired[[b for b in fired if b.endswith("-")]].any(axis=1)
    reward = fired[[b for b in fired if b.endswith("+")]].any(axis=1)
    visit = {"any rule != 0": fired.any(axis=1), "any penalty": penalty, "any reward": reward,
             "penalty and reward": penalty & reward}
    tier1 = rewards_tr['tier1'].astype("float64").round(4).value_counts().sort_index()

    rows = ([("branch", b, int(fired[b].sum())) for b in fired]
            + [("visit", name, int(mask.sum())) for name, mask in visit.items()]
            + [("tier1", f"{value:+g}" if value else "0", int(count)) for value, count in tier1.items()])
    result = pd.DataFrame(rows, columns=["section", "item", "visits"])
    result["share"] = result["visits"] / len(rewards_tr)
    result.to_csv(_out_dir(cfg) / "R1_reward_coverage.csv", index=False)
    return result


def rule_eligibility(cohort_tr: pd.DataFrame, rewards_tr: pd.DataFrame, rule_cfg: dict,
                     cfg: dict) -> pd.DataFrame:
    """
    R2: where each rule could score (eligible) vs where it did (descriptive).

    Eligible = tier1.rule_state_conditions, one condition per rule: the
    visits where some action makes the rule non-zero (R15's condition
    depends on the TZD action, D31). Fired = some <rule>__<drug> != 0,
    split into fired_neg (< 0) and fired_pos (> 0) by _fired_branches.
    Total: visits where any rule is eligible, and where any fired.
    Linkage budget (D17, no rule uses it since S5c): first visits, flagged
    visits (not first, some linked_requires.zero_flags flag set) and linked
    visits; the three partition the train visits.

    Parameters
    ----------
    cohort_tr : pd.DataFrame
        Phase 3 cohort rows of the train patients.
    rewards_tr : pd.DataFrame
        rewards.csv rows of the train patients.
    rule_cfg : dict
        Reward config merged by src.rewards.build.rule_config.
    cfg : dict
        Parsed preprocess.yaml, with 'processed_dir'.

    Returns
    -------
    pd.DataFrame
        section, item, visits (eligible, or the linkage count), share (of
        train visits), fired, fired_neg, fired_pos,
        fired_share_of_eligible. Written to R2_rule_eligibility.csv.

    Raises
    ------
    ValueError
        If a rule fires on a visit where it is not eligible.
    """
    cohort_tr = cohort_tr.reset_index(drop=True)
    eligible = rule_state_conditions(cohort_tr, rule_cfg)
    rewards = _align(rewards_tr, cohort_tr['encounter_id'])
    branches = _fired_branches(rewards, rule_cfg)
    none = pd.Series(False, index=rewards.index)
    neg = pd.DataFrame({r: branches.get(f"{r}-", none) for r in eligible})
    pos = pd.DataFrame({r: branches.get(f"{r}+", none) for r in eligible})
    fired = neg | pos
    outside = (fired & ~eligible).sum()
    if outside.any():
        raise ValueError(f"Rules fire where not eligible: {outside[outside > 0].to_dict()}")

    rows = [{"section": "rule", "item": r, "visits": int(eligible[r].sum()), "fired": int(fired[r].sum()),
             "fired_neg": int(neg[r].sum()), "fired_pos": int(pos[r].sum())} for r in eligible]
    rows.append({"section": "total", "item": "any rule", "visits": int(eligible.any(axis=1).sum()),
                 "fired": int(fired.any(axis=1).sum()), "fired_neg": int(neg.any(axis=1).sum()),
                 "fired_pos": int(pos.any(axis=1).sum())})
    first = cohort_tr['is_first_visit'].eq(1)
    linked = _linked(cohort_tr, rule_cfg)
    linkage = {"first visits": first, "flagged visits": ~first & ~linked, "linked visits": linked}
    rows += [{"section": "linkage", "item": name, "visits": int(mask.sum())} for name, mask in linkage.items()]

    result = pd.DataFrame(rows)
    result.insert(3, "share", result["visits"] / len(cohort_tr))
    result["fired_share_of_eligible"] = result["fired"] / result["visits"].where(result["section"] != "linkage")
    result.to_csv(_out_dir(cfg) / "R2_rule_eligibility.csv", index=False)
    return result


def lab_dependence(cohort_tr: pd.DataFrame, rewards_tr: pd.DataFrame, rule_cfg: dict,
                   cfg: dict) -> pd.DataFrame:
    """
    R3: which lab sets the R07 / R17 state, and how often drugs are given without a lab (descriptive).

    - labs: A1C measured, glucose measured, either (A1Cresult /
      max_glu_serum != 'None'), share of train visits.
    - R07 / R17 lab source (tier1.lab_source, D25): eligible visits split
      into A1C only, glucose only, both agree, and the CONFLICT visits
      (A1C and glucose disagree, so neither rule scores); with the visits
      where the rule is < 0 and > 0. Shares are of the rule's eligible
      visits plus the CONFLICT visits.
    - drug given (a in GIVEN) with any lab: for any kept drug, insulin
      (R07) and any R17 drug, the visits where it is given and the share
      of them with A1C or glucose measured. A drug given without a lab
      cannot be scored by R07 or R17 (D18).

    Parameters
    ----------
    cohort_tr : pd.DataFrame
        Phase 3 cohort rows of the train patients.
    rewards_tr : pd.DataFrame
        rewards.csv rows of the train patients.
    rule_cfg : dict
        Reward config merged by src.rewards.build.rule_config.
    cfg : dict
        Parsed preprocess.yaml, with 'processed_dir'.

    Returns
    -------
    pd.DataFrame
        section, item, visits, share, share_of (the denominator of share),
        neg, pos (rule sections only). Written to R3_lab_dependence.csv.

    Raises
    ------
    ValueError
        If R07 or R17 is non-zero on a visit with no lab source.
    """
    cohort_tr = cohort_tr.reset_index(drop=True)
    rewards = _align(rewards_tr, cohort_tr['encounter_id'])
    sources = lab_source(cohort_tr, rule_cfg)
    a1c = cohort_tr['A1Cresult'].astype(object).ne("None")
    glu = cohort_tr['max_glu_serum'].astype(object).ne("None")
    any_lab = a1c | glu
    n = len(cohort_tr)
    rows = []

    def add(section, item, mask, base, base_name, rule=None):
        row = {"section": section, "item": item, "visits": int(mask.sum()),
               "share": int(mask.sum()) / base if base else np.nan, "share_of": base_name}
        if rule:
            row.update(neg=int((mask & rewards[rule].lt(0)).sum()), pos=int((mask & rewards[rule].gt(0)).sum()))
        rows.append(row)

    for name, mask in {"A1C measured": a1c, "glucose measured": glu, "either measured": any_lab}.items():
        add("labs", name, mask, n, "train visits")

    for rule, state in (("R07", "HIGH"), ("R17", "CONTROLLED")):
        unsourced = rewards[rule].ne(0) & ~sources[rule].isin(LAB_SOURCES[:3])
        if unsourced.any():
            raise ValueError(f"{rule} is non-zero on {int(unsourced.sum())} visits with no lab source.")
        section = f"{rule}: lab source"
        base = int(sources[rule].isin(LAB_SOURCES).sum())
        for source in LAB_SOURCES:
            add(section, source, sources[rule].eq(source), base, f"{state} + CONFLICT visits", rule)

    given = {d: cohort_tr[f"action_{d}"].astype(object).isin(GIVEN) for d in rule_cfg['kept_medications']}
    groups = {"any kept drug": list(given), "insulin (R07)": ["insulin"],
              "any R17 drug": list(rule_cfg['tier1']['rules']['R17'])}
    for name, drugs in groups.items():
        mask = pd.concat([given[d] for d in drugs], axis=1).any(axis=1)
        add("drug given", name, mask, n, "train visits")
        add("drug given", f"{name}, with any lab", mask & any_lab, int(mask.sum()), f"{name} given")

    result = pd.DataFrame(rows)
    result.to_csv(_out_dir(cfg) / "R3_lab_dependence.csv", index=False)
    return result


def _association(levels: pd.Series, y: pd.Series) -> dict:
    """
    Chi-square test of levels x y (uncorrected) and three V statistics.

    k = min(rows, cols) after dropping all-zero rows and columns:
    cramers_v = sqrt(chi2 / (n (k-1))); noise_floor_v0 = sqrt(df / (n (k-1))),
    the V expected with no association (E[chi2] = df); excess_v =
    sqrt(max(chi2 - df, 0) / (n (k-1))), the association left after
    removing what chance alone produces.
    """
    table = pd.crosstab(levels, y)
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    n, k = int(table.to_numpy().sum()), min(table.shape)
    chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
    scale = n * (k - 1)
    return {"n": n, "levels": table.shape[0], "k": k, "chi2": chi2, "df": int(dof), "p_value": p_value,
            "cramers_v": np.sqrt(chi2 / scale), "noise_floor_v0": np.sqrt(dof / scale),
            "excess_v": np.sqrt(max(chi2 - dof, 0) / scale)}


def _lt30_rates(levels: pd.Series, lt30: pd.Series, order: list | None = None) -> pd.DataFrame:
    """Visits, <30 count and <30 rate per level (in order if given, else most frequent first)."""
    out = lt30.groupby(levels).agg(visits="size", lt30="sum")
    out = out.reindex([lvl for lvl in order if lvl in out.index]) if order else \
        out.sort_values("visits", ascending=False)
    out["rate_lt30"] = out["lt30"] / out["visits"]
    return out.rename_axis("level").reset_index()


def _risk_2x2(exposed: pd.Series, event: pd.Series) -> dict:
    """
    Risk difference and risk ratio of event, exposed vs not, with 95% Wald CIs.

    RD = p1 - p0 ± Z95 sqrt(p1(1-p1)/n1 + p0(1-p0)/n0);
    RR = p1 / p0, CI exp(ln RR ± Z95 sqrt(1/a - 1/n1 + 1/c - 1/n0)), with
    a, c the events among the exposed and the unexposed.
    """
    n1, n0 = int(exposed.sum()), int((~exposed).sum())
    a, c = int((event & exposed).sum()), int((event & ~exposed).sum())
    p1, p0 = a / n1, c / n0
    se_rd = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    se_log_rr = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    rr = p1 / p0
    return {"n1": n1, "events1": a, "p1": p1, "n0": n0, "events0": c, "p0": p0,
            "rd": p1 - p0, "rd_lo": p1 - p0 - Z95 * se_rd, "rd_hi": p1 - p0 + Z95 * se_rd,
            "rr": rr, "rr_lo": rr * np.exp(-Z95 * se_log_rr), "rr_hi": rr * np.exp(Z95 * se_log_rr)}


def _decode_onehot(df: pd.DataFrame, col: str) -> pd.Series:
    """The level of col from its one-hot state columns <col>__<level> (exactly one 1 per row)."""
    onehot = [c for c in df.columns if c.startswith(f"{col}__")]
    values = df[onehot].to_numpy()
    if not (values.sum(axis=1) == 1).all():
        raise ValueError(f"{col}: one-hot rows without exactly one 1.")
    return pd.Series(np.asarray([c.removeprefix(f"{col}__") for c in onehot], dtype=object)
                     [values.argmax(axis=1)], index=df.index, name=col)


def _adjusted_logit(train: pd.DataFrame, val: pd.DataFrame, feature_cols: dict) -> pd.DataFrame:
    """
    R4d: do the actions improve a state-only model of <30 readmission?

    M0 = the state columns; M1 = M0 plus the action indicators other than
    __No ('No' is the reference level). Both are unpenalised logistic
    regressions fit on train. LL = -n log_loss (unnormalised); LR =
    2 (LL1 - LL0) ~ chi2 with df = number of action indicators; McFadden
    R² = 1 - LL / LL_null, LL_null from the train <30 rate. AUC on val.
    """
    state = list(feature_cols['state_columns'])
    actions = [c for c in feature_cols['action_indicator_columns'] if not c.endswith("__No")]
    y_tr = train['readmitted'].astype(str).eq("<30").to_numpy()
    y_va = val['readmitted'].astype(str).eq("<30").to_numpy()
    n = len(y_tr)
    ll_null = -n * log_loss(y_tr, np.full(n, y_tr.mean()))

    rows = {}
    for name, cols in (("M0", state), ("M1", state + actions)):
        # C=inf: unpenalised fit, the same as penalty=None (deprecated since sklearn 1.8);
        # sklearn 1.8 still warns that it treats C=inf as penalty=None, which is the intent
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting penalty=None", category=UserWarning)
            model = LogisticRegression(C=np.inf, max_iter=5000).fit(train[cols], y_tr)
        ll = -n * log_loss(y_tr, model.predict_proba(train[cols])[:, 1])
        rows[name] = {"n_features": len(cols), "log_lik": ll, "mcfadden_r2": 1 - ll / ll_null,
                      "val_auc": roc_auc_score(y_va, model.predict_proba(val[cols])[:, 1]),
                      "converged": bool(model.n_iter_[0] < model.max_iter)}
    m0, m1 = rows["M0"], rows["M1"]
    lr = 2 * (m1["log_lik"] - m0["log_lik"])
    delta_auc, delta_r2 = m1["val_auc"] - m0["val_auc"], m1["mcfadden_r2"] - m0["mcfadden_r2"]
    rows["M1 - M0"] = {"n_features": len(actions), "log_lik": m1["log_lik"] - m0["log_lik"],
                       "mcfadden_r2": delta_r2, "val_auc": delta_auc,
                       "lr_stat": lr, "lr_df": len(actions), "lr_p": chi2_dist.sf(lr, len(actions)),
                       "meaningful": not (delta_auc < MIN_DELTA_AUC and delta_r2 < MIN_DELTA_R2)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


def action_variation_and_outcome(train: pd.DataFrame, val: pd.DataFrame, cohort_tr: pd.DataFrame,
                                 feature_cols: dict, cfg: dict) -> dict[str, pd.DataFrame]:
    """
    R4: is there anything for the agent to learn from the actions?

    (a) variation: visits with no Up/Down in any drug, the change share
    (Down + Up) per drug, distinct joint actions and the share of the most
    common one and the top 5.
    (b, c) outcome: for each drug, any dose change (Up/Down in some drug)
    and the joint regimen (seen in >= JOINT_MIN_VISITS visits, the rest
    'other'), the action level x readmitted (NO / >30 / <30) table:
    chi-square, Cramér's V, noise floor V0 and excess V (_association),
    and the <30 rate per level. Comparators, with the same statistics:
    discharge_disposition_id and diag_1 as grouped in the state, and
    number_inpatient in quartiles of equal size (ranks with ties broken by
    row order, because 0 and 1 alone cover more than half of the visits;
    the V of this comparator depends on that tie order). 2x2
    risk difference and ratio of <30 for insulin Up vs other and any
    change vs none (_risk_2x2). These are unadjusted associations, not
    causal effects (confounding by indication).
    (d) adjusted: _adjusted_logit.

    Parameters
    ----------
    train, val : pd.DataFrame
        Final splits, with the action_<drug> columns (ensure_action_columns).
    cohort_tr : pd.DataFrame
        Phase 3 cohort rows of the train patients, in train row order (for
        the raw number_inpatient).
    feature_cols : dict
        feature_columns.json.
    cfg : dict
        Parsed preprocess.yaml, with 'action_space' and 'processed_dir'.

    Returns
    -------
    dict[str, pd.DataFrame]
        variation (item, visits, share) -> R4_action_variation.csv;
        rates (table, level, visits, lt30, rate_lt30) -> R4_outcome_by_action.csv;
        association (one row per table) -> R4_association.csv;
        risk (one row per 2x2 table) -> R4_risk_2x2.csv;
        logit (M0, M1, M1 - M0) -> R4_adjusted_logit.csv.

    Raises
    ------
    ValueError
        If cohort_tr is not in train row order.
    """
    if not np.array_equal(train['encounter_id'].to_numpy(), cohort_tr['encounter_id'].to_numpy()):
        raise ValueError("cohort_tr must have the train encounter_ids in train row order.")
    acfg = cfg['action_space']
    cols, levels = list(acfg['sub_actions']), list(acfg['status_levels'])
    acts = train[cols].astype(str)
    y = train['readmitted'].astype(str)
    lt30 = y.eq("<30")
    n = len(train)

    # (a)
    changed = acts.isin(CHANGE_LEVELS)
    any_change = changed.any(axis=1)
    joint = acts.agg("|".join, axis=1)
    counts = joint.value_counts()
    variation = pd.DataFrame(
        [("no Up/Down in any drug", int((~any_change).sum()))]
        + [(f"change share: {c.removeprefix('action_')}", int(changed[c].sum())) for c in cols]
        + [("distinct joint actions", len(counts)),
           (f"most common joint action: {counts.index[0]}", int(counts.iloc[0])),
           ("top 5 joint actions", int(counts.iloc[:5].sum()))],
        columns=["item", "visits"])
    variation["share"] = (variation["visits"] / n).where(variation["item"] != "distinct joint actions")

    # (b, c)
    change_label = any_change.map({True: "change", False: "no change"})
    tables = {
        **{f"drug: {c.removeprefix('action_')}": (acts[c], "action", levels) for c in cols},
        "any dose change": (change_label, "action", ["no change", "change"]),
        "joint regimen": (joint.where(joint.map(counts) >= JOINT_MIN_VISITS, "other"), "action", None),
        "discharge_disposition_id": (_decode_onehot(train, "discharge_disposition_id"), "comparator", None),
        "diag_1 group": (_decode_onehot(train, "diag_1"), "comparator", None),
        "number_inpatient quartile": (
            pd.qcut(cohort_tr['number_inpatient'].rank(method="first"), 4,
                    labels=["Q1", "Q2", "Q3", "Q4"]).astype(str).set_axis(train.index),
            "comparator", ["Q1", "Q2", "Q3", "Q4"]),
    }
    association = pd.DataFrame([{"table": name, "kind": kind, **_association(lv, y)}
                                for name, (lv, kind, _) in tables.items()])
    association["negligible"] = association["cramers_v"] < NEGLIGIBLE_V
    rates = pd.concat([_lt30_rates(lv, lt30, order).assign(table=name)
                       for name, (lv, _, order) in tables.items()], ignore_index=True)
    rates = rates[["table", "level", "visits", "lt30", "rate_lt30"]]
    risk = pd.DataFrame([
        {"comparison": "insulin Up vs other", **_risk_2x2(acts['action_insulin'].eq("Up"), lt30)},
        {"comparison": "any change vs none", **_risk_2x2(any_change, lt30)},
    ])

    # (d)
    logit = _adjusted_logit(train, val, feature_cols)

    out = _out_dir(cfg)
    variation.to_csv(out / "R4_action_variation.csv", index=False)
    rates.to_csv(out / "R4_outcome_by_action.csv", index=False)
    association.to_csv(out / "R4_association.csv", index=False)
    risk.to_csv(out / "R4_risk_2x2.csv", index=False)
    logit.to_csv(out / "R4_adjusted_logit.csv")
    return {"variation": variation, "rates": rates, "association": association, "risk": risk,
            "logit": logit}


# --- R1-R4 charts (saved next to the tables as .png) -----------------------------

def plot_reward_coverage(r1: pd.DataFrame, cfg: dict) -> plt.Figure:
    """R1: visits with the penalty (< 0) and the reward (> 0) branch firing, per rule."""
    branch = r1[r1["section"] == "branch"].copy()
    branch["rule"], branch["sign"] = branch["item"].str[:-1], branch["item"].str[-1]
    table = branch.pivot(index="rule", columns="sign", values="visits").reindex(
        branch["rule"].unique()).reindex(columns=["-", "+"]).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["-"], 0.4, label="penalty (< 0)", color="#c0504d")
    ax.bar(x + 0.2, table["+"], 0.4, label="reward (> 0)", color="#4f81bd")
    ax.set_xticks(x, table.index)
    ax.set_ylabel("train visits")
    ax.set_title("R1: visits where each rule branch fires")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(_out_dir(cfg) / "R1_reward_coverage.png", dpi=150)
    return fig


def plot_rule_eligibility(r2: pd.DataFrame, cfg: dict) -> plt.Figure:
    """R2: eligible visits (light) with the fired visits (dark) drawn over them, per rule."""
    branch = r2[r2["section"] == "rule"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(branch))
    ax.barh(y, branch["visits"], color="#d9d9d9", label="eligible (state allows it)")
    ax.barh(y, branch["fired"], color="#404040", label="fired")
    for yi, (e, f) in zip(y, branch[["visits", "fired"]].to_numpy().astype(int)):
        ax.text(e, yi, f"  {f:,} / {e:,}", va="center", fontsize=8)
    ax.set_yticks(y, branch["item"])
    ax.set_xlabel("train visits")
    ax.set_title("R2: where a rule could act vs where it did")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, branch["visits"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(_out_dir(cfg) / "R2_rule_eligibility.png", dpi=150)
    return fig


def plot_lab_dependence(r3: pd.DataFrame, cfg: dict) -> plt.Figure:
    """R3: R07 (HIGH) and R17 (CONTROLLED) visits by lab source, CONFLICT included."""
    colors = ["#4f81bd", "#9bbb59", "#404040", "#c0504d"]
    sections = ["R07: lab source", "R17: lab source"]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for yi, section in enumerate(sections):
        rows = r3[r3["section"] == section].set_index("item").reindex(LAB_SOURCES)
        left = 0.0
        for source, color in zip(LAB_SOURCES, colors):
            share, visits = rows.loc[source, "share"], int(rows.loc[source, "visits"])
            ax.barh(yi, share, left=left, color=color, label=source if yi == 0 else None)
            if share > 0.04:
                ax.text(left + share / 2, yi, f"{visits:,}", ha="center", va="center",
                        color="white", fontsize=8)
            left += share
    ax.set_yticks(range(len(sections)), ["R07 (HIGH)", "R17 (CONTROLLED)"])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("R3: which lab sets the rule's state (train)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(_out_dir(cfg) / "R3_lab_dependence.png", dpi=150)
    return fig


def plot_action_outcome(r4: dict, cfg: dict) -> plt.Figure:
    """R4: <30 rate by insulin level and by any change (left); Cramér's V vs noise floor (right)."""
    rates, assoc = r4["rates"], r4["association"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.6]})

    shown = rates[rates["table"].isin(["drug: insulin", "any dose change"])]
    labels = [f"insulin {lv}" if t == "drug: insulin" else lv for t, lv in shown[["table", "level"]].to_numpy()]
    se = np.sqrt(shown["rate_lt30"] * (1 - shown["rate_lt30"]) / shown["visits"])
    left.bar(labels, shown["rate_lt30"], yerr=Z95 * se, color="#4f81bd", capsize=3)
    left.axhline((rates.loc[rates["table"] == "any dose change", "lt30"].sum()
                  / rates.loc[rates["table"] == "any dose change", "visits"].sum()),
                 color="black", lw=0.8, ls="--", label="train <30 rate")
    left.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    left.set_ylabel("<30-day readmission (95% CI)")
    left.tick_params(axis="x", rotation=45)
    left.set_ylim(0, left.get_ylim()[1] * 1.15)
    left.legend(frameon=False, loc="upper left")
    left.set_title("Raw <30 rate by action")

    assoc = assoc.iloc[::-1]
    y = np.arange(len(assoc))
    colors = np.where(assoc["kind"] == "action", "#4f81bd", "#a6a6a6")
    right.barh(y, assoc["cramers_v"], color=colors)
    right.scatter(assoc["noise_floor_v0"], y, marker="|", s=150, color="black", zorder=3,
                  label="noise floor V₀")
    right.axvline(NEGLIGIBLE_V, color="#c0504d", lw=0.8, ls="--", label=f"V = {NEGLIGIBLE_V} (negligible below)")
    right.set_yticks(y, assoc["table"])
    right.set_xlabel("Cramér's V with readmitted (NO / >30 / <30)")
    right.legend(frameon=False, loc="upper right", fontsize=8)
    right.set_title("Association: actions (blue) vs comparators (grey)")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(_out_dir(cfg) / "R4_action_outcome.png", dpi=150)
    return fig


def reward_summary_rows(r1: pd.DataFrame, r2: pd.DataFrame, r3: pd.DataFrame,
                        r4: dict) -> list[tuple[str, ...]]:
    """
    SUMMARY.md rows for R1-R4 (pass to write_summary as extra_rows).

    R1-R3 are descriptive. R4's rule: every action table with Cramér's V <
    NEGLIGIBLE_V -> negligible association.
    """
    def get(df, section, item, col="visits"):
        return df.loc[(df["section"] == section) & (df["item"] == item), col].iloc[0]

    # R1
    n = round(get(r1, "visit", "any rule != 0") / get(r1, "visit", "any rule != 0", "share"))
    r1_text = (f"any rule ≠ 0: {get(r1, 'visit', 'any rule != 0'):,} "
               f"({get(r1, 'visit', 'any rule != 0', 'share'):.1%} of {n:,}); "
               f"penalty {get(r1, 'visit', 'any penalty'):,}, reward {get(r1, 'visit', 'any reward'):,}, "
               f"both {get(r1, 'visit', 'penalty and reward'):,}")

    # R2
    tot = r2.set_index("item")
    r2_text = (f"any rule eligible {tot.loc['any rule', 'visits']:,} ({tot.loc['any rule', 'share']:.1%}), "
               f"fired {tot.loc['any rule', 'fired']:,.0f} (< 0: {tot.loc['any rule', 'fired_neg']:,.0f}, "
               f"> 0: {tot.loc['any rule', 'fired_pos']:,.0f}); "
               f"linked {tot.loc['linked visits', 'visits']:,} ({tot.loc['linked visits', 'share']:.1%})")

    # R3
    labs = "/".join(f"{get(r3, 'labs', item, 'share'):.1%}"
                    for item in ("A1C measured", "glucose measured", "either measured"))
    def sources(rule):
        return ", ".join(f"{item} {get(r3, f'{rule}: lab source', item):,}" for item in LAB_SOURCES)

    r3_text = (f"A1C/glucose/either measured {labs}; R07: {sources('R07')}; R17: {sources('R17')}; "
               f"any drug given with a lab: "
               f"{get(r3, 'drug given', 'any kept drug, with any lab', 'share'):.1%}")

    # R4
    variation, assoc, risk, logit = r4["variation"], r4["association"].set_index("table"), \
        r4["risk"].set_index("comparison"), r4["logit"]
    action = assoc[assoc["kind"] == "action"]
    top_drug = action.filter(like="drug: ", axis=0)["cramers_v"].idxmax()
    joint = assoc.loc["joint regimen"]

    def rd(name):
        r = risk.loc[name]
        return (f"RD {r['rd'] * 100:+.2f} pp [{r['rd_lo'] * 100:.2f}, {r['rd_hi'] * 100:.2f}], "
                f"RR {r['rr']:.2f} [{r['rr_lo']:.2f}, {r['rr_hi']:.2f}]")

    delta = logit.loc["M1 - M0"]
    r4_text = (f"no Up/Down {variation['share'].iloc[0]:.1%}; V {top_drug.removeprefix('drug: ')} "
               f"{action.loc[top_drug, 'cramers_v']:.3f} (max per drug), any change "
               f"{assoc.loc['any dose change', 'cramers_v']:.3f}, joint regimen {joint['cramers_v']:.3f} "
               f"vs floor {joint['noise_floor_v0']:.3f} (excess {joint['excess_v']:.3f}); "
               f"insulin Up vs other: {rd('insulin Up vs other')}; any change vs none: "
               f"{rd('any change vs none')}; adjusted ΔAUC {delta['val_auc']:+.4f}, "
               f"ΔR² {delta['mcfadden_r2']:+.4f}")
    negligible = action["negligible"].all()

    return [
        ("R1", "How often does Tier-1 fire?", r1_text, "descriptive", "Report in Chapter 3; supports L13"),
        ("R2", "Where could rules act?", r2_text, "descriptive", "\"Fence vs signpost\" figure"),
        ("R3", "Which labs drive R07/R17?", r3_text, "descriptive", "Report as a limitation (L08)"),
        ("R4", "Do actions carry outcome signal?", r4_text,
         f"V < {NEGLIGIBLE_V} (Cohen 1988, pre-2019) → \"negligible association\"",
         "Negligible association: supports the non-inferiority framing" if negligible
         else f"Non-negligible V: {', '.join(action.index[~action['negligible']])}; revisit the framing"),
    ]


def write_summary(d1: dict, d2: pd.DataFrame, d3: pd.DataFrame, d4: pd.DataFrame,
                  d5: pd.DataFrame, d6: dict, d7: pd.DataFrame, d8: dict, cfg: dict,
                  extra_rows: list[tuple[str, ...]] = ()) -> str:
    """
    Write SUMMARY.md: the key number of each check, its rule, and the
    decision the rule suggests. The suggestion is mechanical; nothing is
    applied. Rows whose rule is 'descriptive' report the data only.
    extra_rows (e.g. reward_summary_rows) are appended after D8.

    Returns
    -------
    str
        The markdown written to <processed_dir>/diagnostics/SUMMARY.md.
    """
    # D1
    flat = d1["K99"] <= FLAT_K99_MAX
    support_text = ", ".join(
        f"n≥{n}: {v['n_actions_ge_n']} / {v['coverage_ge_n']:.1%}"
        for n, v in sorted(d1["by_threshold"].items(), key=lambda kv: int(kv[0])))

    # D2
    top = d2.iloc[0]

    # D3
    change = d3.loc[CHANGE_LEVELS].sum()
    rare_change = [col for col, share in change.items() if share < RARE_CHANGE_SHARE]
    change_text = ", ".join(f"{col.removeprefix('action_')} {share:.1%}" for col, share in change.items())

    # D4
    enc_gap = d4["enc_<30"].max() - d4["enc_<30"].min()
    lt30_text = "/".join(f"{v:.1%}" for v in d4["enc_<30"])
    pat_text = "/".join(f"{v:.1%}" for v in d4["patient_any_<30"])
    tests = d4["p_vs_train"].dropna()
    test_text = ", ".join(f"train vs {name} z={d4.loc[name, 'z_vs_train']:.2f}, p={p:.3f}"
                          for name, p in tests.items())
    no_stratify = not (tests < STRATIFY_ALPHA).any()

    # D5
    all_zero = d5.loc[d5["all_zero"], "column"].tolist()
    rare = d5.loc[d5["rare"], "column"].tolist()

    # D7
    prev = d7.pivot(index="column", columns="split", values="prevalence")
    flag_text = "; ".join(
        f"{col} " + "/".join(f"{prev.loc[col, s]:.2%}" for s in ("train", "val", "test"))
        for col in prev.index)

    rows = [
        ("D1", "Flat vs factored",
         f"n_distinct={d1['n_distinct']} (of {d1['n_possible']}), K95={d1['K95']}, K99={d1['K99']}",
         f"K99 ≤ ~{FLAT_K99_MAX} → flat",
         "Flat joint action (Eqs. 3.20–3.23 as written)" if flat
         else "Factored Q (one 4-way head per sub-action)"),
        ("D1", "Support profile", f"{support_text} (actions / coverage)", "descriptive",
         "Support filtering is handled by the behavioural-deviation constraint "
         "(Eq. 3.47–3.48), not a count threshold"),
        ("D2", "Sub-action dependence",
         f"max V = {top['cramers_v']:.3f} ({top['sub_action_a']} × {top['sub_action_b']})",
         "descriptive",
         "Co-prescription association only; does not test outcome additivity, "
         "so it does not decide flat vs factored"),
        ("D3", "Action imbalance", f"change share (Down+Up): {change_text}",
         f"flag < {RARE_CHANGE_SHARE:.0%}",
         f"Flag: {', '.join(rare_change)}" if rare_change else "No sub-action flagged"),
        ("D4", "Stratify split",
         f"patients with any <30 train/val/test: {pat_text} ({test_text}); "
         f"encounter <30 share {lt30_text} (Δ {enc_gap * 100:.2f} pp, descriptive)",
         f"patient-level two-proportion z-test: any p < {STRATIFY_ALPHA} → stratify",
         "No stratification; keep stratify: false" if no_stratify
         else "Consider stratifying"),
        ("D5", "Sparse one-hot", f"all_zero: {all_zero}; rare: {rare}", "remove / review",
         "; ".join(filter(None, [
             f"Remove level(s): {', '.join(all_zero)}" if all_zero else "",
             f"Review (merge or document): {', '.join(rare)}" if rare else "",
         ])) or "Nothing to remove or review"),
        ("D6", "Horizon & buffer",
         f"sliding window (Eq. 3.37, H={d6['horizon']}) = {d6['n_transitions_sliding_window']:,}; "
         f"unique Σ(T_i − 1) = {d6['n_transitions_unique']:,} (thesis: {THESIS_REPLAY_BUFFER:,})",
         "sliding window matches Table 3.16?",
         "Matches Table 3.16" if d6["matches_thesis"]
         else f"Mismatch ({d6['n_transitions_sliding_window'] - THESIS_REPLAY_BUFFER:+,}): "
              "update Table 3.16 or the transition definition"),
        ("D7", "Binary state flags", f"prevalence train/val/test: {flag_text}", "descriptive",
         "Flag prevalence per split, reported only"),
        ("D8", "Aux columns",
         f"change {d8['change_counts']}; Σ is_first_visit = {d8['is_first_visit_sum']:,} "
         f"(patients {d8['n_patients']:,}); aux in state: {d8['aux_in_state'] or 'none'}",
         "aux columns present, not in state",
         f"Check passed: {'yes' if d8['passed'] else 'no'}"),
        *extra_rows,
    ]

    lines = [
        f"# Train diagnostics — {date.today().isoformat()}, seed {cfg['seed']}",
        "",
        "| ID | Question | Key result | Rule | Suggested decision |",
        "|----|----------|------------|------|--------------------|",
        *(f"| {' | '.join(row)} |" for row in rows),
        "",
        "The suggested decision is filled in mechanically from the rule. "
        "Confirm it; nothing is applied to the data, the config or the pipeline.",
        "",
    ]
    text = "\n".join(lines)
    (_out_dir(cfg) / "SUMMARY.md").write_text(text)
    return text
