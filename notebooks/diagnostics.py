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
- D6 trajectory length and transition count (one transition per visit,
  D19) -> replay buffer size.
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

Tree-model check (Spec R5): R4 looks at one variable at a time (Cramér's V)
and assumes straight-line effects (logistic regression).

- R5 random forest and LightGBM, next to the R4 logistic regression, on two
  feature sets (A: the encoded state; B: the raw columns), each with and
  without the actions: ΔAUC from adding the actions, and grouped
  permutation importance on val.

Every statistic is computed on the train split, except D4 and D7, which
compare the three splits, the R4 validation AUC, and R5 (fit on train,
scored on val; the test split is not read). Each function returns
its result and writes it to <processed_dir>/diagnostics/<id>_<name>.csv (or
.json); write_summary collects the key numbers and decision rules into
SUMMARY.md.

Input: the final splits after Phases 4-6, as written by scripts/preprocess.py
(data/processed/<name>/<name>.csv). R1-R4 also read the Phase 3 cohort
(preprocessed_data.csv: raw labs, raw ICD-9 codes) and the reward table
(rewards/rewards.csv, Spec S5), both restricted to the train patients. R5 also
reads the raw CSV, to rebuild the cohort rows before feature engineering.
"""

import itertools
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from scipy.stats import chi2_contingency, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

import src.action_space as action_space
import src.preprocessing.encoding as encoding
import src.preprocessing.filtering as filtering
import src.state_space as state_space
from src.rewards.tier1 import GIVEN, RULE_KIND, _linked, lab_source, rule_signs, rule_state_conditions

# decision-rule thresholds (train_diagnostics_spec.md)
COVERAGE_LEVELS = (0.95, 0.99)          # D1: K95, K99
FLAT_K99_MAX = 200                      # D1: K99 <= ~200 -> flat joint action
SUPPORT_LEVELS = (5, 10, 20, 50)        # D1: support profile, joint actions seen >= n times
RARE_CHANGE_SHARE = 0.01                # D3: Down + Up share below this is flagged
STRATIFY_ALPHA = 0.05                   # D4: any p < this -> consider stratifying
RARE_PREVALENCE = 0.001                 # D5: 0 < prevalence < this -> rare

# reward-design thresholds (Spec E3)
JOINT_MIN_VISITS = 20                   # R4c: joint regimens seen fewer times are pooled as 'other'
NEGLIGIBLE_V = 0.1                      # R4: Cramér's V below this -> negligible (Cohen 1988)
# R4d: Claude's judgement thresholds, not from the literature
MIN_DELTA_AUC = 0.01                    # ΔAUC below this and ...
MIN_DELTA_R2 = 0.005                    # ... Δ McFadden R² below this -> no meaningful adjusted association
Z95 = 1.96                              # R4c: 95% Wald intervals
LAB_SOURCES = ["A1C only", "glucose only", "both agree", "CONFLICT"]   # R3, as tier1.lab_source

# tree-model check (Spec R5): fixed, modest settings; a diagnostic, not a tuned predictor
R5_SEED = 0                             # models, early-stopping hold-out, bootstrap, permutations
BOOTSTRAP_RESAMPLES = 1000              # patient bootstrap of val
PERMUTATION_REPEATS = 20                # permutations per variable
EARLY_STOPPING_HOLDOUT = 0.2            # LightGBM: share of train patients held out (never val)
EARLY_STOPPING_ROUNDS = 100
RANDOM_FOREST_SETTINGS = {"n_estimators": 500, "min_samples_leaf": 20, "max_features": "sqrt", "n_jobs": -1}
LIGHTGBM_SETTINGS = {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50}
LOGISTIC_REGRESSION, RANDOM_FOREST, LIGHTGBM = "logistic regression", "random forest", "LightGBM"
# the view of a feature set each model is fit on (LightGBM handles pandas 'category' columns itself)
MODEL_VIEW = {LOGISTIC_REGRESSION: "one-hot", RANDOM_FOREST: "one-hot", LIGHTGBM: "category"}
STATE_ONLY, STATE_AND_ACTIONS = "state-only", "state + actions"
# Set B: identifiers, the target, the action summary (leakage rule, thesis §3.4.5) and the pipeline's
# helper column; diabetesMed and num_medications are dropped by state_space.drop_non_state_columns
RAW_NON_FEATURE_COLUMNS = ["encounter_id", "patient_nbr", "readmitted", "change", "_raw_visit_index"]
REFERENCE_ACTION_LEVEL = "No"           # left out of the one-hot action columns, as R4's M1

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

    One transition per visit (D19, Spec S6): a patient with T_i visits
    gives T_i - 1 bootstrapped transitions (s_t -> s_{t+1}) and one
    terminal transition at the last visit. There is no sliding window, so
    n_transitions = the number of visits, n_terminal = the number of
    patients and n_bootstrapped = Σ(T_i − 1).

    Returns
    -------
    dict
        n_patients, n_encounters, T_describe, T_distribution,
        n_transitions, n_terminal and n_bootstrapped. Written to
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
    # D19: one transition per visit = T_i - 1 bootstrapped + 1 terminal per patient
    result = {
        "n_patients": int(len(T)),
        "n_encounters": int(T.sum()),
        "T_describe": {k: float(v) for k, v in T.describe().items()},
        "T_distribution": {str(k): int(v) for k, v in T.value_counts().sort_index().items()},
        "n_transitions": int(T.sum()),
        "n_terminal": int(len(T)),
        "n_bootstrapped": int((T - 1).sum()),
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


# --- R5: tree-model check of what predicts readmission (Spec R5) -------------------

@dataclass
class FeatureView:
    """
    One feature set in the form one kind of model reads.

    Attributes
    ----------
    train, val : pd.DataFrame
        Model columns (state and action), same columns in both.
    variable_columns : dict[str, list[str]]
        Original variable -> its model columns (several for a one-hot
        variable, one otherwise), in column order.
    action_variables : list[str]
        The variables that are actions; every other variable is state.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    variable_columns: dict[str, list[str]]
    action_variables: list[str]

    def columns(self, with_actions: bool) -> list[str]:
        """The model columns of the state variables, plus those of the actions if with_actions."""
        return [column for variable, columns in self.variable_columns.items()
                if with_actions or variable not in self.action_variables for column in columns]

    def kind(self, variable: str) -> str:
        return "action" if variable in self.action_variables else "state"


def filtered_cohort(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    The cohort rows before feature engineering, by the pipeline's own functions.

    Steps 1-5 of scripts/preprocess.py, in the same order:
    filtering.handle_missing_values ('?' -> missing, the configured fills,
    drop_columns), filtering.add_raw_visit_index,
    state_space.drop_non_state_columns (diabetesMed, num_medications),
    action_space.drop_excluded_medications (only the 8 kept drugs remain)
    and filtering.apply_inclusion_exclusion_criteria. Nothing is written.

    Parameters
    ----------
    raw : pd.DataFrame
        diabetic_data.csv, read as in scripts/preprocess.py
        (keep_default_na=False, na_values=['?']).
    cfg : dict
        Parsed preprocess.yaml.

    Returns
    -------
    pd.DataFrame
        One row per cohort visit (all splits), raw column values.
    """
    cohort = filtering.handle_missing_values(raw, cfg)
    cohort = filtering.add_raw_visit_index(cohort)
    cohort = state_space.drop_non_state_columns(cohort, cfg)
    cohort = action_space.drop_excluded_medications(cohort, cfg)
    cohort, _ = filtering.apply_inclusion_exclusion_criteria(cohort, cfg)
    return cohort


def encoded_feature_set(train: pd.DataFrame, val: pd.DataFrame, state_columns: list[str],
                        cfg: dict) -> tuple[dict[str, FeatureView], pd.DataFrame]:
    """
    Feature set A: the encoded state columns, plus the action indicators.

    State-only is R4's M0 (state_columns); state + actions is R4's M1 (the
    action_<drug>__<level> indicators other than __No added). Every model
    reads the same columns. A variable is the name before '__' (one-hot
    columns) or the column itself (scaled and binary columns).

    Parameters
    ----------
    train, val : pd.DataFrame
        Final splits.
    state_columns : list[str]
        transitions_meta.json['state_columns'].
    cfg : dict
        Parsed preprocess.yaml, with an 'action_space' key.

    Returns
    -------
    dict[str, FeatureView]
        'one-hot' and 'category' -> the same view.
    pd.DataFrame
        One row per state column and per action_<drug> column: feature_set,
        column, variable, kind, type, n_levels (distinct train values),
        n_model_columns.
    """
    action_config = cfg['action_space']
    variable_columns: dict[str, list[str]] = {}
    for column in state_columns:
        variable_columns.setdefault(column.split("__")[0], []).append(column)
    action_variables = list(action_config['sub_actions'])
    for action in action_variables:
        variable_columns[action] = [f"{action}__{level}" for level in action_config['status_levels']
                                    if level != REFERENCE_ACTION_LEVEL]
    model_columns = [column for columns in variable_columns.values() for column in columns]
    view = FeatureView(train[model_columns], val[model_columns], variable_columns, action_variables)

    def column_type(column: str) -> str:
        if "__" in column:
            return "one-hot indicator"
        return "binary flag" if column in cfg['binary_columns'] else "numeric (scaled)"

    rows = [{"feature_set": "A", "column": column, "variable": column.split("__")[0], "kind": "state",
             "type": column_type(column), "n_levels": train[column].nunique(), "n_model_columns": 1}
            for column in state_columns]
    rows += [{"feature_set": "A", "column": action, "variable": action, "kind": "action",
              "type": f"categorical (one-hot, {REFERENCE_ACTION_LEVEL} = reference)",
              "n_levels": train[action].nunique(), "n_model_columns": len(variable_columns[action])}
             for action in action_variables]
    return {"one-hot": view, "category": view}, pd.DataFrame(rows)


def raw_feature_set(cohort: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame,
                    cfg: dict) -> tuple[dict[str, FeatureView], pd.DataFrame]:
    """
    Feature set B: the raw columns of the train and val visits.

    From filtered_cohort (missing values handled, drop_columns and the
    excluded drugs dropped, diabetesMed and num_medications dropped), the
    RAW_NON_FEATURE_COLUMNS are dropped (identifiers, readmitted, change,
    and _raw_visit_index, a pipeline helper that is not a UCI column). No
    engineered history feature is added. The 8 kept drug columns (raw
    levels No / Down / Steady / Up) are the actions; the rest is the state.

    Categorical columns and their fixed levels:
    - diag_1-diag_3: the pipeline's groups (encoding.group_icd9, the
      grouping of the state and of src/rewards/diagnoses.py), levels from
      encoding.get_category_lists;
    - race, gender, age, A1Cresult, max_glu_serum: levels from
      encoding.get_category_lists (cfg['categories']);
    - admission_type_id, admission_source_id, discharge_disposition_id
      (keys of cfg['grouping_fallback']): the raw codes, as categories
      (the codes are labels, not quantities), levels = the codes seen in
      train. The pipeline's grouped labels do not apply to raw codes;
    - the drugs: cfg['action_space']['status_levels'].
    A val code not seen in train is missing in the 'category' view and an
    all-zero row in the 'one-hot' view. Numeric columns are unchanged.

    The 'category' view holds pandas 'category' columns (LightGBM). The
    'one-hot' view (random forest, logistic regression) has one int8
    column <column>__<level> per level, every level kept for the state as
    in the pipeline's encoder; the drugs leave out __No, as R4's M1.

    Parameters
    ----------
    cohort : pd.DataFrame
        Output of filtered_cohort.
    train, val : pd.DataFrame
        Final splits (encounter_id, readmitted): the rows and their order.
    cfg : dict
        Parsed preprocess.yaml.

    Returns
    -------
    dict[str, FeatureView]
        'one-hot' and 'category' views, rows in train / val order.
    pd.DataFrame
        One row per raw column: feature_set, column, variable, kind, type,
        n_levels (distinct train values), n_model_columns (one-hot view).

    Raises
    ------
    KeyError
        If a split visit is missing from cohort.
    ValueError
        If readmitted differs between cohort and a split, a leaking column
        is left, or a train value is outside its category list.
    """
    by_encounter = cohort.set_index("encounter_id")
    drugs = list(cfg['kept_medications'])
    code_columns = list(cfg['grouping_fallback'])
    diag_columns = list(cfg['grouping']['diag_columns'])
    pipeline_levels = encoding.get_category_lists(cfg)

    raw_splits = {}
    for name, split in (("train", train), ("val", val)):
        rows = by_encounter.loc[split['encounter_id'].to_numpy()]
        if not np.array_equal(rows['readmitted'].astype(str).to_numpy(), split['readmitted'].astype(str).to_numpy()):
            raise ValueError(f"readmitted differs between the cohort rows and the {name} split.")
        rows = rows.drop(columns=[c for c in RAW_NON_FEATURE_COLUMNS if c in rows.columns]).reset_index(drop=True)
        for column in diag_columns:
            groups = {code: encoding.group_icd9(code) for code in rows[column].unique()}
            rows[column] = rows[column].map(groups)
        rows[code_columns] = rows[code_columns].astype(str)
        raw_splits[name] = rows
    leaking = set(raw_splits["train"].columns) & {*RAW_NON_FEATURE_COLUMNS, *cfg['drop_non_state']}
    if leaking:
        raise ValueError(f"Identifier, target or action-summary columns left in set B: {sorted(leaking)}")

    levels = {column: pipeline_levels[column] for column in raw_splits["train"].columns
              if column in pipeline_levels and column not in code_columns}
    levels |= {column: sorted(raw_splits["train"][column].unique(), key=int) for column in code_columns}
    levels |= {drug: list(cfg['action_space']['status_levels']) for drug in drugs}

    category, onehot, variable_columns = {}, {}, {"category": {}, "one-hot": {}}
    for name, rows in raw_splits.items():
        category_frame = rows.copy()
        onehot_parts = []
        for column in rows.columns:
            if column not in levels:                    # numeric, unchanged
                onehot_parts.append(rows[[column]])
                variable_columns["one-hot"][column] = [column]
            else:
                values = pd.Series(pd.Categorical(rows[column], categories=levels[column]), index=rows.index)
                if name == "train" and values.isna().any():
                    outside = sorted(set(rows[column].unique()) - set(levels[column]))
                    raise ValueError(f"{column} has train values outside {levels[column]}: {outside}")
                category_frame[column] = values
                dummies = pd.get_dummies(values, prefix=column, prefix_sep="__", dtype="int8")
                if column in drugs:
                    dummies = dummies.drop(columns=f"{column}__{REFERENCE_ACTION_LEVEL}")
                onehot_parts.append(dummies)
                variable_columns["one-hot"][column] = list(dummies.columns)
            variable_columns["category"][column] = [column]
        category[name], onehot[name] = category_frame, pd.concat(onehot_parts, axis=1)

    views = {"category": FeatureView(category["train"], category["val"], variable_columns["category"], drugs),
             "one-hot": FeatureView(onehot["train"], onehot["val"], variable_columns["one-hot"], drugs)}
    table = pd.DataFrame([
        {"feature_set": "B", "column": column, "variable": column,
         "kind": "action" if column in drugs else "state",
         "type": "categorical" if column in levels else "numeric",
         "n_levels": raw_splits["train"][column].nunique(),
         "n_model_columns": len(variable_columns["one-hot"][column])}
        for column in raw_splits["train"].columns])
    return views, table


def _fit_model(model_name: str, features: pd.DataFrame, target: np.ndarray, patients: np.ndarray,
               seed: int) -> tuple[Callable[[pd.DataFrame], np.ndarray], dict]:
    """
    Fit one R5 model on train; return its predict function (P(<30)) and fit notes.

    - logistic regression: unpenalised, max_iter 5000, as R4 (_adjusted_logit).
    - random forest: RANDOM_FOREST_SETTINGS.
    - LightGBM: LIGHTGBM_SETTINGS, with early stopping (EARLY_STOPPING_ROUNDS
      rounds, binary log loss) on a patient-grouped EARLY_STOPPING_HOLDOUT
      share of train (GroupShuffleSplit, the same patients for every fit);
      val is never used. The model is the one fit on the remaining train
      patients, cut at its best iteration. The columns are passed under
      neutral names (column_<i>): LightGBM rejects names with JSON
      characters such as '[' (age__[20-30)).

    The notes are 'converged' (logistic regression) and 'trees_used'.
    """
    if model_name == LOGISTIC_REGRESSION:
        # C=inf: unpenalised (see _adjusted_logit for the warning filter)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting penalty=None", category=UserWarning)
            model = LogisticRegression(C=np.inf, max_iter=5000).fit(features, target)
        return (lambda frame: model.predict_proba(frame)[:, 1]), {"converged": bool(model.n_iter_[0] < model.max_iter)}

    if model_name == RANDOM_FOREST:
        model = RandomForestClassifier(**RANDOM_FOREST_SETTINGS, random_state=seed).fit(features, target)
        return (lambda frame: model.predict_proba(frame)[:, 1]), {"trees_used": model.n_estimators}

    if model_name == LIGHTGBM:
        import lightgbm  # imported here so the other diagnostics run without it

        def neutral(frame: pd.DataFrame) -> pd.DataFrame:
            return frame.set_axis([f"column_{i}" for i in range(frame.shape[1])], axis=1)

        splitter = GroupShuffleSplit(n_splits=1, test_size=EARLY_STOPPING_HOLDOUT, random_state=seed)
        fit_rows, stop_rows = next(splitter.split(features, target, groups=patients))
        model = lightgbm.LGBMClassifier(**LIGHTGBM_SETTINGS, random_state=seed, verbose=-1)
        model.fit(neutral(features.iloc[fit_rows]), target[fit_rows],
                  eval_set=[(neutral(features.iloc[stop_rows]), target[stop_rows])],
                  eval_metric="binary_logloss",
                  callbacks=[lightgbm.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        return (lambda frame: model.predict_proba(neutral(frame))[:, 1]), {"trees_used": int(model.best_iteration_)}

    raise ValueError(f"Unknown model: {model_name!r}")


def patient_bootstrap_rows(patients: np.ndarray, n_resamples: int, seed: int) -> list[np.ndarray]:
    """
    Row positions of n_resamples patient bootstrap samples.

    Each resample draws as many patients as there are, with replacement,
    and takes all the visits of each drawn patient (once per draw), so the
    visits of a patient stay together. Scoring two fits on the same list
    gives a paired comparison.
    """
    patient_rows = list(pd.Series(np.arange(len(patients))).groupby(np.asarray(patients)).indices.values())
    rng = np.random.default_rng(seed)
    return [np.concatenate([patient_rows[i] for i in rng.integers(len(patient_rows), size=len(patient_rows))])
            for _ in range(n_resamples)]


def bootstrap_auc(target: np.ndarray, predicted: np.ndarray, resamples: list[np.ndarray]) -> np.ndarray:
    """AUC of predicted on each resample (row positions, as patient_bootstrap_rows)."""
    return np.array([roc_auc_score(target[rows], predicted[rows]) for rows in resamples])


def _interval_95(values: np.ndarray) -> tuple[float, float]:
    """Percentile 95% interval of bootstrap values."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def permute_columns(features: pd.DataFrame, columns: list[str], order: np.ndarray) -> pd.DataFrame:
    """
    Copy of features with the rows of columns reordered by order.

    All of columns move together (row i gets the values of row order[i] in
    each of them), so the one-hot columns of one variable still describe
    one level per row. The other columns and every dtype are unchanged.
    """
    permuted = features.copy()
    for column in columns:
        permuted[column] = features[column].iloc[order].set_axis(features.index)
    return permuted


def grouped_permutation_importance(predict: Callable[[pd.DataFrame], np.ndarray], features: pd.DataFrame,
                                   target: np.ndarray, variable_columns: dict[str, list[str]],
                                   orders: list[np.ndarray]) -> pd.DataFrame:
    """
    Drop in AUC when one variable is permuted, per variable.

    For each variable, its columns are permuted together (permute_columns)
    once per row order in orders; drop = AUC of features - AUC of the
    permuted copy.

    Parameters
    ----------
    predict : Callable
        Features -> predicted probability (a fitted model).
    features : pd.DataFrame
        Held-out rows, with the columns the model was fit on.
    target : np.ndarray
        Their 0/1 outcome.
    variable_columns : dict[str, list[str]]
        Variable (or any name for a group of variables) -> its columns.
    orders : list[np.ndarray]
        Row orders, one per repeat; the same list for every variable.

    Returns
    -------
    pd.DataFrame
        variable, mean_drop, std_drop (sample standard deviation over the
        repeats), in variable_columns order.
    """
    baseline = roc_auc_score(target, predict(features))
    rows = []
    for variable, columns in variable_columns.items():
        drops = [baseline - roc_auc_score(target, predict(permute_columns(features, columns, order)))
                 for order in orders]
        rows.append({"variable": variable, "mean_drop": np.mean(drops),
                     "std_drop": np.std(drops, ddof=1) if len(drops) > 1 else 0.0})
    return pd.DataFrame(rows)


def compare_state_and_actions(feature_sets: dict[str, dict[str, FeatureView]], target_train: np.ndarray,
                              target_val: np.ndarray, patients_train: np.ndarray, patients_val: np.ndarray,
                              models: tuple[str, ...] = (LOGISTIC_REGRESSION, RANDOM_FOREST, LIGHTGBM),
                              n_resamples: int = BOOTSTRAP_RESAMPLES, n_repeats: int = PERMUTATION_REPEATS,
                              seed: int = R5_SEED) -> dict[str, pd.DataFrame]:
    """
    R5 core: fit each model on each feature set with and without the actions.

    Per model and feature set, two fits on train (_fit_model, on the view
    MODEL_VIEW gives the model): state-only, and state + actions.
    - scores: val AUC with a patient bootstrap 95% interval
      (patient_bootstrap_rows, percentiles), val log loss, and for the
      state + actions fit ΔAUC = its AUC - the state-only AUC, with the
      interval of the difference over the same resamples (paired).
    - importance: for the state + actions fit, grouped permutation
      importance on val (grouped_permutation_importance), ranked within
      the model and feature set (1 = largest mean drop).
    - action_group: the same drop when all the action columns are permuted
      together (one row order for all of them, so each visit's joint
      action stays intact).
    The resamples and the row orders are drawn once and used for every fit.

    Permutation importance on held-out data is used because impurity
    importance favours variables with many levels. Importance and ΔAUC are
    association, not causation: sicker patients get more drug changes.

    Parameters
    ----------
    feature_sets : dict[str, dict[str, FeatureView]]
        Feature-set name -> 'one-hot' and 'category' views.
    target_train, target_val : np.ndarray
        0/1 outcome (readmitted < 30 days = 1).
    patients_train, patients_val : np.ndarray
        Patient of each row (early-stopping hold-out; bootstrap).
    models : tuple[str, ...]
        Keys of MODEL_VIEW.
    n_resamples, n_repeats, seed : int
        Bootstrap resamples, permutation repeats, and the seed of both and
        of the models.

    Returns
    -------
    dict[str, pd.DataFrame]
        scores (one row per fit), importance (model, feature_set, variable,
        kind, mean_drop, std_drop, rank), action_group (model, feature_set,
        n_action_columns, mean_drop, std_drop).
    """
    resamples = patient_bootstrap_rows(patients_val, n_resamples, seed)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(target_val)) for _ in range(n_repeats)]

    scores, importance, action_group = [], [], []
    for set_name, views in feature_sets.items():
        for model_name in models:
            view = views[MODEL_VIEW[model_name]]
            resampled_auc = {}
            for label, with_actions in ((STATE_ONLY, False), (STATE_AND_ACTIONS, True)):
                columns = view.columns(with_actions)
                predict, notes = _fit_model(model_name, view.train[columns], target_train, patients_train, seed)
                predicted = predict(view.val[columns])
                resampled_auc[label] = bootstrap_auc(target_val, predicted, resamples)
                low, high = _interval_95(resampled_auc[label])
                scores.append({"feature_set": set_name, "model": model_name, "features": label,
                               "n_model_columns": len(columns), "val_auc": roc_auc_score(target_val, predicted),
                               "val_auc_low": low, "val_auc_high": high,
                               "val_log_loss": log_loss(target_val, predicted), **notes})
            paired = resampled_auc[STATE_AND_ACTIONS] - resampled_auc[STATE_ONLY]
            low, high = _interval_95(paired)
            scores[-1] |= {"delta_auc": scores[-1]["val_auc"] - scores[-2]["val_auc"],
                           "delta_auc_low": low, "delta_auc_high": high}

            # the last fit is state + actions: predict, columns
            drops = grouped_permutation_importance(predict, view.val[columns], target_val,
                                                   view.variable_columns, orders)
            drops.insert(0, "feature_set", set_name)
            drops.insert(0, "model", model_name)
            drops.insert(3, "kind", drops["variable"].map(view.kind))
            drops["rank"] = drops["mean_drop"].rank(ascending=False, method="first").astype(int)
            importance.append(drops.sort_values("rank"))

            action_columns = [column for variable in view.action_variables
                              for column in view.variable_columns[variable]]
            group = grouped_permutation_importance(predict, view.val[columns], target_val,
                                                   {"all actions": action_columns}, orders).iloc[0]
            action_group.append({"model": model_name, "feature_set": set_name,
                                 "n_action_columns": len(action_columns),
                                 "mean_drop": group["mean_drop"], "std_drop": group["std_drop"]})

    return {"scores": pd.DataFrame(scores), "importance": pd.concat(importance, ignore_index=True),
            "action_group": pd.DataFrame(action_group)}


def _importance_vs_association(association: pd.DataFrame, importance: pd.DataFrame,
                               action_group: pd.DataFrame) -> pd.DataFrame:
    """
    R5 next to R4: one row per table of R4_association.csv, set A only.

    'drug: <name>' -> action_<name>; discharge_disposition_id; 'diag_1
    group' -> diag_1; 'number_inpatient quartile' -> number_inpatient (R4
    cut it in quartiles, the models read the scaled count). 'any dose
    change' and 'joint regimen' are not single variables: they get the
    drop of all actions permuted together, and no rank.
    """
    set_a = importance[importance["feature_set"] == "A"]
    group_a = action_group[action_group["feature_set"] == "A"].set_index("model")
    rows = []
    for table, kind, cramers_v in association[["table", "kind", "cramers_v"]].itertuples(index=False):
        if table.startswith("drug: "):
            variable = f"action_{table.removeprefix('drug: ')}"
        else:
            variable = {"any dose change": "all actions", "joint regimen": "all actions"}.get(
                table, table.removesuffix(" group").removesuffix(" quartile"))
        row = {"table": table, "kind": kind, "cramers_v": cramers_v, "variable": variable}
        for model_name, prefix in ((RANDOM_FOREST, "random_forest"), (LIGHTGBM, "lightgbm")):
            if model_name not in set(set_a["model"]):
                continue
            if variable == "all actions":
                row |= {f"{prefix}_rank": np.nan, f"{prefix}_mean_drop": group_a.loc[model_name, "mean_drop"]}
            else:
                match = set_a[(set_a["model"] == model_name) & (set_a["variable"] == variable)].iloc[0]
                row |= {f"{prefix}_rank": match["rank"], f"{prefix}_mean_drop": match["mean_drop"]}
        rows.append(row)
    return pd.DataFrame(rows)


def tree_model_check(train: pd.DataFrame, val: pd.DataFrame, cohort: pd.DataFrame, state_columns: list[str],
                     association: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """
    R5: do models with interactions and non-linear effects find the actions?

    R4 found almost no association between the drug actions and
    readmission, one variable at a time (Cramér's V) and with straight-line
    effects (logistic regression). R5 repeats the check with a random
    forest and LightGBM, next to the logistic regression, on two feature
    sets, each state-only and state + actions (12 fits,
    compare_state_and_actions):
    A (encoded_feature_set): the encoded state, as R4's M0 / M1;
    B (raw_feature_set): the raw columns of the same visits.
    Fit on the train patients, scored on the val patients; the target is
    readmitted < 30 days (1) vs the rest (0). The test split is not read.

    Permutation importance on held-out data is used because impurity
    importance favours variables with many levels. Importance and ΔAUC are
    association, not causation: sicker patients get more drug changes.

    Parameters
    ----------
    train, val : pd.DataFrame
        Final splits.
    cohort : pd.DataFrame
        Output of filtered_cohort.
    state_columns : list[str]
        transitions_meta.json['state_columns'].
    association : pd.DataFrame
        R4's association table (action_variation_and_outcome).
    cfg : dict
        Parsed preprocess.yaml, with 'processed_dir'.

    Returns
    -------
    dict[str, pd.DataFrame]
        splits (visits, patients, <30 share) -> R5_split_summary.csv;
        feature_sets -> R5_feature_sets.csv;
        scores -> R5_model_scores.csv;
        importance -> R5_permutation_importance.csv;
        action_group -> R5_action_group_importance.csv;
        vs_r4 -> R5_vs_R4.csv.

    Raises
    ------
    ValueError
        If the patients of a split are not those of <split>_patients.csv.
    """
    group_by = cfg['split']['group_by']
    for name, split in (("train", train), ("val", val)):
        listed = pd.read_csv(Path(cfg['processed_dir']) / name / f"{name}_patients.csv")[group_by]
        if set(listed) != set(split[group_by]):
            raise ValueError(f"The {name} split does not hold exactly the patients of {name}_patients.csv.")
    target = {name: split['readmitted'].astype(str).eq("<30").to_numpy().astype(int)
              for name, split in (("train", train), ("val", val))}
    splits = pd.DataFrame([{"split": name, "visits": len(split), "patients": split[group_by].nunique(),
                            "lt30": int(target[name].sum()), "share_lt30": target[name].mean()}
                           for name, split in (("train", train), ("val", val))])

    views_a, table_a = encoded_feature_set(train, val, state_columns, cfg)
    views_b, table_b = raw_feature_set(cohort, train, val, cfg)
    result = compare_state_and_actions({"A": views_a, "B": views_b}, target["train"], target["val"],
                                       train[group_by].to_numpy(), val[group_by].to_numpy())
    result |= {"splits": splits, "feature_sets": pd.concat([table_a, table_b], ignore_index=True),
               "vs_r4": _importance_vs_association(association, result["importance"], result["action_group"])}

    out = _out_dir(cfg)
    for key, file_name in (("splits", "R5_split_summary.csv"), ("feature_sets", "R5_feature_sets.csv"),
                           ("scores", "R5_model_scores.csv"), ("importance", "R5_permutation_importance.csv"),
                           ("action_group", "R5_action_group_importance.csv"), ("vs_r4", "R5_vs_R4.csv")):
        result[key].to_csv(out / file_name, index=False)
    return result


def plot_tree_importance(r5: dict, cfg: dict, model_name: str = LIGHTGBM, top: int = 15) -> plt.Figure:
    """
    R5: the top variables by permutation importance of model_name, set A (left) and set B (right).

    Horizontal bars of the mean AUC drop with ± 1 standard deviation,
    actions in blue and state variables in grey. Under each panel: the
    rank of every drug action, whether or not it is in the top.
    """
    importance = r5["importance"][r5["importance"]["model"] == model_name]
    set_names = list(importance["feature_set"].unique())
    fig, axes = plt.subplots(1, len(set_names), figsize=(6.5 * len(set_names), 6.4), squeeze=False)
    for ax, set_name in zip(axes[0], set_names):
        ranked = importance[importance["feature_set"] == set_name].sort_values("rank")
        shown = ranked.head(top).iloc[::-1]
        ax.barh(shown["variable"], shown["mean_drop"], xerr=shown["std_drop"], capsize=2,
                color=np.where(shown["kind"] == "action", "#4f81bd", "#a6a6a6"))
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"drop in val AUC when permuted (mean ± sd, {PERMUTATION_REPEATS} repeats)")
        ax.set_title(f"Set {set_name}: top {len(shown)} of {len(ranked)} variables ({model_name})")
        ax.spines[["top", "right"]].set_visible(False)
        actions = ranked[ranked["kind"] == "action"]
        ranks = ", ".join(f"{variable.removeprefix('action_')} {rank}"
                          for variable, rank in actions[["variable", "rank"]].itertuples(index=False))
        ax.text(0.5, -0.13, f"Drug-action ranks (of {len(ranked)}): {ranks}", transform=ax.transAxes,
                ha="center", va="top", fontsize=8, wrap=True)
    fig.suptitle("R5: actions (blue) vs state variables (grey)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(_out_dir(cfg) / "R5_importance.png", dpi=150)
    return fig


def tree_model_summary_row(r5: dict) -> tuple[str, ...]:
    """
    SUMMARY.md row for R5 (append to write_summary's extra_rows).

    Key result: ΔAUC from adding the actions (each model, each set), then
    per set the best-ranked drug action and the top 3 variables under
    LightGBM. Rule: every ΔAUC < MIN_DELTA_AUC (R4's threshold) -> the
    actions add no meaningful predictive value.
    """
    scores, importance = r5["scores"], r5["importance"]
    with_actions = scores[scores["features"] == STATE_AND_ACTIONS]
    parts = []
    for set_name, rows in with_actions.groupby("feature_set", sort=False):
        deltas = ", ".join(f"{model} {delta:+.4f} [{low:+.4f}, {high:+.4f}]" for model, delta, low, high in
                           rows[["model", "delta_auc", "delta_auc_low", "delta_auc_high"]].itertuples(index=False))
        ranked = importance[(importance["feature_set"] == set_name) & (importance["model"] == LIGHTGBM)]
        best_action = ranked[ranked["kind"] == "action"].iloc[0]
        parts.append(f"set {set_name}: ΔAUC {deltas}; best drug action {best_action['variable']} rank "
                     f"{best_action['rank']} of {len(ranked)}; top 3 {', '.join(ranked['variable'].head(3))} "
                     f"({LIGHTGBM})")
    meaningful = with_actions[with_actions["delta_auc"] >= MIN_DELTA_AUC]
    return ("R5", "Do tree models find action signal?", "; ".join(parts),
            f"every ΔAUC < {MIN_DELTA_AUC} (as R4) → \"no meaningful predictive value\"",
            "Actions add no meaningful predictive value under any model: agrees with R4 (association only)"
            if meaningful.empty else
            "ΔAUC ≥ {}: {}; revisit the framing (association only)".format(
                MIN_DELTA_AUC, ", ".join(f"{m} set {s}" for m, s in
                                         meaningful[["model", "feature_set"]].itertuples(index=False))))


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
         f"transitions = {d6['n_transitions']:,} ({d6['n_bootstrapped']:,} bootstrapped + "
         f"{d6['n_terminal']:,} terminal)",
         "one transition per visit (D19)",
         "Update Table 3.16 and Algorithm 1 (no H = 3 window)"),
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
