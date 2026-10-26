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

Every statistic is computed on the train split, except D4 and D7, which
compare the three splits. Each function returns its result and writes it to
<processed_dir>/diagnostics/<id>_<name>.csv (or .json); write_summary
collects the key numbers and decision rules into SUMMARY.md.

Input: the final splits after Phases 4-6, as written by scripts/preprocess.py
(data/processed/<name>/<name>.csv).
"""

import itertools
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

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

    The joint action is the 5 sub-action levels joined with '|'. The full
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


def write_summary(d1: dict, d2: pd.DataFrame, d3: pd.DataFrame, d4: pd.DataFrame,
                  d5: pd.DataFrame, d6: dict, d7: pd.DataFrame, d8: dict, cfg: dict) -> str:
    """
    Write SUMMARY.md: the key number of each check, its rule, and the
    decision the rule suggests. The suggestion is mechanical; nothing is
    applied. Rows whose rule is 'descriptive' report the data only.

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
