"""
Train-set diagnostics for the open design questions (D1-D6).

Reports numbers only: nothing here changes the data, the config or the
pipeline. The decisions are made from the output.

- D1 joint-action coverage -> flat vs factored action, masking threshold n.
- D2 dependence between sub-actions -> additivity of a factored Q.
- D3 marginal action imbalance -> CQL alpha range, minority sampling.
- D4 outcome balance across splits -> stratified split needed?
- D5 sparse one-hot state columns -> levels to remove or merge.
- D6 trajectory length and transition count -> H_i, replay buffer size.

Every statistic is computed on the train split, except D4, which compares
the three splits. Each function returns its result and writes it to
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
from scipy.stats import chi2_contingency

# decision-rule thresholds (train_diagnostics_spec.md)
COVERAGE_LEVELS = (0.95, 0.99)          # D1: K95, K99
FLAT_K99_MAX = 200                      # D1: K99 <= ~200 -> flat joint action
MASK_THRESHOLDS = (5, 10, 20, 50)       # D1: candidate masking thresholds n
MASK_MIN_COVERAGE = 0.98                # D1: smallest n with coverage_ge_n >= this
DEPENDENCE_V = 0.1                      # D2: Cramér's V >= this -> dependent
RARE_CHANGE_SHARE = 0.01                # D3: Down + Up share below this is flagged
STRATIFY_MAX_GAP = 0.01                 # D4: < 1 percentage point -> no stratification
RARE_PREVALENCE = 0.001                 # D5: 0 < prevalence < this -> rare
HORIZON_CAP = 3                         # D6: H_i = min(T_i, 3)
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
        MASK_THRESHOLDS, n_actions_ge_n and coverage_ge_n (share of rows
        whose joint action is observed at least n times).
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
            for n in MASK_THRESHOLDS
        },
    }
    _write_json(result, out / "D1_joint_action_coverage.json")
    return result


def subaction_dependence(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    D2: Cramér's V for every pair of sub-actions.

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

    Returns
    -------
    pd.DataFrame
        One row per split: encounters, patients, the encounter-level shares
        of NO, >30 and <30 (enc_<level>), and patient_any_<30, the share of
        patients with at least one <30 encounter. Written to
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
    result.to_csv(_out_dir(cfg) / "D4_readmission_by_split.csv")
    return result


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
    D6: encounters per patient (T_i), horizon H_i and transition count.

    No transition builder exists yet, so n_transitions is the provisional
    sum of (H_i - 1) with H_i = min(T_i, HORIZON_CAP). The uncapped sum of
    (T_i - 1) is reported next to it for reference.

    Returns
    -------
    dict
        n_patients, n_encounters, T_describe, T_distribution,
        H_distribution, n_transitions (+ label), n_transitions_uncapped,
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
    H = T.clip(upper=HORIZON_CAP)
    n_transitions = int((H - 1).sum())

    result = {
        "n_patients": int(len(T)),
        "n_encounters": int(T.sum()),
        "T_describe": {k: float(v) for k, v in T.describe().items()},
        "T_distribution": {str(k): int(v) for k, v in T.value_counts().sort_index().items()},
        "H_cap": HORIZON_CAP,
        "H_distribution": {str(k): int(v) for k, v in H.value_counts().sort_index().items()},
        "n_transitions": n_transitions,
        "n_transitions_label": "provisional (H_i - 1 per patient)",
        "n_transitions_uncapped": int((T - 1).sum()),
        "thesis_replay_buffer": THESIS_REPLAY_BUFFER,
        "matches_thesis": n_transitions == THESIS_REPLAY_BUFFER,
    }
    _write_json(result, _out_dir(cfg) / "D6_trajectory_stats.json")
    return result


def write_summary(d1: dict, d2: pd.DataFrame, d3: pd.DataFrame, d4: pd.DataFrame,
                  d5: pd.DataFrame, d6: dict, cfg: dict) -> str:
    """
    Write SUMMARY.md: the key number of each check, its rule, and the
    decision the rule suggests. The suggestion is mechanical; nothing is
    applied.

    Returns
    -------
    str
        The markdown written to <processed_dir>/diagnostics/SUMMARY.md.
    """
    # D1
    flat = d1["K99"] <= FLAT_K99_MAX
    cov = {int(n): v["coverage_ge_n"] for n, v in d1["by_threshold"].items()}
    mask_n = next((n for n in sorted(cov) if cov[n] >= MASK_MIN_COVERAGE), None)
    cov_text = ", ".join(f"{n}→{c:.3f}" for n, c in sorted(cov.items()))

    # D2
    top = d2.iloc[0]
    dependent = d2.loc[d2["cramers_v"] >= DEPENDENCE_V]

    # D3
    change = d3.loc[CHANGE_LEVELS].sum()
    rare_change = [col for col, share in change.items() if share < RARE_CHANGE_SHARE]
    change_text = ", ".join(f"{col.removeprefix('action_')} {share:.1%}" for col, share in change.items())

    # D4
    enc_gap = d4["enc_<30"].max() - d4["enc_<30"].min()
    pat_gap = d4["patient_any_<30"].max() - d4["patient_any_<30"].min()
    lt30_text = "/".join(f"{v:.1%}" for v in d4["enc_<30"])
    pat_text = "/".join(f"{v:.1%}" for v in d4["patient_any_<30"])
    no_stratify = enc_gap < STRATIFY_MAX_GAP and pat_gap < STRATIFY_MAX_GAP

    # D5
    all_zero = d5.loc[d5["all_zero"], "column"].tolist()
    rare = d5.loc[d5["rare"], "column"].tolist()

    rows = [
        ("D1", "Flat vs factored",
         f"n_distinct={d1['n_distinct']} (of {d1['n_possible']}), K95={d1['K95']}, K99={d1['K99']}",
         f"K99 ≤ ~{FLAT_K99_MAX} → flat",
         "Flat joint action (Eqs. 3.20–3.23 as written)" if flat
         else "Factored Q (one 4-way head per sub-action)"),
        ("D1", "Mask threshold n", f"coverage_ge_n: {cov_text}",
         f"min n with ≥{MASK_MIN_COVERAGE}",
         f"n = {mask_n}" if mask_n is not None
         else f"No n in {list(MASK_THRESHOLDS)} reaches {MASK_MIN_COVERAGE}"),
        ("D2", "Sub-action dependence",
         f"max V = {top['cramers_v']:.3f} ({top['sub_action_a']} × {top['sub_action_b']}); "
         f"{len(dependent)}/{len(d2)} pairs with V ≥ {DEPENDENCE_V}",
         f"any V ≥ {DEPENDENCE_V} → dependent",
         "Dependent → supports flat over additive factored Q" if len(dependent)
         else "No pair dependent → additive factored Q is not contradicted"),
        ("D3", "Action imbalance", f"change share (Down+Up): {change_text}",
         f"flag < {RARE_CHANGE_SHARE:.0%}",
         f"Flag: {', '.join(rare_change)}" if rare_change else "No sub-action flagged"),
        ("D4", "Stratify split",
         f"<30 share train/val/test: {lt30_text} (encounters), {pat_text} (patients with any <30)",
         "Δ < 1 pp (both levels) → no",
         "No stratification; keep stratify: false" if no_stratify
         else f"Consider stratifying (Δ enc {enc_gap * 100:.2f} pp, Δ patient {pat_gap * 100:.2f} pp)"),
        ("D5", "Sparse one-hot", f"all_zero: {all_zero}; rare: {rare}", "remove / review",
         "; ".join(filter(None, [
             f"Remove level(s): {', '.join(all_zero)}" if all_zero else "",
             f"Review (merge or document): {', '.join(rare)}" if rare else "",
         ])) or "Nothing to remove or review"),
        ("D6", "Horizon & buffer",
         f"n_transitions = {d6['n_transitions']:,} {d6['n_transitions_label']} "
         f"(thesis: {THESIS_REPLAY_BUFFER:,}; uncapped Σ(T_i − 1) = {d6['n_transitions_uncapped']:,})",
         "match?",
         "Matches Table 3.16" if d6["matches_thesis"]
         else f"Mismatch ({d6['n_transitions'] - THESIS_REPLAY_BUFFER:+,}): update Table 3.16 or the transition definition"),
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
