"""
Descriptive checks reported in the thesis (Sections 3.3-3.4, Tables 3.8-3.9).

Every function takes an encounter-level dataframe with the ORIGINAL raw
columns, so the same code can describe the raw dataset or the cohort:

- raw: data/raw/diabetic_data.csv as read.
- cohort: the raw rows whose encounter_id is in the processed file
  (see `cohort_with_raw_columns`). The processed file drops diabetesMed,
  num_medications and the raw drug columns, so the cohort versions of
  these checks need the raw columns back. change is kept in the processed
  file as an aux column for the reward rules (D6).

Pipeline logic (diagnosis grouping, exclusions, drug classes) is imported
from src/ and read from the config, never re-typed here.

Read the raw CSV with ``keep_default_na=False, na_values=["?"]`` so that
'?' is the only missing marker and the literal lab value 'None' (test not
performed) stays a string. The functions also treat NaN and 'None' alike,
so they still work if a file was read with pandas defaults.
"""

from __future__ import annotations

import pandas as pd

from src.preprocessing import encoding, filtering

# Table 3.8: non-medical features compared by dominance ratio
NON_MEDICAL_FEATURES = [
    "number_emergency", "number_outpatient", "race", "discharge_disposition_id",
    "gender", "number_diagnoses", "change", "num_procedures", "A1Cresult",
    "max_glu_serum", "number_inpatient", "age", "time_in_hospital",
    "diag_1", "diag_2", "diag_3", "admission_source_id", "admission_type_id",
]

# Table 3.9: decision + reason per medication feature
# (keep in sync with drop_medications / drop_non_state in preprocess.yaml)
MEDICATION_DROP = {
    "metformin-rosiglitazone": "Zero-Variance",
    "metformin-pioglitazone": "Zero-Variance",
    "citoglipton": "Zero-Variance",
    "acetohexamide": "Zero-Variance",
    "examide": "Zero-Variance",
    "glimepiride-pioglitazone": "Near-Zero Variance",
    "troglitazone": "Withdrawn from market (Graham et al. 2003)",
    "glipizide-metformin": "Near-Zero Variance",
    "miglitol": "Near-Zero Variance",
    "tolbutamide": "Obsolete medication (ADA 2008)",
    "tolazamide": "Near-Zero Variance",
    "chlorpropamide": "Near-Zero Variance",
    "acarbose": "Near-Zero Variance",
    "nateglinide": "Near-Zero Variance",
    "glyburide-metformin": "Near-Zero Variance",
    "change": "Describes current action; kept as aux column for reward rules (D6), not in state",
    "diabetesMed": "Describes current action; redundant with action space",
}
MEDICATION_KEEP = {
    "metformin": "Keep",
    "insulin": "Keep",
    "repaglinide": "Keep",
    "glimepiride": "Keep as Sulfonylureas group",
    "glyburide": "Keep as Sulfonylureas group",
    "glipizide": "Keep as Sulfonylureas group",
    "rosiglitazone": "Keep as Thiazolidinediones group",
    "pioglitazone": "Keep as Thiazolidinediones group",
}

def cohort_with_raw_columns(
    raw: pd.DataFrame, processed: pd.DataFrame
) -> pd.DataFrame:
    """
    Select the cohort encounters from the raw data, keeping the raw columns.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw encounter-level dataframe (diabetic_data.csv).
    processed : pd.DataFrame
        Processed cohort (preprocessed_data.csv); only its encounter_id
        column is used.

    Returns
    -------
    pd.DataFrame
        Rows of raw whose encounter_id is in processed.

    Raises
    ------
    ValueError
        If a processed encounter_id is not found in raw.
    """
    ids = set(processed["encounter_id"])
    cohort = raw[raw["encounter_id"].isin(ids)].copy()
    if len(cohort) != len(ids):
        raise ValueError(
            f"{len(ids) - len(cohort)} processed encounter_ids are missing from raw."
        )
    return cohort


def _tested(series: pd.Series) -> pd.Series:
    """Return True where a lab was performed (neither NaN nor 'None')."""
    return ~(series.isna() | (series == "None"))


def readmission_breakdown(df: pd.DataFrame) -> None:
    """
    Print how many encounters are readmitted vs. not.

    Reports the raw 3-way split of 'readmitted' ('NO', '>30', '<30') and the
    binary view (>30 and <30 collapsed into "Readmitted"), Section 3.4.3.
    """
    print("--- Readmission breakdown (encounter-level) ---")
    raw_counts = df["readmitted"].value_counts()
    raw_pct = df["readmitted"].value_counts(normalize=True) * 100
    for label in raw_counts.index:
        print(f"  {label:>5}: {raw_counts[label]:>7,}  ({raw_pct[label]:.2f}%)")

    is_readmitted = df["readmitted"].isin(["<30", ">30"])
    n = len(df)
    print(f"\n  Readmitted (any):     {is_readmitted.sum():,} "
          f"({is_readmitted.mean() * 100:.2f}%)")
    print(f"  Not readmitted (NO):  {(~is_readmitted).sum():,} "
          f"({(~is_readmitted).sum() / n * 100:.2f}%)")


def patients_with_tests_taken(df: pd.DataFrame) -> None:
    """
    Print how many patients had A1Cresult / max_glu_serum tested at least once.

    A patient counts as tested when at least one of their encounters has a
    value other than 'test not performed'.
    """
    a1c_taken = _tested(df["A1Cresult"])
    glu_taken = _tested(df["max_glu_serum"])

    patients_a1c = df.loc[a1c_taken, "patient_nbr"].nunique()
    patients_glu = df.loc[glu_taken, "patient_nbr"].nunique()
    patients_both = df.loc[a1c_taken & glu_taken, "patient_nbr"].nunique()
    total = df["patient_nbr"].nunique()

    print("--- Patients with tests taken (>=1 encounter) ---")
    for name, n in [("A1Cresult tested:", patients_a1c),
                    ("max_glu_serum tested:", patients_glu),
                    ("Both tested (same encounter):", patients_both)]:
        print(f"  {name:<30} {n:,} / {total:,} ({n / total * 100:.2f}%)")


def patients_on_diabetes_meds(df: pd.DataFrame) -> None:
    """Print how many patients have diabetesMed == 'Yes' on >= 1 encounter."""
    on_meds = df.loc[df["diabetesMed"] == "Yes", "patient_nbr"].nunique()
    total = df["patient_nbr"].nunique()

    print("--- Patients on diabetes medication (>=1 encounter) ---")
    print(f"  On diabetesMed='Yes': {on_meds:,} / {total:,} "
          f"({on_meds / total * 100:.2f}%)")


def _dominance(series: pd.Series) -> tuple[object, float]:
    """Return the most frequent value and its share (%), NaN shown as 'Missing'."""
    vc = series.fillna("Missing").value_counts(normalize=True) * 100
    return vc.index[0], round(float(vc.iloc[0]), 2)


def non_medical_dominance_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build Table 3.8: dominant state and dominance ratio per non-medical feature.

    NaN (a '?' in the raw file) is counted as its own 'Missing' state; the
    lab value 'None' (not tested) is its own state too.

    Returns
    -------
    pd.DataFrame
        Columns Feature, Dominant State, Dominance Ratio (%), sorted by ratio.
    """
    rows = []
    for f in NON_MEDICAL_FEATURES:
        state, ratio = _dominance(df[f])
        rows.append({"Feature": f, "Dominant State": state,
                     "Dominance Ratio (%)": ratio})
    return (pd.DataFrame(rows)
            .sort_values("Dominance Ratio (%)", ascending=False)
            .reset_index(drop=True))


def medication_selection_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build Table 3.9: dominance ratio, decision and reason per medication feature.

    Returns
    -------
    pd.DataFrame
        Columns Feature, Dominant State, Dominance Ratio (%), Decision,
        Reason, sorted by ratio.
    """
    rows = []
    for f in [*MEDICATION_DROP, *MEDICATION_KEEP]:
        state, ratio = _dominance(df[f])
        rows.append({
            "Feature": f,
            "Dominant State": state,
            "Dominance Ratio (%)": ratio,
            "Decision": "Drop" if f in MEDICATION_DROP else MEDICATION_KEEP[f],
            "Reason": MEDICATION_DROP.get(f, "(ADA 2008)"),
        })
    return (pd.DataFrame(rows)
            .sort_values("Dominance Ratio (%)", ascending=False)
            .reset_index(drop=True))


def medication_group_checks(df: pd.DataFrame, cfg: dict) -> dict:
    """
    Print, per drug class, how often within-class grouping matters (Eq. 3.27-3.28, D2).

    The classes are the cfg['exclude']['same_class_concurrent']['sub_actions']
    entries of cfg['action_space']['sub_actions'] (sulfonylureas,
    thiazolidinediones). For each class: encounters by number of active
    (non-"No") drugs, Up + Down conflicts, Down + Steady (no Up) cases,
    where a plain ordinal max would hide the Down, and the label
    combinations of the active drugs in encounters with at least
    min_active_drugs of them (e.g. "Steady + Up"). Conflicting encounters
    are listed. Last, the visits D2 removes, from
    `filtering.exclude_same_class_concurrent`.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw drug columns.
    cfg : dict
        Parsed preprocess.yaml, with exclude.same_class_concurrent and
        action_space.sub_actions keys.

    Returns
    -------
    dict
        'combinations': one row per (class, combination) with its visit
        count (empty when no encounter has two active drugs in a class);
        'd2_report': the report of exclude_same_class_concurrent.
    """
    scfg = cfg['exclude']['same_class_concurrent']
    combos = []
    for sub_action in scfg['sub_actions']:
        drugs = cfg['action_space']['sub_actions'][sub_action]
        g = df[drugs]
        n_up = g.eq("Up").sum(axis=1)
        n_down = g.eq("Down").sum(axis=1)
        n_steady = g.eq("Steady").sum(axis=1)
        n_active = g.ne("No").sum(axis=1)

        up_down = (n_up > 0) & (n_down > 0)
        down_steady = (n_down > 0) & (n_steady > 0) & (n_up == 0)

        print(f"\n=== {sub_action} ({', '.join(drugs)}) ===")
        print("Encounters by number of active drugs in the class:")
        print(n_active.value_counts().sort_index().to_string())
        print(f"Up + Down in same encounter (conflict):      {up_down.sum()}")
        print("Down + Steady, no Up (resolved to Down by φ; an ordinal max would give Steady): "
              f"{down_steady.sum()}")
        if up_down.any():
            cols = ["patient_nbr", "encounter_id", *drugs]
            print(df.loc[up_down, cols].to_string(index=False))

        multi = g[n_active >= scfg['min_active_drugs']]
        labels = multi.apply(lambda row: " + ".join(sorted(row[row.ne("No")])), axis=1)
        counts = labels.value_counts()
        print(f"Encounters with >= {scfg['min_active_drugs']} active drugs: {len(multi)}")
        if len(counts):
            print("Label combinations of the active drugs:")
            print(counts.to_string())
        combos.extend({"class": sub_action, "combination": label, "visits": int(n)}
                      for label, n in counts.items())

    _, report = filtering.exclude_same_class_concurrent(df, cfg)
    print(f"\nVisits removed by D2 (exclude_same_class_concurrent): {report}")
    return {"combinations": pd.DataFrame(combos, columns=["class", "combination", "visits"]),
            "d2_report": report}


def diag_groups(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Group label of every diagnosis column (cfg['grouping']['diag_columns']).

    Uses the pipeline's `encoding._group_icd9`; a missing code (NaN or
    'Unknown') is 'Unknown'.

    Returns
    -------
    pd.DataFrame
        One column per diagnosis column, same index as df.
    """
    out = {}
    for col in cfg['grouping']['diag_columns']:
        codes = df[col].fillna("Unknown").astype(str)
        out[col] = codes.map({c: encoding._group_icd9(c) for c in codes.unique()})
    return pd.DataFrame(out, index=df.index)


def _has_previous_visit(df: pd.DataFrame) -> pd.Series:
    """
    True where the patient has an earlier visit in df.

    Uses is_first_visit == 0 when the column is present (the cohort's
    previous KEPT visit); otherwise the encounter_id order within the
    patient (raw order).
    """
    if "is_first_visit" in df.columns:
        return df["is_first_visit"].eq(0)
    order = df.sort_values(["patient_nbr", "encounter_id"])
    return order.groupby("patient_nbr").cumcount().gt(0).reindex(df.index)


def reward_rule_inputs(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    How often each input of the guideline-concordance rules is observed.

    Descriptive only: no reward logic. Each row counts the encounters where
    the input is present. Diagnosis groups come from `diag_groups` (the
    pipeline's ICD-9 grouping) over every diagnosis column. "A previous
    kept visit exists" uses is_first_visit == 0 when df has the column
    (cohort), else the raw encounter order.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with A1Cresult, max_glu_serum, the raw
        diagnosis codes, change and readmitted.
    cfg : dict
        Parsed preprocess.yaml, with a grouping.diag_columns key.

    Returns
    -------
    pd.DataFrame
        Columns input, used_by, count, share (count / encounters).
    """
    a1c, glu = df["A1Cresult"], df["max_glu_serum"]
    groups = diag_groups(df, cfg)
    rows = [
        ('A1C measured (≠ "None")', "R01–R03, R17", _tested(a1c)),
        ('A1C = ">8"', "R02/R03 trigger", a1c.eq(">8")),
        ('A1C = "Norm"', "R01 (at goal), R17", a1c.eq("Norm")),
        ('max glucose ">200" or ">300"', "R05/R07 trigger, R17 exception", glu.isin([">200", ">300"])),
        ("A1C or max glucose measured", "guideline-rule inputs at t", _tested(a1c) | _tested(glu)),
        ("HeartFailure in any of diag_1–3", "R13, R14", groups.eq("HeartFailure").any(axis=1)),
        *((f"{g} in any of diag_1–3", "R11", groups.eq(g).any(axis=1))
          for g in ("RenalFailure", "COPD", "Septicaemia")),
        ("A previous kept visit exists", "R12, R13/R14 discontinuation", _has_previous_visit(df)),
        ('change == "Ch"', "R12, R13/R14 discontinuation", df["change"].eq("Ch")),
        ("readmitted present", "Tier 2", df["readmitted"].notna()),
    ]
    n = len(df)
    return pd.DataFrame([{"input": name, "used_by": used_by, "count": int(mask.sum()),
                          "share": mask.sum() / n} for name, used_by, mask in rows])


def diabetes_type_coding(df: pd.DataFrame, cfg: dict, history: pd.DataFrame | None = None) -> dict:
    """
    How the diabetes type is coded in diag_1-diag_3 (D1).

    A visit has a 250.xx code when any diagnosis groups to 'Diabetes'
    (`diag_groups`). A code is typed when it matches
    cfg['exclude']['type1_diabetes']['type1_regex'] or ['type2_regex'] (5th
    digit); 250 and 250.x are untyped. The patient counts come from
    `filtering.exclude_type1_patients`, over df's encounters only.

    The pipeline classifies a patient on the full raw history, before any
    other exclusion. Pass that history (e.g. the raw data) to also count
    df's patients and visits that are mixed on it: the patients
    exclude_type1_patients keeps with keep_mixed true but drops with
    keep_mixed false.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw diagnosis codes.
    cfg : dict
        Parsed preprocess.yaml, with exclude.type1_diabetes and
        grouping.diag_columns keys.
    history : pd.DataFrame, optional
        Encounter-level dataframe holding every encounter of df's patients.

    Returns
    -------
    dict
        visits_any_250, visits_typed, visits_untyped_only,
        type1_only_patients, type1_only_visits, mixed_patients_kept and
        mixed_visits_kept; with history, also mixed_patients_by_history
        and mixed_visits_by_history.
    """
    tcfg = cfg['exclude']['type1_diabetes']
    codes = df[cfg['grouping']['diag_columns']].astype(str)
    typed = codes.apply(lambda s: s.str.match(tcfg['type1_regex']) | s.str.match(tcfg['type2_regex']))
    any_250 = diag_groups(df, cfg).eq("Diabetes").any(axis=1)
    any_typed = typed.any(axis=1)
    _, report = filtering.exclude_type1_patients(df, cfg)
    result = {
        "visits_any_250": int(any_250.sum()),
        "visits_typed": int((any_250 & any_typed).sum()),
        "visits_untyped_only": int((any_250 & ~any_typed).sum()),
        **report,
    }
    if history is not None:
        def kept_patients(keep_mixed):
            # same config with only keep_mixed changed
            exclude = {**cfg['exclude'], 'type1_diabetes': {**tcfg, 'keep_mixed': keep_mixed}}
            kept, _ = filtering.exclude_type1_patients(history, {**cfg, 'exclude': exclude})
            return set(kept['patient_nbr'])
        mixed = kept_patients(True) - kept_patients(False)
        in_mixed = df['patient_nbr'].isin(mixed)
        result["mixed_patients_by_history"] = int(df.loc[in_mixed, 'patient_nbr'].nunique())
        result["mixed_visits_by_history"] = int(in_mixed.sum())
    return result
