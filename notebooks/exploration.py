"""
Descriptive checks reported in the thesis (Sections 3.3-3.4, Tables 3.8-3.9).

Every function takes an encounter-level dataframe with the ORIGINAL raw
columns, so the same code can describe the raw dataset or the cohort:

- raw: data/raw/diabetic_data.csv as read.
- cohort: the raw rows whose encounter_id is in the processed file
  (see `cohort_with_raw_columns`). The processed file drops change,
  diabetesMed, num_medications and the raw drug columns, so the cohort
  versions of these checks need the raw columns back.

Read the raw CSV with ``keep_default_na=False, na_values=["?"]`` so that
'?' is the only missing marker and the literal lab value 'None' (test not
performed) stays a string. The functions also treat NaN and 'None' alike,
so they still work if a file was read with pandas defaults.
"""

from __future__ import annotations

import pandas as pd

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
    "change": "Describes current action; redundant with action space",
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

# Eq. 3.27-3.28 drug classes
MEDICATION_GROUPS = {
    "sulfonylureas": ["glimepiride", "glyburide", "glipizide"],
    "thiazolidinediones": ["rosiglitazone", "pioglitazone"],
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


def tier_reward_missingness(df: pd.DataFrame) -> None:
    """
    Print missingness in the raw features that feed the dual-tier reward (3.6).

    Tier 1 (Eq. 3.43) uses A1Cresult, max_glu_serum, change, glycaemic
    trend, comorbidity trend, time_in_hospital (vs. rolling average) and
    num_medications (vs. previous encounter). Only A1Cresult and
    max_glu_serum are ever missing; the trends are engineered in Section
    3.4.4. Tier 2 (Eq. 3.44) depends only on 'readmitted', which is never
    missing, so lab missingness is a Tier-1-only concern.
    """
    print("--- Tier-reward feature missingness ---")
    tier1_cols = {
        "A1Cresult": "I_A1c indicator (stable <=8, unstable >8)",
        "max_glu_serum": "I_glu indicator (stable <200, unstable >200)",
        "change": "I_change indicator (No vs Ch)",
        "num_medications": "I_med indicator (<= previous encounter)",
    }
    n = len(df)
    for col, desc in tier1_cols.items():
        if col not in df.columns:
            print(f"  [skip] '{col}' not found in this dataframe.")
            continue
        n_missing = int((~_tested(df[col])).sum())
        print(f"  {col:<15} missing: {n_missing:>7,} / {n:,} "
              f"({n_missing / n * 100:.2f}%)  -> {desc}")

    n_label = int(df["readmitted"].isna().sum())
    print(f"\n  readmitted      missing: {n_label:,} / {n:,} "
          f"({n_label / n * 100:.2f}%, Tier 2 driver)")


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


def medication_group_checks(
    df: pd.DataFrame, groups: dict[str, list[str]] | None = None
) -> None:
    """
    Print, per drug class, how often within-class grouping matters (Eq. 3.27-3.28).

    For each class: encounters by number of prescribed drugs, Up + Down
    conflicts, and Down + Steady (no Up) cases, where a plain ordinal max
    would hide the Down. Conflicting encounters are listed.
    """
    groups = MEDICATION_GROUPS if groups is None else groups
    for group, drugs in groups.items():
        g = df[drugs]
        n_up = g.eq("Up").sum(axis=1)
        n_down = g.eq("Down").sum(axis=1)
        n_steady = g.eq("Steady").sum(axis=1)
        n_active = g.ne("No").sum(axis=1)

        up_down = (n_up > 0) & (n_down > 0)
        down_steady = (n_down > 0) & (n_steady > 0) & (n_up == 0)

        print(f"\n=== {group} ===")
        print("Encounters by number of prescribed drugs in the group:")
        print(n_active.value_counts().sort_index().to_string())
        print(f"Up + Down in same encounter (conflict):      {up_down.sum()}")
        print("Down + Steady, no Up (resolved to Down by φ; an ordinal max would give Steady): "
              f"{down_steady.sum()}")
        if up_down.any():
            cols = ["patient_nbr", "encounter_id", *drugs]
            print(df.loc[up_down, cols].to_string(index=False))
