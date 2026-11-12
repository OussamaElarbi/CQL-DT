"""
Cohort preparation for the diabetic readmission dataset (Thesis Ch.3.3-3.4).

Config is loaded from configs/preprocess.yaml.
"""

import re

import pandas as pd


def handle_missing_values(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Phase 1 - Missing values / dropping (Section 3.4.1).

    - race: Null and '?' placeholder -> 'Unknown' category. Kept as a feature level
      (not dropped) since missingness itself may correlate with outcome.
    - gender: the raw dataset has no '?' here; instead it ships a small
      'Unknown/Invalid' category. Standardised to 'Unknown' so both columns
      share one consistent placeholder label downstream.
    - diag_1, diag_2, diag_3: Missing values -> 'Unknown' category.
    - weight, payer_code, medical_specialty: dropped outright rather than
      imputed. Each is missing ('?') in a large majority of rows in the raw
      data, past any reasonable imputation threshold.

    scripts/preprocess.py reads the raw CSV with read_csv(na_values=['?']),
    so '?' already arrives as NaN and is caught by fillna. The '?' replace
    covers callers that load the CSV differently.

    Parameters
    ----------
    df : pd.DataFrame
        Raw encounter-level dataframe (one row per encounter).
    cfg : dict
        Parsed preprocess.yaml, with 'fill_unknown' and 'drop_columns' keys.

    Returns
    -------
    pd.DataFrame
        Copy of df with missing values encoded and low-value columns dropped.
    """
    df = df.copy()
    for col in cfg['fill_unknown']:                                    # use config, not hardcoded
        df[col] = (df[col].replace({'?': 'Unknown', 'Unknown/Invalid': 'Unknown'})
                          .fillna('Unknown'))                          # catches '?' AND NaN
    return df.drop(columns=cfg['drop_columns'])


def type1_only_encounters(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """
    Flag type-1-only encounters, ENCOUNTER level (decision D1, revised).

    The 5th digit of an ICD-9 250.xx code gives the diabetes type: 1 or 3
    = type I, 0 or 2 = type II. An encounter is type-1-only when any of its
    cfg['grouping']['diag_columns'] matches
    cfg['exclude']['type1_diabetes']['type1_regex'] and none matches
    ['type2_regex'], on the same row.

    Kept (False): encounters with both types in the same encounter (mixed
    coding, possible "double diabetes"), untyped codes without a 5th digit
    (250, 250.x: the type is unknown, so not evidence of type 1), type-2
    only, and encounters with no 250 code. The type is decided per
    encounter, so a patient's other encounters are not affected: a removed
    type-1-only encounter is an exclusion gap like any other
    (feature_engineering.add_data_quality_flags sets missing_data_flag on
    the next kept visit).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw diag_1-diag_3 codes.
    cfg : dict
        Parsed preprocess.yaml, with exclude.type1_diabetes and
        grouping.diag_columns keys.

    Returns
    -------
    pd.Series
        Boolean, aligned with df.index, True on type-1-only encounters.
    """
    tcfg = cfg['exclude']['type1_diabetes']
    codes = df[cfg['grouping']['diag_columns']].astype(str)
    t1 = codes.apply(lambda s: s.str.match(tcfg['type1_regex'])).any(axis=1)
    t2 = codes.apply(lambda s: s.str.match(tcfg['type2_regex'])).any(axis=1)
    return t1 & ~t2


def add_raw_visit_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add _raw_visit_index: 0-based position of each encounter within its patient.

    Positions follow encounter_id order and are taken before any
    encounter-level exclusion. A gap > 1 between two kept consecutive
    encounters then means an encounter was removed between them
    (feature_engineering.add_data_quality_flags, which drops the column).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, right after `handle_missing_values`,
        before any encounter-level exclusion.

    Returns
    -------
    pd.DataFrame
        Copy of df, in its original row order, with an int _raw_visit_index
        column.
    """
    out = df.copy()
    order = out.sort_values(['patient_nbr', 'encounter_id'])
    out['_raw_visit_index'] = order.groupby('patient_nbr').cumcount().reindex(out.index)
    return out


def apply_inclusion_exclusion_criteria(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    """
    Phase 2 - Inclusion / Exclusion, ENCOUNTER-level (Section 3.3.2).

    Removes individual encounters (not whole patients) that meet any
    disqualifying condition below, then re-checks the >=2-encounter
    longitudinal requirement on what remains, since some patients may
    drop below the threshold purely because their own excluded encounters
    are gone. Step 7 is the last filter of the cohort (D8).

    1. Type-1-only encounters (`type1_only_encounters`, D1 revised): a
       type-1 code and no type-2 code in the same encounter.
    2. discharge_disposition_id in cfg['exclude']['discharge_disposition_id']
       -> terminal / hospice / incomplete-stay discharges.
    3. admission_type_id in cfg['exclude']['admission_type_id']
       -> e.g. newborn/neonatal admission type.
    4. admission_source_id in cfg['exclude']['admission_source_id']
       -> neonatal/gestational referral sources.
    5. age outside cfg['exclude']['age_range'] (inclusive lower bound, exclusive upper
       bound, matching the dataset's '[lo-hi)' bin convention) -> drops
       the paediatric bins below 20; the oldest-old '[90-100)' bin is kept.
    6. Only if cfg['include']['primary_diagnosis_diabetes'] (D24,
       experiment): diag_1 not a 250.xx code.
    7. Patients left with < cfg['min_encounters_per_patient'] encounters
       after steps 1-6 are dropped entirely (can't form a state-transition
       pair off a single visit).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after `add_raw_visit_index`.
    cfg : dict
        Parsed preprocess.yaml, with 'exclude' (including exclude.age_range
        and exclude.type1_diabetes), 'include', 'grouping' and
        'min_encounters_per_patient' keys.

    Returns
    -------
    pd.DataFrame
        Filtered encounter-level dataframe.
    list[dict]
        One entry per step: step, visits_removed, visits_remaining,
        patients_remaining.
    """
    exclude = cfg['exclude']
    report = []

    def keep(df, mask, step):
        out = df[mask]
        report.append({'step': step, 'visits_removed': len(df) - len(out),
                       'visits_remaining': len(out),
                       'patients_remaining': out['patient_nbr'].nunique()})
        return out

    df = keep(df, ~type1_only_encounters(df, cfg), "Type-1-only encounters (D1)")
    df = keep(df, ~df['discharge_disposition_id'].isin(exclude['discharge_disposition_id']),
              f"Discharge {exclude['discharge_disposition_id']}")
    df = keep(df, ~df['admission_type_id'].isin(exclude['admission_type_id']),
              f"Admission type {exclude['admission_type_id']}")
    df = keep(df, ~df['admission_source_id'].isin(exclude['admission_source_id']),
              f"Admission source {exclude['admission_source_id']}")

    lo, hi = cfg['exclude']['age_range']
    included_age_bins = _age_bins_in_range(df['age'], lo, hi)
    df = keep(df, df['age'].isin(included_age_bins), f"Age outside [{lo}, {hi})")

    if cfg['include']['primary_diagnosis_diabetes']:
        df = keep(df, df['diag_1'].astype(str).str.match(r'^250(\.|$)'),
                  "Primary diagnosis not diabetes (D24)")

    min_enc = cfg['min_encounters_per_patient']
    counts = df['patient_nbr'].value_counts()
    valid_patients = counts[counts >= min_enc].index
    df = keep(df, df['patient_nbr'].isin(valid_patients), f"Patients with < {min_enc} visits")

    return df.copy(), report


def _age_bins_in_range(age_series: pd.Series, lo: int, hi: int) -> list:
    """
    Helper: resolve which '[a-b)' age-bin labels fall within [lo, hi)
    without hardcoding bin strings, so a config change (e.g. [30, 80])
    doesn't require touching this file.
    """
    bins = age_series.dropna().unique()
    kept = []
    for b in bins:
        m = re.match(r'\[(\d+)-(\d+)\)', str(b))
        if not m:
            continue
        b_lo, b_hi = int(m.group(1)), int(m.group(2))
        if b_lo >= lo and b_hi <= hi:
            kept.append(b)
    return kept
