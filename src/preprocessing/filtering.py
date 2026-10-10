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


def apply_inclusion_exclusion_criteria(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Phase 2 - Inclusion / Exclusion, ENCOUNTER-level (Section 3.3.2).

    Removes individual encounters (not whole patients) that meet any
    disqualifying condition below, then re-checks the >=2-encounter
    longitudinal requirement on what remains, since some patients may
    drop below the threshold purely because their own excluded encounters
    are gone.

    1. discharge_disposition_id in cfg['exclude']['discharge_disposition_id']
       -> terminal / hospice / incomplete-stay discharges.
    2. admission_type_id in cfg['exclude']['admission_type_id']
       -> e.g. newborn/neonatal admission type.
    3. admission_source_id in cfg['exclude']['admission_source_id']
       -> neonatal/gestational referral sources.
    4. age outside cfg['exclude']['age_range'] (inclusive lower bound, exclusive upper
       bound, matching the dataset's '[lo-hi)' bin convention) -> drops
       the paediatric bins below 20; the oldest-old '[90-100)' bin is kept.
    5. Patients left with < cfg['min_encounters_per_patient'] encounters
       after steps 1-4 are dropped entirely (can't form a state-transition
       pair off a single visit).

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after `handle_missing_values`.
    cfg : dict
        Parsed preprocess.yaml, with 'exclude' (including exclude.age_range)
        and 'min_encounters_per_patient' keys.

    Returns
    -------
    pd.DataFrame
        Filtered encounter-level dataframe.
    """
    exclude = cfg['exclude']

    df = df[~df['discharge_disposition_id'].isin(exclude['discharge_disposition_id'])]
    df = df[~df['admission_type_id'].isin(exclude['admission_type_id'])]
    df = df[~df['admission_source_id'].isin(exclude['admission_source_id'])]

    lo, hi = cfg['exclude']['age_range']
    included_age_bins = _age_bins_in_range(df['age'], lo, hi)
    df = df[df['age'].isin(included_age_bins)]

    counts = df['patient_nbr'].value_counts()
    valid_patients = counts[counts >= cfg['min_encounters_per_patient']].index
    df = df[df['patient_nbr'].isin(valid_patients)].copy()

    return df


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