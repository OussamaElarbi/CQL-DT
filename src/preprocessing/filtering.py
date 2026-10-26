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


def exclude_type1_patients(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Exclude patients with type-1 diabetes only, PATIENT-level (decision D1).

    The 5th digit of an ICD-9 250.xx code gives the diabetes type: 1 or 3
    = type I, 0 or 2 = type II. Over all of a patient's encounters and
    diag_1-diag_3:
    - has_t1: any code matches cfg['exclude']['type1_diabetes']['type1_regex'];
    - has_t2: any code matches ['type2_regex'].
    Every encounter of a patient with has_t1 and not has_t2 is dropped.
    Patients with both types (mixed coding, possible "double diabetes") are
    kept when keep_mixed is true; otherwise every has_t1 patient is dropped.
    Codes without a 5th digit (250, 250.x) are untyped and match neither
    pattern.

    Runs before any other exclusion, so the patient's full encounter
    history decides the type.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe, after `handle_missing_values` (diagnosis
        codes are strings, 'Unknown' when missing).
    cfg : dict
        Parsed preprocess.yaml, with exclude.type1_diabetes and
        grouping.diag_columns keys.

    Returns
    -------
    pd.DataFrame
        Copy of df without the excluded patients.
    dict
        type1_only_patients, type1_only_visits, mixed_patients_kept and
        mixed_visits_kept (the mixed counts are 0 when keep_mixed is false).
    """
    tcfg = cfg['exclude']['type1_diabetes']
    codes = df[cfg['grouping']['diag_columns']].astype(str)
    t1_visit = codes.apply(lambda s: s.str.match(tcfg['type1_regex'])).any(axis=1)
    t2_visit = codes.apply(lambda s: s.str.match(tcfg['type2_regex'])).any(axis=1)
    has_t1 = t1_visit.groupby(df['patient_nbr']).transform('any')
    has_t2 = t2_visit.groupby(df['patient_nbr']).transform('any')

    t1_only = has_t1 & ~has_t2
    mixed = has_t1 & has_t2
    drop = has_t1 if not tcfg['keep_mixed'] else t1_only
    kept_mixed = mixed & ~drop

    report = {
        'type1_only_patients': int(df.loc[t1_only, 'patient_nbr'].nunique()),
        'type1_only_visits': int(t1_only.sum()),
        'mixed_patients_kept': int(df.loc[kept_mixed, 'patient_nbr'].nunique()),
        'mixed_visits_kept': int(kept_mixed.sum()),
    }
    return df[~drop].copy(), report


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
        Encounter-level dataframe, right after `exclude_type1_patients`.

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


def exclude_same_class_concurrent(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Exclude encounters with two active drugs of the same class, ENCOUNTER-level (D2).

    For each sub-action in cfg['exclude']['same_class_concurrent']['sub_actions'],
    its drugs are read from cfg['action_space']['sub_actions']. An encounter
    is dropped if at least min_active_drugs of those drugs have a status
    other than "No", whatever the labels (Steady + Steady included). Only
    the encounter is dropped; the patient's other encounters stay.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe with the raw drug columns, after
        `drop_excluded_medications`.
    cfg : dict
        Parsed preprocess.yaml, with exclude.same_class_concurrent and
        action_space.sub_actions keys.

    Returns
    -------
    pd.DataFrame
        Copy of df without the excluded encounters.
    dict
        Visits removed per sub-action (<sub_action>_visits), visits flagged
        by more than one class (overlap_visits) and the total removed with
        the overlap counted once (total_visits).
    """
    scfg = cfg['exclude']['same_class_concurrent']
    report = {}
    flagged = pd.DataFrame(index=df.index)
    for sub_action in scfg['sub_actions']:
        drugs = cfg['action_space']['sub_actions'][sub_action]
        flagged[sub_action] = df[drugs].ne("No").sum(axis=1) >= scfg['min_active_drugs']
        report[f'{sub_action}_visits'] = int(flagged[sub_action].sum())
    drop = flagged.any(axis=1)
    report['overlap_visits'] = int((flagged.sum(axis=1) > 1).sum())
    report['total_visits'] = int(drop.sum())
    return df[~drop].copy(), report


def apply_inclusion_exclusion_criteria(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    """
    Phase 2 - Inclusion / Exclusion, ENCOUNTER-level (Section 3.3.2).

    Removes individual encounters (not whole patients) that meet any
    disqualifying condition below, then re-checks the >=2-encounter
    longitudinal requirement on what remains, since some patients may
    drop below the threshold purely because their own excluded encounters
    are gone. Runs after `exclude_same_class_concurrent`, so step 5 is the
    last filter of the cohort (D8).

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

    df = keep(df, ~df['discharge_disposition_id'].isin(exclude['discharge_disposition_id']),
              f"Discharge {exclude['discharge_disposition_id']}")
    df = keep(df, ~df['admission_type_id'].isin(exclude['admission_type_id']),
              f"Admission type {exclude['admission_type_id']}")
    df = keep(df, ~df['admission_source_id'].isin(exclude['admission_source_id']),
              f"Admission source {exclude['admission_source_id']}")

    lo, hi = cfg['exclude']['age_range']
    included_age_bins = _age_bins_in_range(df['age'], lo, hi)
    df = keep(df, df['age'].isin(included_age_bins), f"Age outside [{lo}, {hi})")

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