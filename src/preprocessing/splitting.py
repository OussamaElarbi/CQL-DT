"""
Patient-level train/validation/test split (Phase 4).

Every encounter of a patient goes to the same split, so no patient's
trajectory is seen in more than one split. The split is the only source of
randomness in preprocessing and depends only on cfg['seed'] and the set of
patient IDs, not on row order.

Config is loaded from configs/preprocess.yaml (the 'seed', 'split' and
'processed_dir' keys).
"""

from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_NAMES = ("train", "val", "test")


def split_by_patient(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split encounters into train/val/test by patient.

    1. Sort the unique patient IDs, then shuffle them with
       np.random.default_rng(cfg['seed']).
    2. The first round(train * N) patients go to train, the next
       round(val * N) to val, and the remainder to test.
    3. Each split holds every encounter of its patients, sorted by
       (patient, encounter_id), with a fresh index.

    The patient IDs of each split are written to
    <processed_dir>/<name>/<name>_patients.csv, and the size and
    readmitted distribution of each split are printed.

    Parameters
    ----------
    df : pd.DataFrame
        Encounter-level dataframe after feature engineering.
    cfg : dict
        Parsed preprocess.yaml, with 'seed', 'split' (train, val, test,
        group_by) and 'processed_dir' keys.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        The train, val and test dataframes.

    Raises
    ------
    KeyError
        If the group_by, encounter_id or readmitted column is missing.
    ValueError
        If the ratios do not sum to 1, or the splits are not a partition of
        the patients and encounters of df.
    """
    scfg = cfg['split']
    group_by = scfg['group_by']
    ratios = {name: scfg[name] for name in SPLIT_NAMES}
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1, got {ratios} (sum {sum(ratios.values())}).")
    missing = {group_by, 'encounter_id', 'readmitted'} - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    # sort before shuffling so the split does not depend on row order
    patients = np.sort(df[group_by].unique())
    patients = np.random.default_rng(cfg['seed']).permutation(patients)
    n = len(patients)
    n_train = round(ratios['train'] * n)
    n_val = round(ratios['val'] * n)
    if n_train + n_val > n:
        raise ValueError(f"n_train ({n_train}) + n_val ({n_val}) exceeds the {n} patients.")
    patient_ids = dict(zip(SPLIT_NAMES, np.split(patients, [n_train, n_train + n_val])))

    splits = {
        name: (df[df[group_by].isin(ids)]
               .sort_values([group_by, 'encounter_id'])
               .reset_index(drop=True))
        for name, ids in patient_ids.items()
    }

    _check_partition(df, splits, group_by)
    for name, split in splits.items():
        _print_split_summary(name, split, group_by)
    _save_patient_ids(patient_ids, group_by, cfg)

    return splits['train'], splits['val'], splits['test']


def _check_partition(df: pd.DataFrame, splits: dict, group_by: str) -> None:
    """Raise ValueError unless splits partition the patients and encounters of df."""
    patient_sets = {name: set(split[group_by]) for name, split in splits.items()}

    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            shared = patient_sets[a] & patient_sets[b]
            if shared:
                raise ValueError(f"{len(shared)} patients are in both {a} and {b}.")

    if set().union(*patient_sets.values()) != set(df[group_by]):
        raise ValueError("The union of the split patients differs from the patients in df.")
    n_rows = sum(len(split) for split in splits.values())
    if n_rows != len(df):
        raise ValueError(f"The splits hold {n_rows} encounters, df holds {len(df)}.")

    # every patient has all their encounters inside one split
    full_counts = df[group_by].value_counts()
    for name, split in splits.items():
        counts = split[group_by].value_counts()
        if not counts.equals(full_counts.reindex(counts.index)):
            raise ValueError(f"Some patients in {name} are missing encounters.")


def _print_split_summary(name: str, split: pd.DataFrame, group_by: str) -> None:
    """Print the patient and encounter counts and readmitted distribution of a split."""
    counts = split['readmitted'].value_counts().reindex(["NO", ">30", "<30"], fill_value=0)
    dist = ", ".join(f"{label} {n} ({n / len(split):.1%})" for label, n in counts.items())
    print(f"{name:>5}: {split[group_by].nunique()} patients, {len(split)} encounters | readmitted: {dist}")


def _save_patient_ids(patient_ids: dict, group_by: str, cfg: dict) -> None:
    """Write each split's sorted patient IDs to <processed_dir>/<name>/<name>_patients.csv."""
    for name, ids in patient_ids.items():
        out_dir = Path(cfg['processed_dir']) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({group_by: np.sort(ids)}).to_csv(out_dir / f"{name}_patients.csv", index=False)
