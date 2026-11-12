"""
Offline transition dataset for the factored-CQL run (Spec S6 v2, Spec P7).

One transition per visit (D19): a patient with T visits gives T - 1
bootstrapped transitions (s_t -> s_{t+1}, done = 0) and one terminal
transition at the last visit (done = 1, next_state = 0). Actions are the 8
drug-level indices over status_levels (D20). The reward components are
stored separately and combined only by the training config (D21). The
unreliable-link fields (D22) and the Tier-1 sampling stratum (D34) are
stored so training never recomputes them.

Only the Option 2 reward build is read (D35): load_rewards refuses a build
whose rewards_meta.json records compliance_reward: true, or whose hash no
longer matches rewards.csv.

Every path is resolved against PROJECT_ROOT, not the working directory
(D39); the meta stores paths relative to the project root. The meta also
stores the hash of every input and of every <split>.npz (D41), and
load_transitions refuses any file that no longer matches.

Config is loaded from configs/transitions.yaml (load_config), with the
parsed preprocess.yaml attached under cfg['preprocess'].
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.action_space import ACTION_COLS

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path: str | Path) -> Path:
    """Return path unchanged if absolute, else PROJECT_ROOT / path (D39)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


META_NAME = "transitions_meta.json"
REWARDS_META_NAME = "rewards_meta.json"
RULE_COLUMN = re.compile(r"^R\d{2}$")          # rule totals in rewards.csv (R07, R11, ...)
FLOAT_KEYS_FIXED = ["state", "next_state", "tier1", "tier1_per_drug", "tier1_per_rule", "link_loss_weight"]


# ---------------------------------------------------------------- helpers

def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path = "configs/transitions.yaml") -> dict:
    """
    Parsed transitions.yaml with the parsed preprocess.yaml under cfg['preprocess'].

    A relative path (the default included) is resolved against PROJECT_ROOT (D39).
    """
    with open(project_path(path)) as file:
        cfg = yaml.safe_load(file)
    with open(project_path(cfg['preprocess_config'])) as file:
        cfg['preprocess'] = yaml.safe_load(file)
    return cfg


def _relative_split_path(split_name: str, cfg: dict) -> Path:
    """Split file as configured (relative to the project root); stored in the meta."""
    return Path(cfg['splits_dir']) / split_name / f"{split_name}.csv"


def _relative_rewards_path(cfg: dict) -> Path:
    """rewards.csv as configured (relative to the project root); stored in the meta."""
    return Path(cfg['rewards_dir']) / "rewards.csv"


def _split_path(split_name: str, cfg: dict) -> Path:
    return project_path(_relative_split_path(split_name, cfg))


def _rewards_path(cfg: dict) -> Path:
    return project_path(_relative_rewards_path(cfg))


def _drugs() -> list[str]:
    return [action_column.removeprefix("action_") for action_column in ACTION_COLS]


def _float_keys(cfg: dict) -> list[str]:
    return FLOAT_KEYS_FIXED + [f"tier2_{variant}" for variant in cfg['tier2_variants']]


def _sorted(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows in chronological order within each patient: (group_by, encounter_id)."""
    patient_column = cfg['preprocess']['split']['group_by']
    return df.sort_values([patient_column, "encounter_id"], kind="stable", ignore_index=True)


# ---------------------------------------------------------------- loading

def load_rewards(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Read the Option 2 reward table and its settings record (D35).

    Parameters
    ----------
    cfg : dict
        Parsed transitions.yaml ('rewards_dir').

    Returns
    -------
    rewards : pd.DataFrame
        <rewards_dir>/rewards.csv, one row per cohort visit.
    rewards_meta : dict
        <rewards_dir>/rewards_meta.json, as written by scripts/build_rewards.py.

    Raises
    ------
    FileNotFoundError
        If rewards_meta.json is missing.
    ValueError
        If the meta's rewards_sha256 differs from the hash of rewards.csv
        (stale build), or the meta does not record
        tier1.compliance_reward = false.
    """
    rewards_path = _rewards_path(cfg)
    meta_path = project_path(cfg['rewards_dir']) / REWARDS_META_NAME
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} is missing: re-run python -m scripts.build_rewards (D35).")
    meta = json.loads(meta_path.read_text())

    actual_sha256 = sha256_file(rewards_path)
    if meta.get('rewards_sha256') != actual_sha256:
        raise ValueError(f"Stale reward build: {meta_path} records sha256 {meta.get('rewards_sha256')}, "
                         f"{rewards_path} has {actual_sha256}. Re-run python -m scripts.build_rewards.")

    compliance_reward = meta.get('tier1', {}).get('compliance_reward')
    if compliance_reward is not False:
        raise ValueError(f"S6 uses Option 2 rewards only (D35): {meta_path} records "
                         f"tier1.compliance_reward = {compliance_reward!r}.")

    return pd.read_csv(rewards_path), meta


def load_split(split: str, rewards: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Read one split file and inner-join its rewards on encounter_id.

    Parameters
    ----------
    split : str
        Split name; the file is <splits_dir>/<split>/<split>.csv.
    rewards : pd.DataFrame
        Reward table from load_rewards (all cohort visits).
    cfg : dict
        Parsed transitions.yaml with cfg['preprocess'].

    Returns
    -------
    pd.DataFrame
        Split columns plus the reward columns, sorted by
        (patient_nbr, encounter_id), with a fresh RangeIndex.

    Raises
    ------
    ValueError
        If a split visit has no reward row, the join changes the row
        count, or patient_nbr disagrees between the two files.
    """
    # keep_default_na=False: labels such as 'None' or 'NO' stay strings; blanks still become NaN
    df = pd.read_csv(_split_path(split, cfg), keep_default_na=False, na_values=[""], low_memory=False)

    unmatched = ~df['encounter_id'].isin(rewards['encounter_id'])
    if unmatched.any():
        raise ValueError(f"{split}: {int(unmatched.sum())} visits have no reward row "
                         f"(e.g. encounter_id {df.loc[unmatched, 'encounter_id'].iloc[0]}).")

    merged = df.merge(rewards, on="encounter_id", how="inner", suffixes=("", "_rewards"))
    if len(merged) != len(df):
        raise ValueError(f"{split}: the reward join changed the row count ({len(df)} -> {len(merged)}); "
                         "duplicate encounter_id in rewards.csv?")

    patient_differs = merged['patient_nbr'] != merged['patient_nbr_rewards']
    if patient_differs.any():
        first_encounter = merged.loc[patient_differs, 'encounter_id'].iloc[0]
        raise ValueError(f"{split}: patient_nbr differs between the split and rewards.csv on "
                         f"{int(patient_differs.sum())} visits (e.g. encounter_id {first_encounter}).")

    return _sorted(merged.drop(columns="patient_nbr_rewards"), cfg)


# ---------------------------------------------------------------- building

def _validate_inputs(df: pd.DataFrame, feature_cols: dict, cfg: dict) -> None:
    """Raise ValueError on any input problem listed in build_transitions."""
    configured_actions = list(cfg['preprocess']['action_space']['sub_actions'])
    if not (feature_cols['action_columns'] == configured_actions == ACTION_COLS):
        raise ValueError(f"Action columns disagree: feature_columns.json {feature_cols['action_columns']}, "
                         f"preprocess.yaml {configured_actions}, ACTION_COLS {ACTION_COLS}.")

    state_columns = feature_cols['state_columns']
    missing = [column for column in state_columns if column not in df.columns]
    if missing:
        raise ValueError(f"State columns missing from the split: {missing}")
    non_numeric = [column for column in state_columns if not pd.api.types.is_numeric_dtype(df[column])]
    if non_numeric:
        raise ValueError(f"Non-numeric state columns: {non_numeric}")
    with_nan = [column for column in state_columns if df[column].isna().any()]
    if with_nan:
        raise ValueError(f"State columns with NaN: {with_nan}")

    rule_columns = sorted(column for column in df.columns if RULE_COLUMN.match(column))
    if sorted(cfg['rules']) != rule_columns:
        raise ValueError(f"Configured rules {cfg['rules']} do not match the rule columns in "
                         f"rewards.csv {rule_columns}.")

    required = (ACTION_COLS + cfg['link_flags'] + ["tier1"] + [f"tier1__{drug}" for drug in _drugs()]
                + [f"tier2_{variant}" for variant in cfg['tier2_variants']])
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the split or rewards.csv: {missing}")


def _encode_actions(df: pd.DataFrame, levels: list[str]) -> np.ndarray:
    """[N, 8] int8 level indices (D20); raises ValueError on a label outside levels."""
    level_to_index = {level: position for position, level in enumerate(levels)}
    action_indices = np.empty((len(df), len(ACTION_COLS)), dtype=np.int8)
    for drug_position, action_column in enumerate(ACTION_COLS):
        encoded = df[action_column].astype(object).map(level_to_index)
        if encoded.isna().any():
            unknown_labels = sorted(map(str, df.loc[encoded.isna(), action_column].unique()))
            raise ValueError(f"{action_column} has labels outside status_levels {levels}: {unknown_labels}")
        action_indices[:, drug_position] = encoded.to_numpy()
    return action_indices


def build_transitions(df: pd.DataFrame, feature_cols: dict, cfg: dict) -> dict[str, np.ndarray]:
    """
    One transition per visit (D19), built vectorised.

    next_state is state shifted by -1 within each patient, with each
    patient's last row zeroed (done = 1). No Python loop over patients.

    Parameters
    ----------
    df : pd.DataFrame
        One split joined with its rewards (load_split).
    feature_cols : dict
        Parsed feature_columns.json ('state_columns', 'action_columns').
    cfg : dict
        Parsed transitions.yaml with cfg['preprocess'].

    Returns
    -------
    dict[str, np.ndarray]
        encounter_id, patient_nbr [N] int64; episode_id [N] int32;
        visit_index [N] int16 (0 for the first visit of each patient);
        state, next_state [N, S] float32; action [N, 8] int8; done [N]
        uint8; tier1 [N] float32; tier1_per_drug [N, 8] float32
        (ACTION_COLS order); tier1_per_rule [N, R] float32 (cfg['rules']
        order); tier1_fires [N] uint8 (D34); tier2_<variant> [N] float32;
        next_link_unreliable [N] uint8, link_loss_weight [N] float32,
        done_cut_at_link [N] uint8 (D22).

    Raises
    ------
    ValueError
        If a state column is missing, has NaN or is non-numeric; an action
        label is outside status_levels; feature_columns.json and
        preprocess.yaml disagree on the action columns; or a configured
        rule, tier2_<variant> or other reward column is missing.
    """
    _validate_inputs(df, feature_cols, cfg)
    df = _sorted(df, cfg)
    patient_column = cfg['preprocess']['split']['group_by']
    n_rows = len(df)

    patient_ids = df[patient_column].to_numpy()
    is_first_visit_row = np.r_[True, patient_ids[1:] != patient_ids[:-1]]
    is_last_visit_row = np.r_[patient_ids[1:] != patient_ids[:-1], True]
    episode_id = np.cumsum(is_first_visit_row) - 1
    visit_index = np.arange(n_rows) - np.flatnonzero(is_first_visit_row)[episode_id]

    state = df[feature_cols['state_columns']].to_numpy(dtype=cfg['dtype_state'])
    next_state = np.zeros_like(state)
    next_state[:-1] = state[1:]
    next_state[is_last_visit_row] = 0.0

    tier1 = df['tier1'].to_numpy(np.float32)
    visit_is_flagged = df[cfg['link_flags']].to_numpy().astype(bool).any(axis=1)
    next_visit_is_flagged = np.zeros(n_rows, dtype=bool)
    next_visit_is_flagged[:-1] = visit_is_flagged[1:]
    next_visit_is_flagged[is_last_visit_row] = False

    data = {
        "encounter_id": df['encounter_id'].to_numpy(np.int64),
        "patient_nbr": df['patient_nbr'].to_numpy(np.int64),
        "episode_id": episode_id.astype(np.int32),
        "visit_index": visit_index.astype(np.int16),
        "state": state,
        "action": _encode_actions(df, cfg['preprocess']['action_space']['status_levels']),
        "next_state": next_state,
        "done": is_last_visit_row.astype(np.uint8),
        "tier1": tier1,
        "tier1_per_drug": df[[f"tier1__{drug}" for drug in _drugs()]].to_numpy(np.float32),
        "tier1_per_rule": df[cfg['rules']].to_numpy(np.float32),
        "tier1_fires": (np.abs(tier1) > cfg['fires_tol']).astype(np.uint8),
        **{f"tier2_{variant}": df[f"tier2_{variant}"].to_numpy(np.float32) for variant in cfg['tier2_variants']},
        "next_link_unreliable": next_visit_is_flagged.astype(np.uint8),
        "link_loss_weight": np.where(next_visit_is_flagged, cfg['unreliable_link_loss_weight'], 1.0).astype(np.float32),
        "done_cut_at_link": (is_last_visit_row | next_visit_is_flagged).astype(np.uint8),
    }
    return data


# ---------------------------------------------------------------- checks

def _check(passed, number: int, message: str) -> None:
    if not passed:
        raise AssertionError(f"check {number}: {message}")


def check_transitions(data: dict[str, np.ndarray], df: pd.DataFrame, cfg: dict) -> None:
    """
    Verify a transition dict against its source split (Spec S6, 2.4, checks 1-11).

    Recomputes every expectation from df (load_split output), not from the
    builder's intermediate arrays.

    Raises
    ------
    AssertionError
        On the first failed check, naming its number.
    """
    df = _sorted(df, cfg)
    patient_column = cfg['preprocess']['split']['group_by']
    action_levels = cfg['preprocess']['action_space']['status_levels']
    done = data['done'].astype(bool)
    episode_ids, visit_index = data['episode_id'], data['visit_index']
    n_rows = len(df)

    # 1. sizes and row alignment
    n_patients = df[patient_column].nunique()
    _check(len(done) == n_rows, 1, f"N = {len(done)}, split has {n_rows} visits")
    _check(int(done.sum()) == n_patients, 1, f"done.sum() = {int(done.sum())}, split has {n_patients} patients")
    _check(np.array_equal(data['encounter_id'], df['encounter_id'].to_numpy()), 1,
           "encounter_id order differs from the sorted split")
    _check(np.array_equal(data['patient_nbr'], df[patient_column].to_numpy()), 1,
           "patient_nbr order differs from the sorted split")

    # 2. visit_index = 0..T-1 per episode, done only at visit_index = T-1
    _check(np.all(np.diff(episode_ids) >= 0) and episode_ids[0] == 0 and np.all(np.diff(episode_ids) <= 1), 2,
           "episode_id is not 0..n_patients-1 in row order")
    patient_ids = df[patient_column].to_numpy()
    _check(pd.Series(episode_ids).groupby(patient_ids).nunique().eq(1).all()
           and pd.Series(patient_ids).groupby(episode_ids).nunique().eq(1).all(), 2,
           "episodes and patients are not one-to-one")
    visits_by_episode = pd.Series(visit_index).groupby(episode_ids)
    _check(np.array_equal(visit_index, visits_by_episode.cumcount().to_numpy()), 2,
           "visit_index is not 0..T-1 within an episode")
    is_last_visit = visit_index == visits_by_episode.transform("size").to_numpy() - 1
    _check(np.array_equal(done, is_last_visit), 2, "done is not 1 exactly at visit_index = T-1")

    # 3. bootstrapped rows point at the next row of the same episode
    bootstrapped_rows = np.flatnonzero(~done)
    _check(np.all(bootstrapped_rows + 1 < n_rows), 3, "a done = 0 row has no next row")
    _check(np.array_equal(data['next_state'][bootstrapped_rows], data['state'][bootstrapped_rows + 1]), 3,
           "next_state[i] != state[i+1] on a done = 0 row")
    _check(np.array_equal(episode_ids[bootstrapped_rows], episode_ids[bootstrapped_rows + 1]), 3,
           "episode_id[i] != episode_id[i+1] on a done = 0 row")

    # 4. terminal next_state is zero
    _check(not data['next_state'][done].any(), 4, "next_state is non-zero on a done = 1 row")

    # 5. action range and exact decoding
    action = data['action']
    _check(action.shape == (n_rows, len(ACTION_COLS)) and action.min() >= 0 and action.max() < len(action_levels),
           5, f"action outside 0..{len(action_levels) - 1} or wrong shape {action.shape}")
    decoded = np.asarray(action_levels, dtype=object)[action]
    _check(np.array_equal(decoded, df[ACTION_COLS].astype(str).to_numpy(dtype=object)), 5,
           "decoded action differs from the action_* labels")

    # 6. Tier-1 sums
    sum_tolerance = cfg['sum_tol']
    tier1 = data['tier1'].astype(np.float64)
    _check(np.allclose(tier1, df['tier1'].to_numpy(np.float64), rtol=0, atol=sum_tolerance), 6,
           "tier1 differs from rewards.csv")
    _check(np.allclose(tier1, data['tier1_per_drug'].sum(axis=1, dtype=np.float64), rtol=0, atol=sum_tolerance),
           6, "tier1 != tier1_per_drug.sum(1)")
    _check(np.allclose(tier1, data['tier1_per_rule'].sum(axis=1, dtype=np.float64), rtol=0, atol=sum_tolerance),
           6, "tier1 != tier1_per_rule.sum(1)")

    # 7. link flag of the next visit
    visit_is_flagged = df[cfg['link_flags']].to_numpy().astype(bool).any(axis=1)
    expected_link_flag = np.zeros(n_rows, dtype=bool)
    expected_link_flag[bootstrapped_rows] = visit_is_flagged[bootstrapped_rows + 1]
    _check(np.array_equal(data['next_link_unreliable'].astype(bool), expected_link_flag), 7,
           "next_link_unreliable differs from the next visit's link flags (or is set on a done = 1 row)")

    # 8. sensitivity fields
    _check(np.all(data['done_cut_at_link'] >= data['done']), 8, "done_cut_at_link < done")
    _check(np.isin(data['link_loss_weight'], [cfg['unreliable_link_loss_weight'], 1.0]).all(), 8,
           f"link_loss_weight outside {{{cfg['unreliable_link_loss_weight']}, 1}}")

    # 9. finite floats
    for key in _float_keys(cfg):
        _check(np.isfinite(data[key]).all(), 9, f"{key} has NaN or inf")

    # 10. Tier-1 stratum
    _check(np.array_equal(data['tier1_fires'].astype(bool), np.abs(data['tier1']) > cfg['fires_tol']), 10,
           "tier1_fires != (|tier1| > fires_tol)")

    # 11. Tier-2 range
    for variant in cfg['tier2_variants']:
        tier2_values = data[f"tier2_{variant}"]
        _check(np.all((tier2_values >= -1) & (tier2_values <= 1)), 11, f"tier2_{variant} outside [-1, 1]")


# ---------------------------------------------------------------- saving and loading

def split_summary(data: dict[str, np.ndarray]) -> dict:
    """Counts recorded per split in transitions_meta.json."""
    done = data['done'].astype(bool)
    return {
        "n": len(done),
        "patients": len(np.unique(data['episode_id'])),
        "terminal": int(done.sum()),
        "bootstrapped": int((~done).sum()),
        "next_link_unreliable": int(data['next_link_unreliable'].sum()),
        "tier1_fires": int(data['tier1_fires'].sum()),
        "tier1_mean": float(data['tier1'].astype(np.float64).mean()),
    }


def save_transitions(data: dict[str, np.ndarray], name: str, cfg: dict) -> Path:
    """Write <output_dir>/<name>.npz (compressed) and return its path."""
    output_dir = project_path(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.npz"
    np.savez_compressed(path, **data)
    return path


def input_paths(cfg: dict) -> list[Path]:
    """
    Every input whose hash is recorded: the split CSVs, rewards.csv, feature_columns.json.

    The paths are as configured (relative to the project root, D39); resolve
    them with project_path before opening.
    """
    return ([_relative_split_path(split_name, cfg) for split_name in cfg['splits']]
            + [_relative_rewards_path(cfg), Path(cfg['feature_columns'])])


def save_meta(summaries: dict[str, dict], feature_cols: dict, rewards_meta: dict, cfg: dict) -> Path:
    """
    Write <output_dir>/transitions_meta.json; call after every <split>.npz is written.

    Records the column and level orders, the reward settings (rewards_meta
    copied verbatim, D35), the per-split counts (split_summary), the
    SHA-256 of every input (input_paths, stored relative to the project
    root, D39) and the SHA-256 of every <split>.npz (D41). load_transitions
    verifies both sets of hashes.
    """
    output_dir = project_path(cfg['output_dir'])
    meta = {
        "spec": "S6 v2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "state_columns": feature_cols['state_columns'],
        "action_columns": ACTION_COLS,
        "action_levels": cfg['preprocess']['action_space']['status_levels'],
        "rules": cfg['rules'],
        "tier2_variants": cfg['tier2_variants'],
        "rewards_meta": rewards_meta,
        "splits": summaries,
        "input_sha256": {str(path): sha256_file(project_path(path)) for path in input_paths(cfg)},
        "transitions_sha256": {split_name: sha256_file(output_dir / f"{split_name}.npz")
                               for split_name in summaries},
    }
    meta_path = output_dir / META_NAME
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta_path


def load_transitions(name: str, cfg: dict) -> dict[str, np.ndarray]:
    """
    Load <output_dir>/<name>.npz, refusing stale transitions (D41).

    Works from any working directory: paths resolve against PROJECT_ROOT (D39).

    Raises
    ------
    FileNotFoundError
        If transitions_meta.json or the .npz is missing.
    ValueError
        If any input hash recorded in the meta no longer matches its file
        (or the file is gone), or <name>.npz no longer matches its recorded
        hash: rebuild with python -m scripts.build_transitions.
    KeyError
        If the meta records no hash for <name>.npz.
    """
    output_dir = project_path(cfg['output_dir'])
    meta = json.loads((output_dir / META_NAME).read_text())
    stale = [path for path, digest in meta['input_sha256'].items()
             if not project_path(path).exists() or sha256_file(project_path(path)) != digest]
    if stale:
        raise ValueError(f"Stale transitions: inputs changed since the build: {stale}. "
                         "Re-run python -m scripts.build_transitions.")

    if name not in meta['transitions_sha256']:
        raise KeyError(f"{META_NAME} records no hash for {name}.npz; "
                       f"recorded: {sorted(meta['transitions_sha256'])}.")
    npz_path = output_dir / f"{name}.npz"
    if sha256_file(npz_path) != meta['transitions_sha256'][name]:
        raise ValueError(f"{name}.npz changed since transitions_meta.json was written: "
                         "rebuild with python -m scripts.build_transitions")

    with np.load(npz_path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}
