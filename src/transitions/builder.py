"""
Offline transition dataset for the factored-CQL run (Spec S6 v2).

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

META_NAME = "transitions_meta.json"
REWARDS_META_NAME = "rewards_meta.json"
RULE_COLUMN = re.compile(r"^R\d{2}$")          # rule totals in rewards.csv (R07, R11, ...)
FLOAT_KEYS_FIXED = ["state", "next_state", "tier1", "tier1_per_drug", "tier1_per_rule", "weight_s2"]


# ---------------------------------------------------------------- helpers

def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path = "configs/transitions.yaml") -> dict:
    """Parsed transitions.yaml with the parsed preprocess.yaml under cfg['preprocess']."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg['preprocess_config']) as f:
        cfg['preprocess'] = yaml.safe_load(f)
    return cfg


def _split_path(split: str, cfg: dict) -> Path:
    return Path(cfg['splits_dir']) / split / f"{split}.csv"


def _rewards_path(cfg: dict) -> Path:
    return Path(cfg['rewards_dir']) / "rewards.csv"


def _drugs() -> list[str]:
    return [col.removeprefix("action_") for col in ACTION_COLS]


def _float_keys(cfg: dict) -> list[str]:
    return FLOAT_KEYS_FIXED + [f"tier2_{v}" for v in cfg['tier2_variants']]


def _sorted(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows in chronological order within each patient: (group_by, encounter_id)."""
    group = cfg['preprocess']['split']['group_by']
    return df.sort_values([group, "encounter_id"], kind="stable", ignore_index=True)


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
    meta_path = Path(cfg['rewards_dir']) / REWARDS_META_NAME
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} is missing: re-run python -m scripts.build_rewards (D35).")
    meta = json.loads(meta_path.read_text())

    actual = sha256_file(rewards_path)
    if meta.get('rewards_sha256') != actual:
        raise ValueError(f"Stale reward build: {meta_path} records sha256 {meta.get('rewards_sha256')}, "
                         f"{rewards_path} has {actual}. Re-run python -m scripts.build_rewards.")

    compliance = meta.get('tier1', {}).get('compliance_reward')
    if compliance is not False:
        raise ValueError(f"S6 uses Option 2 rewards only (D35): {meta_path} records "
                         f"tier1.compliance_reward = {compliance!r}.")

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

    differ = merged['patient_nbr'] != merged['patient_nbr_rewards']
    if differ.any():
        raise ValueError(f"{split}: patient_nbr differs between the split and rewards.csv on "
                         f"{int(differ.sum())} visits (e.g. encounter_id {merged.loc[differ, 'encounter_id'].iloc[0]}).")

    return _sorted(merged.drop(columns="patient_nbr_rewards"), cfg)


# ---------------------------------------------------------------- building

def _validate_inputs(df: pd.DataFrame, feature_cols: dict, cfg: dict) -> None:
    """Raise ValueError on any input problem listed in build_transitions."""
    pcfg = cfg['preprocess']
    configured = list(pcfg['action_space']['sub_actions'])
    if not (feature_cols['action_columns'] == configured == ACTION_COLS):
        raise ValueError(f"Action columns disagree: feature_columns.json {feature_cols['action_columns']}, "
                         f"preprocess.yaml {configured}, ACTION_COLS {ACTION_COLS}.")

    state_cols = feature_cols['state_columns']
    missing = [c for c in state_cols if c not in df.columns]
    if missing:
        raise ValueError(f"State columns missing from the split: {missing}")
    non_numeric = [c for c in state_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric state columns: {non_numeric}")
    with_nan = [c for c in state_cols if df[c].isna().any()]
    if with_nan:
        raise ValueError(f"State columns with NaN: {with_nan}")

    rule_cols = sorted(c for c in df.columns if RULE_COLUMN.match(c))
    if sorted(cfg['rules']) != rule_cols:
        raise ValueError(f"Configured rules {cfg['rules']} do not match the rule columns in "
                         f"rewards.csv {rule_cols}.")

    required = (ACTION_COLS + cfg['link_flags'] + ["tier1"] + [f"tier1__{d}" for d in _drugs()]
                + [f"tier2_{v}" for v in cfg['tier2_variants']])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the split or rewards.csv: {missing}")


def _encode_actions(df: pd.DataFrame, levels: list[str]) -> np.ndarray:
    """[N, 8] int8 level indices (D20); raises ValueError on a label outside levels."""
    index = {level: i for i, level in enumerate(levels)}
    codes = np.empty((len(df), len(ACTION_COLS)), dtype=np.int8)
    for j, col in enumerate(ACTION_COLS):
        c = df[col].astype(object).map(index)
        if c.isna().any():
            bad = sorted(map(str, df.loc[c.isna(), col].unique()))
            raise ValueError(f"{col} has labels outside status_levels {levels}: {bad}")
        codes[:, j] = c.to_numpy()
    return codes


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
        encounter_id, patient_nbr [N] int64; episode_id [N] int32; t [N]
        int16; state, next_state [N, S] float32; action [N, 8] int8;
        done [N] uint8; tier1 [N] float32; tier1_per_drug [N, 8] float32
        (ACTION_COLS order); tier1_per_rule [N, R] float32 (cfg['rules']
        order); tier1_fires [N] uint8 (D34); tier2_<variant> [N] float32;
        link_flag_next [N] uint8, weight_s2 [N] float32, done_s3 [N]
        uint8 (D22).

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
    group = cfg['preprocess']['split']['group_by']
    n = len(df)

    patient = df[group].to_numpy()
    starts = np.r_[True, patient[1:] != patient[:-1]]          # first visit of each patient
    done = np.r_[patient[1:] != patient[:-1], True]            # last visit of each patient
    episode_id = np.cumsum(starts) - 1
    t = np.arange(n) - np.flatnonzero(starts)[episode_id]

    state = df[feature_cols['state_columns']].to_numpy(dtype=cfg['dtype_state'])
    next_state = np.zeros_like(state)
    next_state[:-1] = state[1:]
    next_state[done] = 0.0

    tier1 = df['tier1'].to_numpy(np.float32)
    flagged = df[cfg['link_flags']].to_numpy().astype(bool).any(axis=1)
    link_next = np.zeros(n, dtype=bool)
    link_next[:-1] = flagged[1:]
    link_next[done] = False

    data = {
        "encounter_id": df['encounter_id'].to_numpy(np.int64),
        "patient_nbr": df['patient_nbr'].to_numpy(np.int64),
        "episode_id": episode_id.astype(np.int32),
        "t": t.astype(np.int16),
        "state": state,
        "action": _encode_actions(df, cfg['preprocess']['action_space']['status_levels']),
        "next_state": next_state,
        "done": done.astype(np.uint8),
        "tier1": tier1,
        "tier1_per_drug": df[[f"tier1__{d}" for d in _drugs()]].to_numpy(np.float32),
        "tier1_per_rule": df[cfg['rules']].to_numpy(np.float32),
        "tier1_fires": (np.abs(tier1) > cfg['fires_tol']).astype(np.uint8),
        **{f"tier2_{v}": df[f"tier2_{v}"].to_numpy(np.float32) for v in cfg['tier2_variants']},
        "link_flag_next": link_next.astype(np.uint8),
        "weight_s2": np.where(link_next, cfg['s2_weight'], 1.0).astype(np.float32),
        "done_s3": (done | link_next).astype(np.uint8),
    }
    return data


# ---------------------------------------------------------------- checks

def _check(ok, number: int, message: str) -> None:
    if not ok:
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
    group = cfg['preprocess']['split']['group_by']
    levels = cfg['preprocess']['action_space']['status_levels']
    done = data['done'].astype(bool)
    ep, t = data['episode_id'], data['t']
    n = len(df)

    # 1. sizes and row alignment
    _check(len(done) == n, 1, f"N = {len(done)}, split has {n} visits")
    _check(int(done.sum()) == df[group].nunique(), 1,
           f"done.sum() = {int(done.sum())}, split has {df[group].nunique()} patients")
    _check(np.array_equal(data['encounter_id'], df['encounter_id'].to_numpy()), 1,
           "encounter_id order differs from the sorted split")
    _check(np.array_equal(data['patient_nbr'], df[group].to_numpy()), 1,
           "patient_nbr order differs from the sorted split")

    # 2. t = 0..T-1 per episode, done only at t = T-1
    _check(np.all(np.diff(ep) >= 0) and ep[0] == 0 and np.all(np.diff(ep) <= 1), 2,
           "episode_id is not 0..n_patients-1 in row order")
    patient = df[group].to_numpy()
    _check(pd.Series(ep).groupby(patient).nunique().eq(1).all()
           and pd.Series(patient).groupby(ep).nunique().eq(1).all(), 2,
           "episodes and patients are not one-to-one")
    by_ep = pd.Series(t).groupby(ep)
    _check(np.array_equal(t, by_ep.cumcount().to_numpy()), 2, "t is not 0..T-1 within an episode")
    last = (t == by_ep.transform("size").to_numpy() - 1)
    _check(np.array_equal(done, last), 2, "done is not 1 exactly at t = T-1")

    # 3. bootstrapped rows point at the next row of the same episode
    idx = np.flatnonzero(~done)
    _check(np.all(idx + 1 < n), 3, "a done = 0 row has no next row")
    _check(np.array_equal(data['next_state'][idx], data['state'][idx + 1]), 3,
           "next_state[i] != state[i+1] on a done = 0 row")
    _check(np.array_equal(ep[idx], ep[idx + 1]), 3, "episode_id[i] != episode_id[i+1] on a done = 0 row")

    # 4. terminal next_state is zero
    _check(not data['next_state'][done].any(), 4, "next_state is non-zero on a done = 1 row")

    # 5. action range and exact decoding
    action = data['action']
    _check(action.shape == (n, len(ACTION_COLS)) and action.min() >= 0 and action.max() < len(levels), 5,
           f"action outside 0..{len(levels) - 1} or wrong shape {action.shape}")
    decoded = np.asarray(levels, dtype=object)[action]
    _check(np.array_equal(decoded, df[ACTION_COLS].astype(str).to_numpy(dtype=object)), 5,
           "decoded action differs from the action_* labels")

    # 6. Tier-1 sums
    tol = cfg['sum_tol']
    tier1 = data['tier1'].astype(np.float64)
    _check(np.allclose(tier1, df['tier1'].to_numpy(np.float64), rtol=0, atol=tol), 6,
           "tier1 differs from rewards.csv")
    _check(np.allclose(tier1, data['tier1_per_drug'].sum(axis=1, dtype=np.float64), rtol=0, atol=tol), 6,
           "tier1 != tier1_per_drug.sum(1)")
    _check(np.allclose(tier1, data['tier1_per_rule'].sum(axis=1, dtype=np.float64), rtol=0, atol=tol), 6,
           "tier1 != tier1_per_rule.sum(1)")

    # 7. link flag of the next visit
    flagged = df[cfg['link_flags']].to_numpy().astype(bool).any(axis=1)
    expected = np.zeros(n, dtype=bool)
    expected[idx] = flagged[idx + 1]
    _check(np.array_equal(data['link_flag_next'].astype(bool), expected), 7,
           "link_flag_next differs from the next visit's link flags (or is set on a done = 1 row)")

    # 8. sensitivity fields
    _check(np.all(data['done_s3'] >= data['done']), 8, "done_s3 < done")
    _check(np.isin(data['weight_s2'], [cfg['s2_weight'], 1.0]).all(), 8,
           f"weight_s2 outside {{{cfg['s2_weight']}, 1}}")

    # 9. finite floats
    for key in _float_keys(cfg):
        _check(np.isfinite(data[key]).all(), 9, f"{key} has NaN or inf")

    # 10. Tier-1 stratum
    _check(np.array_equal(data['tier1_fires'].astype(bool), np.abs(data['tier1']) > cfg['fires_tol']), 10,
           "tier1_fires != (|tier1| > fires_tol)")

    # 11. Tier-2 range
    for v in cfg['tier2_variants']:
        x = data[f"tier2_{v}"]
        _check(np.all((x >= -1) & (x <= 1)), 11, f"tier2_{v} outside [-1, 1]")


# ---------------------------------------------------------------- saving and loading

def split_summary(data: dict[str, np.ndarray]) -> dict:
    """Counts recorded per split in transitions_meta.json."""
    done = data['done'].astype(bool)
    return {
        "n": len(done),
        "patients": len(np.unique(data['episode_id'])),
        "terminal": int(done.sum()),
        "bootstrapped": int((~done).sum()),
        "link_flag_next": int(data['link_flag_next'].sum()),
        "tier1_fires": int(data['tier1_fires'].sum()),
        "tier1_mean": float(data['tier1'].astype(np.float64).mean()),
    }


def save_transitions(data: dict[str, np.ndarray], name: str, cfg: dict) -> Path:
    """Write <output_dir>/<name>.npz (compressed) and return its path."""
    out_dir = Path(cfg['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.npz"
    np.savez_compressed(path, **data)
    return path


def input_paths(cfg: dict) -> list[Path]:
    """Every input whose hash is recorded: the split CSVs, rewards.csv, feature_columns.json."""
    return ([_split_path(s, cfg) for s in cfg['splits']]
            + [_rewards_path(cfg), Path(cfg['feature_columns'])])


def save_meta(summaries: dict[str, dict], feature_cols: dict, rewards_meta: dict, cfg: dict) -> Path:
    """
    Write <output_dir>/transitions_meta.json; call after every <split>.npz is written.

    Records the column and level orders, the reward settings (rewards_meta
    copied verbatim, D35), the per-split counts (split_summary) and the
    SHA-256 of every input (input_paths), which load_transitions verifies.
    """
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
        "input_sha256": {str(p): sha256_file(p) for p in input_paths(cfg)},
    }
    path = Path(cfg['output_dir']) / META_NAME
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def load_transitions(name: str, cfg: dict) -> dict[str, np.ndarray]:
    """
    Load <output_dir>/<name>.npz, refusing stale transitions.

    Raises
    ------
    FileNotFoundError
        If transitions_meta.json or the .npz is missing.
    ValueError
        If any input hash recorded in the meta no longer matches the file
        (or the file is gone): rebuild with python -m scripts.build_transitions.
    """
    out_dir = Path(cfg['output_dir'])
    meta = json.loads((out_dir / META_NAME).read_text())
    stale = [p for p, digest in meta['input_sha256'].items()
             if not Path(p).exists() or sha256_file(p) != digest]
    if stale:
        raise ValueError(f"Stale transitions: inputs changed since the build: {stale}. "
                         "Re-run python -m scripts.build_transitions.")
    with np.load(out_dir / f"{name}.npz", allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}
