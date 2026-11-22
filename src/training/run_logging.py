"""
Config loading, run folders and the runs index (Spec S7 Part 8).

runs/<run_name>/ holds run_config.yaml, train_metrics.csv,
validation_metrics.csv, checkpoints/latest.pt, checkpoints/best.pt and
run_summary.json (S7e: no patient log-weight file). runs/runs_index.csv is rebuilt from every
run_summary.json (rebuild_runs_index), never appended to, so restarted runs
are safe.

Every path is resolved against the project root (D39).
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.transitions import load_config as load_transitions_config
from src.transitions import project_path
from src.transitions.builder import META_NAME, PROJECT_ROOT, sha256_file

FINAL_STATUSES = ("completed", "stopped_non_finite")    # S7f: an older early-stopped run resumes from latest.pt
LINK_VARIANTS = ("main", "S2", "S3")
SAMPLERS = ("rule_firing_half", "uniform")
TIER2_VARIANTS = ("main", "run2", "run3")
DEFAULT_TIER2_VARIANT = "main"                       # run lists, run configs and indexes written before S7d
RETIRED_INDEX_COLUMNS = ("longest_train_stay", "q_value_bound")   # S7f: summaries written before S7f
RUN_SETTING_COLUMNS = ["run_name", "experiment", "cql_alpha", "tier1_weight", "discount", "seed", "sampler",
                       "link_variant", "tier2_variant"]


# ---------------------------------------------------------------- config

def load_train_config(path: str | Path = "configs/train.yaml") -> dict:
    """
    Parsed train.yaml plus the configs it points to, under config['loaded'].

    config['loaded'] has 'transitions' (transitions.yaml, with its
    preprocess.yaml under ['preprocess']), 'reward' (reward.yaml) and
    'preprocess' (the preprocess.yaml named by reward.yaml). Every other key
    is train.yaml as written (train_yaml_content returns it).

    Raises
    ------
    ValueError
        If evaluation.link_variant_weight differs from
        unreliable_link_loss_weight in transitions.yaml (T12, S2), or
        reward.tier2_variant is not a built Tier-2 variant.
    """
    with open(project_path(path)) as file:
        config = yaml.safe_load(file)
    transitions_config = load_transitions_config(config['transitions_config'])
    with open(project_path(config['reward_config'])) as file:
        reward_config = yaml.safe_load(file)
    with open(project_path(reward_config['preprocess_config'])) as file:
        preprocess_config = yaml.safe_load(file)
    config['loaded'] = {"transitions": transitions_config, "reward": reward_config, "preprocess": preprocess_config}

    link_weight_here = float(config['evaluation']['link_variant_weight'])
    link_weight_built = float(transitions_config['unreliable_link_loss_weight'])
    if link_weight_here != link_weight_built:
        raise ValueError(f"evaluation.link_variant_weight = {link_weight_here} in train.yaml, but the transitions "
                         f"were built with unreliable_link_loss_weight = {link_weight_built} (T12).")
    tier2_variant = config['reward']['tier2_variant']
    if tier2_variant not in transitions_config['tier2_variants']:
        raise ValueError(f"reward.tier2_variant {tier2_variant!r} is not in the built variants "
                         f"{transitions_config['tier2_variants']}.")
    return config


def train_yaml_content(config: dict) -> dict:
    """train.yaml as written (config without the 'loaded' sub-configs)."""
    return {key: value for key, value in config.items() if key != 'loaded'}


def transitions_meta(config: dict) -> dict:
    """The current transitions_meta.json."""
    meta_path = project_path(config['loaded']['transitions']['output_dir']) / META_NAME
    return json.loads(meta_path.read_text())


def transitions_hashes(config: dict) -> dict:
    """input_sha256 and transitions_sha256 from the current transitions_meta.json."""
    meta = transitions_meta(config)
    return {"input_sha256": meta['input_sha256'], "transitions_sha256": meta['transitions_sha256']}


def tier2_variant_of(run_settings: dict) -> str:
    """
    The Tier-2 scoring a run trains on (S7d, E6): run_settings['tier2_variant'], or 'main' if the key is
    missing or empty (a run list, run_config.yaml or run_summary.json written before S7d).
    """
    variant = run_settings.get('tier2_variant')
    if variant is None or (isinstance(variant, float) and np.isnan(variant)) or str(variant) == "":
        return DEFAULT_TIER2_VARIANT
    return str(variant)


def with_tier2_variant(table: pd.DataFrame) -> pd.DataFrame:
    """table with a tier2_variant column: added after link_variant if missing, empty cells filled with 'main'."""
    table = table.copy()
    if 'tier2_variant' not in table.columns:
        position = (list(table.columns).index('link_variant') + 1 if 'link_variant' in table.columns
                    else len(table.columns))
        table.insert(position, 'tier2_variant', DEFAULT_TIER2_VARIANT)
    else:
        table['tier2_variant'] = table['tier2_variant'].fillna(DEFAULT_TIER2_VARIANT).astype(str)
    return table


def epsilon_key(epsilon: float) -> str:
    """Column suffix for an epsilon: 0.0131 -> 'eps0.0131'."""
    return f"eps{epsilon:g}"


# ---------------------------------------------------------------- run folder

def run_directory(run_name: str, config: dict) -> Path:
    return project_path(config['runs_dir']) / run_name


def read_run_summary(run_dir: Path) -> dict | None:
    summary_path = run_dir / "run_summary.json"
    return json.loads(summary_path.read_text()) if summary_path.exists() else None


def write_run_summary(run_dir: Path, summary: dict) -> None:
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def _git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def environment_record(device: str) -> dict:
    """git HEAD, whether the working tree is dirty, device and package versions."""
    status = _git("status", "--porcelain")
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "device": device,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
    }


def write_run_config(run_dir: Path, run_settings: dict, config: dict, behaviour_policy_hashes: dict,
                     device: str, sampler_summary: list[dict]) -> None:
    """
    runs/<run_name>/run_config.yaml (Part 8): settings, train.yaml, input hashes, the sampler's slot
    table and the environment.
    """
    record = {
        "run_settings": run_settings,
        "train_yaml": train_yaml_content(config),
        "sampler_summary": sampler_summary,
        "transitions_hashes": transitions_hashes(config),
        "behaviour_policy_hashes": behaviour_policy_hashes,
        "environment": environment_record(device),
    }
    with open(run_dir / "run_config.yaml", "w") as file:
        yaml.safe_dump(record, file, sort_keys=False)


def check_run_config_matches(run_dir: Path, config: dict, behaviour_policy_hashes: dict,
                             sampler_summary: list[dict], run_settings: dict | None = None) -> None:
    """
    Raise ValueError if a resumed run's data, behaviour policy, sampler slot table or (when run_settings is
    given) Tier-2 training variant changed since it started. A run_config.yaml without tier2_variant means
    'main'.
    """
    with open(run_dir / "run_config.yaml") as file:
        record = yaml.safe_load(file)
    if run_settings is not None:
        recorded_variant = tier2_variant_of(record.get('run_settings', {}))
        if recorded_variant != tier2_variant_of(run_settings):
            raise ValueError(f"{run_dir.name}: started with tier2_variant {recorded_variant!r}, now "
                             f"{tier2_variant_of(run_settings)!r}; delete the run folder to restart it.")
    if record['transitions_hashes'] != transitions_hashes(config):
        raise ValueError(f"{run_dir.name}: the transitions changed since this run started; "
                         "delete the run folder to restart it.")
    if record['behaviour_policy_hashes'] != behaviour_policy_hashes:
        raise ValueError(f"{run_dir.name}: the behaviour policy changed since this run started; "
                         "delete the run folder to restart it.")
    if record['sampler_summary'] != sampler_summary:
        raise ValueError(f"{run_dir.name}: the sampler's slot table changed since this run started; "
                         "delete the run folder to restart it.")


# ---------------------------------------------------------------- CSV logs

class CsvLog:
    """Append-only CSV with a fixed header; every row is flushed so the file can be read mid-run."""

    def __init__(self, path: Path, columns: list[str]):
        self.path = path
        self.columns = columns
        is_new = not path.exists() or path.stat().st_size == 0
        self.file = open(path, "a", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=columns)
        if is_new:
            self.writer.writeheader()
            self.file.flush()

    def write(self, row: dict) -> None:
        self.writer.writerow({column: row[column] for column in self.columns})
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def truncate_log_after_step(path: Path, last_step: int) -> None:
    """Keep the header and the rows with step <= last_step (rows written after the resume point)."""
    if not path.exists():
        return
    with open(path, newline="") as file:
        rows = list(csv.reader(file))
    if not rows:
        return
    header, body = rows[0], rows[1:]
    step_position = header.index("step")
    kept = [row for row in body if int(row[step_position]) <= last_step]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(kept)


def convert_train_log(path: Path, every: int) -> bool:
    """
    Rewrite train_metrics.csv at one row per `every` steps (S7f Part 5, F-D6); True if the file changed.

    Each row is a mean over the steps since the previous row (the first:
    since step 0; MetricWindow.log_row), so its weight is step - previous
    step. A row belongs to the bucket ending at the next multiple of
    `every` at or above its step. Every column except step becomes the
    weighted mean of its bucket's rows (sum over the bucket = sum of
    weight x row mean: author's derivation); step becomes the bucket end,
    except for a last incomplete bucket (a run stopped by the NaN guard),
    which keeps its own last step. A file whose rows are already one per
    bucket is left untouched, so a second conversion changes nothing.
    """
    table = pd.read_csv(path)
    if table.empty:
        return False
    table = table.sort_values('step', kind="stable").reset_index(drop=True)
    steps = table['step'].to_numpy(dtype=np.int64)
    weights = np.diff(steps, prepend=0).astype(np.float64)
    buckets = -(-steps // every) * every
    at_bucket_end = (steps == buckets) | (np.arange(len(steps)) == len(steps) - 1)
    if len(np.unique(buckets)) == len(buckets) and at_bucket_end.all():
        return False
    value_columns = [column for column in table.columns if column != 'step']
    rows = []
    for bucket in np.unique(buckets):
        members = buckets == bucket
        bucket_weights = weights[members]
        row = {"step": int(bucket) if steps[members][-1] == bucket else int(steps[members][-1])}
        for column in value_columns:
            values = table.loc[members, column].to_numpy(dtype=np.float64)
            row[column] = float(np.sum(bucket_weights * values) / np.sum(bucket_weights))
        rows.append(row)
    temporary_path = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=list(table.columns)).to_csv(temporary_path, index=False)
    temporary_path.replace(path)
    return True


# ---------------------------------------------------------------- runs index

def _flatten_summary(summary: dict) -> dict:
    row = dict(summary.get('run_settings', {}))
    for key, value in summary.items():
        if key == 'run_settings':
            continue
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                row[f"{key}_{inner_key}"] = inner_value
        else:
            row[key] = value
    return row


def rebuild_runs_index(runs_dir: str | Path) -> pd.DataFrame:
    """
    Scan every runs/<run_name>/run_summary.json and write runs/runs_index.csv.

    One row per run: the run settings, then the summary values (nested
    per-epsilon dicts flattened as <key>_<epsilon key>). A run finished
    before S7d has no tier2_variant in its summary: 'main' is filled in.
    The columns RETIRED_INDEX_COLUMNS of runs finished before S7f are
    dropped (their run_summary.json files are not edited). Returns the table.
    """
    runs_dir = project_path(runs_dir)
    rows = [_flatten_summary(json.loads(path.read_text())) for path in sorted(runs_dir.glob("*/run_summary.json"))]
    index = pd.DataFrame(rows)
    if not index.empty:
        index = with_tier2_variant(index).drop(columns=list(RETIRED_INDEX_COLUMNS), errors="ignore")
        leading = [column for column in RUN_SETTING_COLUMNS if column in index.columns]
        index = index[leading + [column for column in index.columns if column not in leading]]
    runs_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(runs_dir / "runs_index.csv", index=False)
    return index


def read_runs_index(path: str | Path) -> pd.DataFrame:
    """A saved runs_index.csv; an index written before S7d (no tier2_variant column) gets 'main'."""
    return with_tier2_variant(pd.read_csv(project_path(path)))


def file_hashes(paths: dict[str, Path]) -> dict[str, str]:
    """{name: sha256} for each existing file."""
    return {name: sha256_file(path) for name, path in paths.items()}
