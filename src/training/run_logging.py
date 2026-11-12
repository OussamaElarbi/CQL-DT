"""
Config loading, run folders and the runs index (Spec S7 Part 8).

runs/<run_name>/ holds run_config.yaml, train_metrics.csv,
validation_metrics.csv, patient_log_weights_main_epsilon.npz (S7c),
checkpoints/latest.pt, checkpoints/best.pt and run_summary.json. runs/runs_index.csv is rebuilt from every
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

FINAL_STATUSES = ("completed", "diverged", "stopped_no_improvement")
LINK_VARIANTS = ("main", "S2", "S3")
SAMPLERS = ("rule_firing_half", "uniform")
RUN_SETTING_COLUMNS = ["run_name", "experiment", "cql_alpha", "tier1_weight", "discount", "seed", "sampler",
                       "link_variant"]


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
                     device: str, sampler_summary: list[dict], longest_train_stay: int,
                     q_value_bound: float) -> None:
    """
    runs/<run_name>/run_config.yaml (Part 8): settings, train.yaml, input hashes, the sampler's slot
    table, the divergence bound (T9) and the environment.
    """
    record = {
        "run_settings": run_settings,
        "longest_train_stay": int(longest_train_stay),
        "q_value_bound": float(q_value_bound),
        "train_yaml": train_yaml_content(config),
        "sampler_summary": sampler_summary,
        "transitions_hashes": transitions_hashes(config),
        "behaviour_policy_hashes": behaviour_policy_hashes,
        "environment": environment_record(device),
    }
    with open(run_dir / "run_config.yaml", "w") as file:
        yaml.safe_dump(record, file, sort_keys=False)


def check_run_config_matches(run_dir: Path, config: dict, behaviour_policy_hashes: dict,
                             sampler_summary: list[dict]) -> None:
    """Raise ValueError if a resumed run's data, behaviour policy or sampler slot table changed since it started."""
    with open(run_dir / "run_config.yaml") as file:
        record = yaml.safe_load(file)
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


class PatientLogWeightsLog:
    """
    patient_log_weights_main_epsilon.npz (S7c Part 3.2): arrays 'steps' [evaluations] and 'log_weights'
    [evaluations, val patients] float32, the main-epsilon truncated patient log weights of every evaluation in
    sorted patient order. Rewritten after each append so the file is complete at any time.
    """

    FILE_NAME = "patient_log_weights_main_epsilon.npz"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.steps, self.log_weights = self._read()

    def _read(self) -> tuple[list[int], list[np.ndarray]]:
        if not self.path.exists():
            return [], []
        with np.load(self.path) as saved:
            return [int(step) for step in saved['steps']], list(saved['log_weights'].astype(np.float32))

    def _write(self) -> None:
        temporary_path = self.path.with_suffix(".tmp.npz")
        np.savez(temporary_path, steps=np.asarray(self.steps, dtype=np.int64),
                 log_weights=(np.stack(self.log_weights) if self.log_weights
                              else np.zeros((0, 0), dtype=np.float32)).astype(np.float32))
        temporary_path.replace(self.path)

    def append(self, step: int, log_weights: np.ndarray) -> None:
        self.steps.append(int(step))
        self.log_weights.append(np.asarray(log_weights, dtype=np.float32))
        self._write()

    def truncate_after_step(self, last_step: int) -> None:
        """Keep the rows with step <= last_step (the resume point), as truncate_log_after_step does for CSVs."""
        kept = [position for position, step in enumerate(self.steps) if step <= last_step]
        self.steps = [self.steps[position] for position in kept]
        self.log_weights = [self.log_weights[position] for position in kept]
        if self.path.exists():
            self._write()


def read_patient_log_weights(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(steps [E], log_weights [E, P]) of a run; raises FileNotFoundError if the run has none."""
    path = Path(run_dir) / PatientLogWeightsLog.FILE_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: the run was trained without save_patient_log_weights.")
    with np.load(path) as saved:
        return saved['steps'].copy(), saved['log_weights'].astype(np.float64)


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
    per-epsilon dicts flattened as <key>_<epsilon key>). Returns the table.
    """
    runs_dir = project_path(runs_dir)
    rows = [_flatten_summary(json.loads(path.read_text())) for path in sorted(runs_dir.glob("*/run_summary.json"))]
    index = pd.DataFrame(rows)
    if not index.empty:
        leading = [column for column in RUN_SETTING_COLUMNS if column in index.columns]
        index = index[leading + [column for column in index.columns if column not in leading]]
    runs_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(runs_dir / "runs_index.csv", index=False)
    return index


def file_hashes(paths: dict[str, Path]) -> dict[str, str]:
    """{name: sha256} for each existing file."""
    return {name: sha256_file(path) for name, path in paths.items()}
