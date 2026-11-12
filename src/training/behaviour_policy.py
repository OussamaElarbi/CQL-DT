"""
k-nearest-neighbours behaviour policy for weighted importance sampling (Spec S7a Part 3; V4 revised).

pi_beta(level | state) of each drug is the share of the k nearest visits
(by state) whose doctor gave that level. The neighbour count k and the
distance are chosen by 5-fold cross-validation on train, grouped by
patient, with the lowest total Brier score.

Two estimates are saved for val and for test:

- main: the split's own visits are both the reference and the query
  (own_split_probabilities). Every visit is among its own neighbours, so
  pi_beta(doctor's level) >= 1 / k and no weight is ever infinite.
- sensitivity (train_laplace): the train visits are the reference and the
  Laplace estimate (count + 1) / (k + 4) keeps every level above zero
  (train_neighbour_probabilities).

Outputs, in <behaviour_policy_dir>/ (Part 3.2):
- behaviour_policy_meta.json: method, chosen k and distance, the
  cross-validation table, val metrics of both estimates, the transitions
  hashes, settings and created time;
- validation_behaviour_probabilities.npy, test_behaviour_probabilities.npy:
  main pi_beta, [N, 8, 4] float32 in the .npz row order;
- validation_behaviour_probabilities_train_laplace.npy,
  test_behaviour_probabilities_train_laplace.npy: the sensitivity pi_beta.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from src.action_space import ACTION_COLS
from src.training.run_logging import file_hashes, transitions_hashes, transitions_meta
from src.transitions import project_path

DRUGS = [action_column.removeprefix("action_") for action_column in ACTION_COLS]
META_NAME = "behaviour_policy_meta.json"
VARIANTS = ("main", "train_laplace")
SPLIT_FILE_STEMS = {"val": "validation_behaviour_probabilities", "test": "test_behaviour_probabilities"}


def probability_file_name(split_name: str, variant: str = "main") -> str:
    """File name of a split's saved probabilities: 'main' or 'train_laplace' (Part 3.2)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown behaviour-policy variant {variant!r}: expected one of {VARIANTS}.")
    if split_name not in SPLIT_FILE_STEMS:
        raise ValueError(f"No behaviour probabilities are saved for the {split_name!r} split (val and test only).")
    suffix = "" if variant == "main" else f"_{variant}"
    return f"{SPLIT_FILE_STEMS[split_name]}{suffix}.npy"


def behaviour_policy_directory(config: dict) -> Path:
    return project_path(config['behaviour_policy_dir'])


def behaviour_policy_hashes(config: dict) -> dict:
    """SHA-256 of behaviour_policy_meta.json and the main val probabilities (recorded in run_config.yaml)."""
    directory = behaviour_policy_directory(config)
    main_val_name = probability_file_name("val", "main")
    return file_hashes({META_NAME: directory / META_NAME, main_val_name: directory / main_val_name})


# ---------------------------------------------------------------- neighbours and level shares

def neighbour_indices(reference_states: np.ndarray, query_states: np.ndarray, neighbour_count: int, distance: str,
                      chunk_size: int) -> np.ndarray:
    """
    Row numbers (into reference_states) of the neighbour_count nearest references of every query.

    Returns an int array [queries, neighbour_count], nearest first. The
    queries are passed explicitly, so a query that is also a reference row
    finds itself at distance 0. The search runs in chunks of chunk_size
    query rows to limit memory. A caller that needs several k values
    queries once with the largest k and takes the first k columns.
    """
    reference_states = np.asarray(reference_states, dtype=np.float32)
    query_states = np.asarray(query_states, dtype=np.float32)
    if neighbour_count > len(reference_states):
        raise ValueError(f"neighbour_count {neighbour_count} exceeds the {len(reference_states)} reference rows.")
    searcher = NearestNeighbors(n_neighbors=neighbour_count, metric=distance).fit(reference_states)
    chunks = [searcher.kneighbors(query_states[start:start + chunk_size], return_distance=False)
              for start in range(0, len(query_states), chunk_size)]
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, neighbour_count), dtype=np.int64)


def level_shares(neighbour_rows: np.ndarray, reference_levels: np.ndarray, number_of_levels: int,
                 pseudo_count: float) -> np.ndarray:
    """
    Share of each level among a query's neighbours, per drug: [queries, 8, number_of_levels] float64.

    share = (neighbours at the level + pseudo_count) / (k + number_of_levels
    * pseudo_count). pseudo_count = 0 gives the plain kNN shares;
    pseudo_count = 1 gives the Laplace estimate: Provost & Domingos (2003,
    p. 201): "the Laplace estimate calculates the estimated probability as
    (k+1)/(N+C)", with N = k neighbours and C = 4 levels.
    """
    neighbour_rows = np.asarray(neighbour_rows)
    neighbour_levels = np.asarray(reference_levels)[neighbour_rows]          # [queries, k, 8]
    neighbour_count = neighbour_rows.shape[1]
    counts = np.stack([(neighbour_levels == level).sum(axis=1) for level in range(number_of_levels)], axis=2)
    return (counts + pseudo_count) / (neighbour_count + number_of_levels * pseudo_count)


def own_split_probabilities(states: np.ndarray, doctor_levels: np.ndarray, neighbour_count: int, distance: str,
                            chunk_size: int, number_of_levels: int = 4) -> np.ndarray:
    """
    Main pi_beta of one split: the split's own visits are the reference and the query.

    Each visit must be among its own neighbours. If identical states push a
    visit's own row out of its k neighbours, the farthest neighbour is
    replaced by the visit's own row. So pi_beta(doctor's level) >= 1 / k for
    every visit and is never 0. Hanna et al. (2021, p. 1300): "it is
    important to use the same set of data both to estimate the behavior
    policy and to compute the regression importance sampling estimate".
    """
    neighbours = neighbour_indices(states, states, neighbour_count, distance, chunk_size)
    own_rows = np.arange(len(neighbours))
    has_own_row = (neighbours == own_rows[:, None]).any(axis=1)
    neighbours[~has_own_row, -1] = own_rows[~has_own_row]
    return level_shares(neighbours, doctor_levels, number_of_levels, pseudo_count=0)


def train_neighbour_probabilities(train_states: np.ndarray, train_levels: np.ndarray, query_states: np.ndarray,
                                  neighbour_count: int, distance: str, pseudo_count: float, chunk_size: int,
                                  number_of_levels: int = 4) -> np.ndarray:
    """Sensitivity pi_beta: train visits as the reference, Laplace estimate (pseudo_count = 1) for the queries."""
    neighbours = neighbour_indices(train_states, query_states, neighbour_count, distance, chunk_size)
    return level_shares(neighbours, train_levels, number_of_levels, pseudo_count)


# ---------------------------------------------------------------- scores

def _one_hot_levels(doctor_levels: np.ndarray, number_of_levels: int) -> np.ndarray:
    return np.eye(number_of_levels)[np.asarray(doctor_levels, dtype=np.int64)]


def multiclass_brier_score(probabilities: np.ndarray, doctor_levels: np.ndarray) -> np.ndarray:
    """
    Brier score per drug [8]: the mean over visits of the sum over levels of (p_level - 1[level = doctor's])^2.

    Selection uses the sum over the 8 drugs. Brier score as used for
    behaviour-policy selection by Nambiar et al. (2023, App. B.1): "We
    selected the best model using the Brier score loss [3] on the
    validation set" ([3] = Brier 1950).
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    squared_errors = np.square(probabilities - _one_hot_levels(doctor_levels, probabilities.shape[2]))
    return squared_errors.sum(axis=2).mean(axis=0)


def cross_entropy_per_drug(probabilities: np.ndarray, doctor_levels: np.ndarray) -> np.ndarray:
    """Log loss per drug [8]: the mean over visits of -log p(doctor's level)."""
    doctor_index = np.asarray(doctor_levels, dtype=np.int64)[:, :, None]
    probability_of_doctor_level = np.take_along_axis(np.asarray(probabilities, dtype=np.float64), doctor_index,
                                                     axis=2)[:, :, 0]
    return -np.log(probability_of_doctor_level).mean(axis=0)


def accuracy_per_drug(probabilities: np.ndarray, doctor_levels: np.ndarray) -> np.ndarray:
    """Accuracy per drug [8], in % of visits: the most likely level (ties to the lower index) equals the doctor's."""
    predicted = np.asarray(probabilities).argmax(axis=2)
    return (predicted == np.asarray(doctor_levels)).mean(axis=0) * 100


def expected_calibration_error(probabilities: np.ndarray, true_levels: np.ndarray, number_of_bins: int) -> float:
    """
    Expected calibration error of one drug's predictions, with equal-width confidence bins.

    probabilities [N, L], true_levels [N]. Confidence = the largest
    probability; ECE = sum over bins of (bin share) * |accuracy - mean
    confidence| in that bin.
    """
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == true_levels
    bin_edges = np.linspace(0.0, 1.0, number_of_bins + 1)
    bin_of_row = np.clip(np.digitize(confidence, bin_edges[1:-1], right=True), 0, number_of_bins - 1)
    calibration_error = 0.0
    for bin_number in range(number_of_bins):
        in_bin = bin_of_row == bin_number
        if in_bin.any():
            calibration_error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(calibration_error)


# ---------------------------------------------------------------- cross-validation

def grouped_folds(patient_ids: np.ndarray, number_of_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(reference rows, held-out rows) per fold; every visit of a patient is in one fold (GroupKFold)."""
    patient_ids = np.asarray(patient_ids)
    placeholder_states = np.zeros((len(patient_ids), 1))
    return list(GroupKFold(n_splits=number_of_folds).split(placeholder_states, groups=patient_ids))


def choose_neighbour_setting(table: list[dict]) -> dict:
    """The row with the lowest mean total Brier score; ties go to the smaller k, then to euclidean."""
    distance_order = {"euclidean": 0, "manhattan": 1}
    return min(table, key=lambda row: (row['brier_mean'], row['neighbour_count'],
                                       distance_order.get(row['distance'], 2), row['distance']))


def select_neighbour_settings(train_data: dict, config: dict) -> dict:
    """
    Choose k and the distance by grouped cross-validation on train (Part 3.1).

    For each fold and distance, the held-out visits are queried once against
    the other folds with the largest k; for each k the first k columns
    give the plain shares (Brier score, the selection score; accuracy) and
    the Laplace shares (log loss, reported only).

    Returns
    -------
    dict
        'table': one row per (k, distance) with brier_mean, brier_sd (sample
        sd over the folds), log_loss_mean, accuracy_mean (% of held-out
        visits, mean over the 8 drugs), brier_per_drug (mean over folds);
        'chosen': the chosen row; 'seconds'.
    """
    settings = config['behaviour_policy']
    number_of_levels = config['network']['number_of_levels']
    neighbour_counts = sorted(int(count) for count in settings['neighbour_counts'])
    largest_count = neighbour_counts[-1]
    states = train_data['state']
    doctor_levels = train_data['action'].astype(np.int64)
    folds = grouped_folds(train_data['patient_nbr'], settings['cross_validation_folds'])

    start = time.perf_counter()
    scores: dict[tuple[int, str], dict[str, list]] = {
        (count, distance): {"brier": [], "brier_per_drug": [], "log_loss": [], "accuracy": []}
        for count in neighbour_counts for distance in settings['distances']}
    for fold_number, (reference_rows, held_out_rows) in enumerate(folds, start=1):
        for distance in settings['distances']:
            neighbours = neighbour_indices(states[reference_rows], states[held_out_rows], largest_count, distance,
                                           settings['query_chunk_size'])
            reference_levels, held_out_levels = doctor_levels[reference_rows], doctor_levels[held_out_rows]
            for count in neighbour_counts:
                plain_shares = level_shares(neighbours[:, :count], reference_levels, number_of_levels, 0)
                laplace_shares = level_shares(neighbours[:, :count], reference_levels, number_of_levels, 1)
                brier_per_drug = multiclass_brier_score(plain_shares, held_out_levels)
                fold_scores = scores[(count, distance)]
                fold_scores['brier'].append(float(brier_per_drug.sum()))
                fold_scores['brier_per_drug'].append(brier_per_drug)
                fold_scores['log_loss'].append(float(cross_entropy_per_drug(laplace_shares, held_out_levels).sum()))
                fold_scores['accuracy'].append(float(accuracy_per_drug(plain_shares, held_out_levels).mean()))
            print(f"fold {fold_number}/{len(folds)}, {distance}: {len(held_out_rows)} held-out visits, "
                  f"{time.perf_counter() - start:.0f} s so far")

    table = []
    for (count, distance), fold_scores in scores.items():
        brier_values = np.array(fold_scores['brier'])
        table.append({
            "neighbour_count": count,
            "distance": distance,
            "brier_mean": float(brier_values.mean()),
            "brier_sd": float(brier_values.std(ddof=1)) if len(brier_values) > 1 else 0.0,
            "log_loss_mean": float(np.mean(fold_scores['log_loss'])),
            "accuracy_mean": float(np.mean(fold_scores['accuracy'])),
            "brier_per_drug": {drug: float(value) for drug, value in
                               zip(DRUGS, np.mean(fold_scores['brier_per_drug'], axis=0))},
        })
    return {"table": table, "chosen": choose_neighbour_setting(table), "seconds": time.perf_counter() - start}


# ---------------------------------------------------------------- building and metrics

def validation_metrics(probabilities: np.ndarray, validation_levels: np.ndarray, train_levels: np.ndarray,
                       level_names: list[str], calibration_bins: int) -> dict:
    """
    Per-drug val metrics of one pi_beta estimate (Part 3.1 step 4).

    Per drug: accuracy and the most-common-train-level baseline (% of val
    visits), the per-level breakdown (correct / visits at that doctor's
    level, %), cross-entropy, Brier score, expected calibration error, and
    the smallest pi_beta of the doctor's level. 'minimum_probability_of_doctor_level'
    at the top is the smallest over every visit and drug.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    validation_levels = np.asarray(validation_levels, dtype=np.int64)
    train_levels = np.asarray(train_levels, dtype=np.int64)
    number_of_levels = probabilities.shape[2]
    brier = multiclass_brier_score(probabilities, validation_levels)
    cross_entropy = cross_entropy_per_drug(probabilities, validation_levels)
    accuracy = accuracy_per_drug(probabilities, validation_levels)
    probability_of_doctor_level = np.take_along_axis(probabilities, validation_levels[:, :, None], axis=2)[:, :, 0]
    per_drug = {}
    for position, drug in enumerate(DRUGS):
        drug_probabilities = probabilities[:, position, :]
        true_levels = validation_levels[:, position]
        predicted_levels = drug_probabilities.argmax(axis=1)
        most_common_train_level = int(np.bincount(train_levels[:, position], minlength=number_of_levels).argmax())
        per_level = {}
        for level_number, level_name in enumerate(level_names):
            at_level = true_levels == level_number
            per_level[level_name] = {
                "visits": int(at_level.sum()),
                "correct_percent": (float((predicted_levels[at_level] == level_number).mean() * 100)
                                    if at_level.any() else None),
            }
        per_drug[drug] = {
            "accuracy": float(accuracy[position]),
            "most_common_train_level": level_names[most_common_train_level],
            "most_common_level_accuracy": float((true_levels == most_common_train_level).mean() * 100),
            "per_level": per_level,
            "cross_entropy": float(cross_entropy[position]),
            "brier": float(brier[position]),
            "expected_calibration_error": expected_calibration_error(drug_probabilities, true_levels,
                                                                     calibration_bins),
            "minimum_probability_of_doctor_level": float(probability_of_doctor_level[:, position].min()),
        }
    return {
        "per_drug": per_drug,
        "brier_total": float(brier.sum()),
        "cross_entropy_total": float(cross_entropy.sum()),
        "minimum_probability_of_doctor_level": float(probability_of_doctor_level.min()),
        "accuracy_unit": "% of val visits; per_level correct_percent = % of the visits at that doctor's level",
    }


def build_behaviour_policy(train_data: dict, validation_data: dict, test_data: dict, config: dict) -> dict:
    """
    Select k and the distance, then estimate the main and sensitivity pi_beta of val and test (Part 3.1).

    Returns
    -------
    dict
        'probabilities': {variant: {split: [N, 8, 4] float32}} for the
        variants 'main' and 'train_laplace' and the splits 'val' and
        'test'; 'meta': the behaviour_policy_meta.json content without the
        transitions hashes.
    """
    settings = config['behaviour_policy']
    number_of_levels = config['network']['number_of_levels']
    level_names = config['loaded']['transitions']['preprocess']['action_space']['status_levels']
    if settings.get('method', 'knn') != "knn":
        raise ValueError(f"behaviour_policy.method {settings['method']!r} is not supported: expected 'knn'.")

    selection = select_neighbour_settings(train_data, config)
    chosen = selection['chosen']
    neighbour_count, distance = chosen['neighbour_count'], chosen['distance']
    chunk_size, pseudo_count = settings['query_chunk_size'], settings['sensitivity_pseudo_count']
    print(f"chosen: k = {neighbour_count}, {distance} (mean total Brier {chosen['brier_mean']:.4f}); "
          f"cross-validation took {selection['seconds']:.0f} s")

    train_levels = train_data['action'].astype(np.int64)
    probabilities: dict[str, dict[str, np.ndarray]] = {"main": {}, "train_laplace": {}}
    for split_name, split_data in (("val", validation_data), ("test", test_data)):
        split_levels = split_data['action'].astype(np.int64)
        probabilities['main'][split_name] = own_split_probabilities(
            split_data['state'], split_levels, neighbour_count, distance, chunk_size, number_of_levels
        ).astype(np.float32)
        probabilities['train_laplace'][split_name] = train_neighbour_probabilities(
            train_data['state'], train_levels, split_data['state'], neighbour_count, distance, pseudo_count,
            chunk_size, number_of_levels).astype(np.float32)

    validation_levels = validation_data['action'].astype(np.int64)
    meta = {
        "spec": "S7a",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "knn",
        "chosen_neighbour_count": neighbour_count,
        "chosen_distance": distance,
        "selection_score": "lowest mean total Brier score over the grouped cross-validation folds",
        "cross_validation_seconds": selection['seconds'],
        "cross_validation_table": selection['table'],
        "validation_metrics": {
            variant: validation_metrics(probabilities[variant]['val'], validation_levels, train_levels, level_names,
                                        settings['calibration_bins'])
            for variant in VARIANTS},
        "validation_metrics_note": ("The val metrics of the main estimate include each visit's own vote among its "
                                    "neighbours, so they are optimistic; settings are compared on the "
                                    "cross-validation table."),
        "variants": {"main": "own-split neighbours, plain shares (pi_beta(doctor's level) >= 1 / k)",
                     "train_laplace": f"train neighbours, Laplace estimate (count + {pseudo_count}) / "
                                      f"(k + {number_of_levels} * {pseudo_count})"},
        "settings": settings,
        "number_of_levels": number_of_levels,
    }
    return {"probabilities": probabilities, "meta": meta}


def save_behaviour_policy(result: dict, config: dict) -> Path:
    """Write the meta (with the current transitions hashes) and the four probability files."""
    directory = behaviour_policy_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    for variant, by_split in result['probabilities'].items():
        for split_name, probabilities in by_split.items():
            np.save(directory / probability_file_name(split_name, variant), probabilities.astype(np.float32))
    meta = {**result['meta'], **transitions_hashes(config)}
    (directory / META_NAME).write_text(json.dumps(meta, indent=2) + "\n")
    return directory


def load_behaviour_probabilities(split_name: str, config: dict, variant: str = "main") -> np.ndarray:
    """
    The saved behaviour probabilities of a split, [N, 8, 4] float32 in the .npz row order.

    variant is 'main' (own-split kNN) or 'train_laplace' (the sensitivity estimate).

    Raises
    ------
    FileNotFoundError
        If the meta or the probabilities file is missing (run
        python -m scripts.train_behaviour_policy).
    ValueError
        If the transitions hashes recorded in behaviour_policy_meta.json
        differ from the current transitions_meta.json, or the array has the
        wrong number of rows.
    """
    directory = behaviour_policy_directory(config)
    meta_path = directory / META_NAME
    probability_path = directory / probability_file_name(split_name, variant)
    for path in (meta_path, probability_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python -m scripts.train_behaviour_policy first.")
    meta = json.loads(meta_path.read_text())
    current = transitions_hashes(config)
    for key, current_hashes in current.items():
        if meta.get(key) != current_hashes:
            raise ValueError(f"The behaviour policy was built on other transitions ({key} differs): "
                             "re-run python -m scripts.train_behaviour_policy.")
    probabilities = np.load(probability_path)
    expected_rows = transitions_meta(config)['splits'][split_name]['n']
    if probabilities.shape[0] != expected_rows:
        raise ValueError(f"{probability_path} has {probabilities.shape[0]} rows, the {split_name} split "
                         f"{expected_rows}.")
    return probabilities
