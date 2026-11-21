"""
Tests for the R5 tree-model check in notebooks/diagnostics.py (Spec R5).

A small synthetic frame (one numeric state column, one one-hot state
variable, two one-hot actions): grouped permutation moves the one-hot
columns of a variable together, the paired bootstrap scores both fits on
the same resamples, and an action made perfectly predictive gets rank 1 and
a positive ΔAUC (the method can detect an action effect when one exists).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))

import diagnostics  # noqa: E402

LEVELS = ["No", "Down", "Steady", "Up"]
N_PATIENTS, VISITS_PER_PATIENT = 300, 2


def synthetic_views(seed: int = 0):
    """
    Train and val frames where the target is 1 exactly when action_insulin is Up.

    Returns the feature-set views (one-hot and category), the targets and
    the patient of each row, per split.
    """
    rng = np.random.default_rng(seed)
    frames, targets, patients = {}, {}, {}
    for split in ("train", "val"):
        n = N_PATIENTS * VISITS_PER_PATIENT
        raw = pd.DataFrame({
            "number_inpatient": rng.normal(size=n),
            "age": rng.choice(["young", "middle", "old"], size=n),
            "action_insulin": rng.choice(LEVELS, size=n),
            "action_metformin": rng.choice(LEVELS, size=n),
        })
        targets[split] = raw["action_insulin"].eq("Up").to_numpy().astype(int)
        patients[split] = np.repeat(np.arange(N_PATIENTS), VISITS_PER_PATIENT)
        frames[split] = raw

    actions = ["action_insulin", "action_metformin"]
    categories = {"age": ["young", "middle", "old"], "action_insulin": LEVELS, "action_metformin": LEVELS}
    category, onehot = {}, {}
    for split, raw in frames.items():
        category[split] = raw.assign(**{column: pd.Categorical(raw[column], categories=levels)
                                        for column, levels in categories.items()})
        parts = [raw[["number_inpatient"]]]
        for column in categories:
            dummies = pd.get_dummies(category[split][column], prefix=column, prefix_sep="__", dtype="int8")
            parts.append(dummies.drop(columns=f"{column}__No") if column in actions else dummies)
        onehot[split] = pd.concat(parts, axis=1)

    onehot_columns = {"number_inpatient": ["number_inpatient"]} | {
        column: [c for c in onehot["train"].columns if c.startswith(f"{column}__")] for column in categories}
    views = {
        "one-hot": diagnostics.FeatureView(onehot["train"], onehot["val"], onehot_columns, actions),
        "category": diagnostics.FeatureView(category["train"], category["val"],
                                            {column: [column] for column in frames["train"].columns}, actions),
    }
    return views, targets, patients


def test_grouped_permutation_moves_onehot_columns_together():
    views, _, _ = synthetic_views()
    view = views["one-hot"]
    features, age_columns = view.val, view.variable_columns["age"]
    order = np.random.default_rng(1).permutation(len(features))

    permuted = diagnostics.permute_columns(features, age_columns, order)

    # every age column of row i now holds the values of row order[i]: one level per row, as before
    np.testing.assert_array_equal(permuted[age_columns].to_numpy(), features[age_columns].to_numpy()[order])
    assert (permuted[age_columns].sum(axis=1) == 1).all()
    assert not np.array_equal(permuted[age_columns].to_numpy(), features[age_columns].to_numpy())
    # the other columns, the index and the dtypes are unchanged
    other_columns = [column for column in features.columns if column not in age_columns]
    pd.testing.assert_frame_equal(permuted[other_columns], features[other_columns])
    assert (permuted.dtypes == features.dtypes).all()
    # the input frame is not modified
    assert features[age_columns].sum(axis=1).eq(1).all()


def test_permute_columns_keeps_category_dtype():
    views, _, _ = synthetic_views()
    features = views["category"].val
    order = np.random.default_rng(1).permutation(len(features))

    permuted = diagnostics.permute_columns(features, ["age"], order)

    assert permuted["age"].dtype == features["age"].dtype
    np.testing.assert_array_equal(permuted["age"].astype(str).to_numpy(),
                                  features["age"].astype(str).to_numpy()[order])


def test_patient_bootstrap_keeps_a_patients_visits_together():
    patients = np.repeat(np.arange(50), 3)
    resamples = diagnostics.patient_bootstrap_rows(patients, n_resamples=5, seed=0)

    assert len(resamples) == 5
    for rows in resamples:
        assert len(rows) == len(patients)                       # 50 draws of 3 visits each
        counts = pd.Series(patients[rows]).value_counts()
        assert (counts % 3 == 0).all()                          # whole patients only
    # same seed, same resamples
    again = diagnostics.patient_bootstrap_rows(patients, n_resamples=5, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(resamples, again))


def test_paired_bootstrap_uses_the_same_resamples_for_both_fits():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(200), 2)
    target = rng.integers(0, 2, size=len(patients))
    predicted_a = rng.random(len(patients)) + 0.3 * target
    predicted_b = predicted_a + 0.1 * rng.random(len(patients))         # a twin fit: nearly the same scores
    resamples = diagnostics.patient_bootstrap_rows(patients, n_resamples=50, seed=0)

    auc_a = diagnostics.bootstrap_auc(target, predicted_a, resamples)
    auc_b = diagnostics.bootstrap_auc(target, predicted_b, resamples)

    # two identical fits differ by exactly 0 on every resample: only possible with shared resamples
    np.testing.assert_array_equal(diagnostics.bootstrap_auc(target, predicted_a, resamples) - auc_a, 0.0)
    # the resample AUCs vary, and the two fits move together across resamples (paired)
    assert auc_a.std() > 0
    assert np.corrcoef(auc_a, auc_b)[0, 1] > 0.8
    # with other resamples for the second fit the differences are no longer those of the paired ones
    unpaired = diagnostics.bootstrap_auc(target, predicted_b,
                                         diagnostics.patient_bootstrap_rows(patients, n_resamples=50, seed=1))
    assert not np.allclose(unpaired - auc_a, auc_b - auc_a)


def test_compare_scores_both_fits_on_the_same_resamples(monkeypatch):
    views, targets, patients = synthetic_views()
    seen = []
    original = diagnostics.bootstrap_auc

    def recording(target, predicted, resamples):
        seen.append(resamples)
        return original(target, predicted, resamples)

    monkeypatch.setattr(diagnostics, "bootstrap_auc", recording)
    diagnostics.compare_state_and_actions({"A": views}, targets["train"], targets["val"], patients["train"],
                                          patients["val"], models=(diagnostics.RANDOM_FOREST,),
                                          n_resamples=20, n_repeats=2)

    assert len(seen) == 2                                       # state-only, state + actions
    assert seen[0] is seen[1]


def check_action_effect_is_detected(model_name: str):
    views, targets, patients = synthetic_views()
    result = diagnostics.compare_state_and_actions({"A": views}, targets["train"], targets["val"],
                                                   patients["train"], patients["val"], models=(model_name,),
                                                   n_resamples=50, n_repeats=5)

    scores = result["scores"].set_index("features")
    with_actions = scores.loc[diagnostics.STATE_AND_ACTIONS]
    assert scores.loc[diagnostics.STATE_ONLY, "val_auc"] < 0.6          # the state carries no signal
    assert with_actions["val_auc"] > 0.95
    assert with_actions["delta_auc"] > 0.3
    assert with_actions["delta_auc_low"] > 0                            # paired interval excludes 0
    assert np.isnan(scores.loc[diagnostics.STATE_ONLY, "delta_auc"])

    importance = result["importance"]
    top = importance[importance["rank"] == 1].iloc[0]
    assert top["variable"] == "action_insulin"
    assert top["kind"] == "action"
    assert top["mean_drop"] > 0.3
    assert sorted(importance["rank"]) == list(range(1, 5))              # 2 state + 2 action variables
    assert result["action_group"].iloc[0]["mean_drop"] > 0.3


def test_predictive_action_gets_rank_1_and_positive_delta_auc_random_forest():
    check_action_effect_is_detected(diagnostics.RANDOM_FOREST)


def test_predictive_action_gets_rank_1_and_positive_delta_auc_lightgbm():
    pytest.importorskip("lightgbm")
    check_action_effect_is_detected(diagnostics.LIGHTGBM)
