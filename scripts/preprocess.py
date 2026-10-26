"""
Preprocessing entry point: runs every preprocessing phase on the raw
diabetic readmission CSV and writes the train, val and test splits to
data/processed/{train,val,test}/.

Config is loaded from configs/preprocess.yaml.
"""

import json
from pathlib import Path

import pandas as pd

import src.preprocessing.filtering as filtering
import src.preprocessing.feature_engineering as feature_engineering
import src.preprocessing.splitting as splitting
import src.preprocessing.encoding as encoding
import src.preprocessing.scaling as scaling
import src.preprocessing.validation as validation
import src.action_space as action_space
import src.state_space as state_space


def preprocess_data(df, config):
    """
    Run every preprocessing phase in order.

    1. filtering.handle_missing_values (Phase 1).
    2. filtering.exclude_type1_patients (D1, patient level).
    3. filtering.add_raw_visit_index (before any encounter-level exclusion).
    4. state_space.drop_non_state_columns (diabetesMed, num_medications).
    5. action_space.drop_excluded_medications (Table 3.9).
    6. filtering.exclude_same_class_concurrent (D2, encounter level).
    7. filtering.apply_inclusion_exclusion_criteria (Phase 2; >=2 visits last).
    8. feature_engineering.add_data_quality_flags (D5, D6), then
       validation.check_cohort_rules.
    9. action_space.build_action_space (Eq. 3.24–3.28).
    10. feature_engineering.add_temporal_features (Phase 3).
    11. splitting.split_by_patient (Phase 4).
    12. encoding.apply_grouping, onehot_encode_state, encode_actions (Phase 5).
    13. scaling.fit_scaler on train, scale_features on every split (Phase 6).
    14. validation.check_final_splits.

    Only the scaler is fit, on train only. Grouping and one-hot encoding use
    fixed category lists, so the same function is applied to every split.
    binary_columns and aux_columns are neither one-hot encoded nor scaled.
    The cohort-flow table of steps 1-7 is printed. The Phase 3 cohort
    (after step 10) is written to <processed_dir>/preprocessed_data.csv.
    Step 11 also writes the split patient IDs to config['processed_dir'],
    and step 13 the fitted scaler to config['scaler_path'].

    Parameters
    ----------
    df : pd.DataFrame
        Raw encounter-level dataframe, read from diabetic_data.csv.
    config : dict
        Parsed preprocess.yaml.

    Returns
    -------
    dict[str, pd.DataFrame]
        'train', 'val' and 'test' splits, with identical columns.
    list[str]
        State feature names: one-hot names, config['scale_columns'], then
        config['binary_columns'].
    list[str]
        The 20 action indicator names.
    """
    # Phases 1-3 - cohort preparation
    flow = [_flow_row("Raw", None, df)]
    df_filtered = filtering.handle_missing_values(df, config)
    df_filtered, t1_report = filtering.exclude_type1_patients(df_filtered, config)
    flow.append(_flow_row(f"Type-1-only patients ({t1_report['type1_only_patients']})",
                          flow[-1], df_filtered))
    df_filtered = filtering.add_raw_visit_index(df_filtered)
    df_filtered = state_space.drop_non_state_columns(df_filtered, config)
    df_filtered = action_space.drop_excluded_medications(df_filtered, config)
    df_filtered, sc_report = filtering.exclude_same_class_concurrent(df_filtered, config)
    flow.append(_flow_row("Same-class concurrent use", flow[-1], df_filtered))
    df_filtered, ie_report = filtering.apply_inclusion_exclusion_criteria(df_filtered, config)
    flow.extend(ie_report)

    print(f"Type-1 exclusion (D1): {t1_report}")
    print(f"Same-class concurrent exclusion (D2): {sc_report}")
    flow_table = pd.DataFrame(flow).astype({'visits_removed': 'Int64'})
    print("Cohort flow:\n" + flow_table.to_string(index=False, na_rep="-"))

    df_filtered = feature_engineering.add_data_quality_flags(df_filtered, config)
    validation.check_cohort_rules(df_filtered, config)
    df_filtered = action_space.build_action_space(df_filtered, config)
    df_filtered = feature_engineering.add_temporal_features(df_filtered, config)

    # Phase 3 cohort, before splitting/encoding (read by the cohort EDA notebooks)
    out_dir = Path(config['processed_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    df_filtered.to_csv(out_dir / "preprocessed_data.csv", index=False)

    # Phase 4 - split
    train, val, test = splitting.split_by_patient(df_filtered, config)

    # Phase 5 - encoding (no fit step; same function on every split)
    train, val, test = (encoding.apply_grouping(d, config) for d in (train, val, test))

    state_space.get_state_columns(train, config)        # guard on raw names
    action_space.get_action_columns(train, config)      # guard on raw names

    (train, onehot_cols), (val, _), (test, _) = (
        encoding.onehot_encode_state(d, config) for d in (train, val, test))
    (train, action_cols), (val, _), (test, _) = (
        encoding.encode_actions(d, config) for d in (train, val, test))

    # Phase 6 - scaling (fit on train only)
    scaler = scaling.fit_scaler(train, config)
    train, val, test = (scaling.scale_features(d, scaler, config) for d in (train, val, test))

    state_cols = onehot_cols + config['scale_columns'] + config['binary_columns']
    splits = {'train': train, 'val': val, 'test': test}
    validation.check_final_splits(splits, state_cols, action_cols, config)
    return splits, state_cols, action_cols


def _flow_row(step, previous, df):
    """One cohort-flow row: visits removed since previous, visits and patients remaining."""
    return {'step': step,
            'visits_removed': None if previous is None else previous['visits_remaining'] - len(df),
            'visits_remaining': len(df),
            'patients_remaining': df['patient_nbr'].nunique()}


# IDs, readmitted and the aux columns (change, is_first_visit) are kept on purpose: the transition builder and rewards need them; state_columns excludes them from the network input.
def export_splits(splits, config):
    """
    Write each split to <processed_dir>/<name>/<name>.csv.

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        Output of preprocess_data.
    config : dict
        Parsed preprocess.yaml, with a 'processed_dir' key.

    Returns
    -------
    dict[str, Path]
        Split name -> written file.
    """
    paths = {}
    for name, split in splits.items():
        path = Path(config['processed_dir']) / name / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(path, index=False)
        paths[name] = path
    return paths


def export_feature_columns(state_cols, action_cols, config):
    """
    Write <processed_dir>/feature_columns.json, so the training phase reads
    the column lists instead of rebuilding them.

    Keys:
      metadata_columns          : [encounter_id, patient_nbr, readmitted,
                                   *config['aux_columns']] (change, is_first_visit)
      state_columns             : state_cols (network input, in order)
      binary_columns            : config['binary_columns'] (0/1 state features)
      action_columns            : the 5 categorical action_<name> columns
      action_indicator_columns  : action_cols (the 20 one-hot columns)
      n_state_features          : len(state_cols)

    Parameters
    ----------
    state_cols, action_cols : list[str]
        Output of preprocess_data.
    config : dict
        Parsed preprocess.yaml, with 'processed_dir', 'split',
        'aux_columns', 'binary_columns' and 'action_space' keys.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ValueError
        If a metadata column is in state_cols.
    """
    metadata_cols = ['encounter_id', config['split']['group_by'], 'readmitted',
                     *config['aux_columns']]
    leaked = set(state_cols) & set(metadata_cols)
    if leaked:
        raise ValueError(f"Metadata columns in state_columns: {sorted(leaked)}")

    columns = {
        'metadata_columns': metadata_cols,
        'state_columns': list(state_cols),
        'binary_columns': list(config['binary_columns']),
        'action_columns': list(config['action_space']['sub_actions']),
        'action_indicator_columns': list(action_cols),
        'n_state_features': len(state_cols),
    }
    path = Path(config['processed_dir']) / "feature_columns.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(columns, indent=2) + "\n")
    return path


#main method to run the preprocessing script
if __name__ == "__main__":
    import yaml

    # Load configuration
    with open("configs/preprocess.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Load raw data
    raw_data_path = "data/raw/diabetic_data.csv"  # Update with the actual path to your raw data
    df_raw = pd.read_csv(raw_data_path, keep_default_na=False, na_values=["?"], low_memory=False)

    # Preprocess the data (Phases 1-6)
    splits, state_cols, action_cols = preprocess_data(df_raw, config)

    # Save the train, val and test splits
    for name, path in export_splits(splits, config).items():
        print(f"{name} split saved to {path} ({len(splits[name])} rows)")

    # Save the state / action column lists for the training phase
    print(f"Feature columns saved to {export_feature_columns(state_cols, action_cols, config)}")
