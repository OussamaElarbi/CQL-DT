"""
Preprocessing entry point: runs every preprocessing phase on the raw
diabetic readmission CSV and writes the train, val and test splits to
data/processed/{train,val,test}/.

Config is loaded from configs/preprocess.yaml.
"""

import json
from pathlib import Path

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
    2. state_space.drop_non_state_columns (change, diabetesMed, num_medications).
    3. action_space.drop_excluded_medications (Table 3.9).
    4. filtering.apply_inclusion_exclusion_criteria (Phase 2).
    5. action_space.build_action_space (Eq. 3.24–3.28).
    6. feature_engineering.add_temporal_features (Phase 3).
    7. splitting.split_by_patient (Phase 4).
    8. encoding.apply_grouping, onehot_encode_state, encode_actions (Phase 5).
    9. scaling.fit_scaler on train, scale_features on every split (Phase 6).
    10. validation.check_final_splits.

    Only the scaler is fit, on train only. Grouping and one-hot encoding use
    fixed category lists, so the same function is applied to every split.
    The Phase 3 cohort (after step 6) is written to
    <processed_dir>/preprocessed_data.csv. Step 7 also writes the split
    patient IDs to config['processed_dir'], and step 9 the fitted scaler to
    config['scaler_path'].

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
        State feature names: one-hot names, then config['scale_columns'].
    list[str]
        The 20 action indicator names.
    """
    # Phases 1-3 - cohort preparation
    df_filtered = filtering.handle_missing_values(df, config)
    df_filtered = state_space.drop_non_state_columns(df_filtered, config)
    df_filtered = action_space.drop_excluded_medications(df_filtered, config)
    df_filtered = filtering.apply_inclusion_exclusion_criteria(df_filtered, config)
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

    state_cols = onehot_cols + config['scale_columns']
    splits = {'train': train, 'val': val, 'test': test}
    validation.check_final_splits(splits, state_cols, action_cols, config)
    return splits, state_cols, action_cols


# IDs and readmitted are kept on purpose: the transition builder needs them; state_columns excludes them from the network input.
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
      metadata_columns          : [encounter_id, patient_nbr, readmitted]
      state_columns             : state_cols (network input, in order)
      action_columns            : the 5 categorical action_<name> columns
      action_indicator_columns  : action_cols (the 20 one-hot columns)
      n_state_features          : len(state_cols)

    Parameters
    ----------
    state_cols, action_cols : list[str]
        Output of preprocess_data.
    config : dict
        Parsed preprocess.yaml, with 'processed_dir', 'split' and
        'action_space' keys.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ValueError
        If a metadata column is in state_cols.
    """
    metadata_cols = ['encounter_id', config['split']['group_by'], 'readmitted']
    leaked = set(state_cols) & set(metadata_cols)
    if leaked:
        raise ValueError(f"Metadata columns in state_columns: {sorted(leaked)}")

    columns = {
        'metadata_columns': metadata_cols,
        'state_columns': list(state_cols),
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
    import pandas as pd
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
