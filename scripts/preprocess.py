"""
Preprocessing entry point: runs the cohort preparation phases on the raw
diabetic readmission CSV and writes the result to data/processed/.

Config is loaded from configs/preprocess.yaml.
"""

import src.preprocessing.filtering as filtering
import src.preprocessing.feature_engineering as feature_engineering
import src.action_space as action_space


def preprocess_data(df, config):
    """
    Run the cohort preparation phases in order.

    1. filtering.handle_missing_values (Phase 1).
    2. filtering.drop_excluded_features (Table 3.9).
    3. filtering.apply_inclusion_exclusion_criteria (Phase 2).
    4. action_space.build_action_space (Eq. 3.24–3.28).
    5. feature_engineering.add_temporal_features (Phase 3).

    Parameters
    ----------
    df : pd.DataFrame
        Raw encounter-level dataframe, read from diabetic_data.csv.
    config : dict
        Parsed preprocess.yaml.

    Returns
    -------
    pd.DataFrame
        The preprocessed dataframe.
    """
    # Apply filtering based on config
    df_filtered = filtering.handle_missing_values(df, config)
    df_filtered = filtering.drop_excluded_features(df_filtered, config)
    df_filtered = filtering.apply_inclusion_exclusion_criteria(df_filtered, config)
    df_filtered = action_space.build_action_space(df_filtered, config)
    df_filtered = feature_engineering.add_temporal_features(df_filtered, config)

    return df_filtered

#main method to run the preprocessing script
if __name__ == "__main__":
    import pandas as pd
    import yaml

    # Load configuration
    with open("configs/preprocess.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Load raw data
    raw_data_path = "data/raw/diabetic_data.csv"  # Update with the actual path to your raw data
    df_raw = pd.read_csv(raw_data_path, keep_default_na=False, na_values=["?"])

    # Preprocess the data
    df_preprocessed = preprocess_data(df_raw, config)

    # Save the preprocessed data
    preprocessed_data_path = "data/processed/preprocessed_data.csv"  # Update with the desired output path
    df_preprocessed.to_csv(preprocessed_data_path, index=False)
    print(f"Preprocessed data saved to {preprocessed_data_path}")
