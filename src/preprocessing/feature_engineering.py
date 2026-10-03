import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['patient_nbr', 'encounter_id']).copy()
    df = add_cumulative_emergency_visits(df)
    df = add_cumulative_inpatient_visits(df)     
    df = add_rolling_avg_time_in_hospital(df)
    df = add_glycemic_trend(df, col='A1Cresult', prefix='A1c')
    df = add_glycemic_trend(df, col='max_glu_serum', prefix='glu')
    df = add_drug_action_delta(df)            
    df = add_comorbidity_velocity(df)
    df = add_days_since_last_discharge(df)  
    return df


def add_cumulative_emergency_visits(
    df: pd.DataFrame,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
    emer_col: str = "number_emergency",
    out_col: str = "V_emer_cum",
) -> pd.DataFrame:
    required = {patient_col, order_col, emer_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df[emer_col].isna().any():
        raise ValueError(f"{emer_col} contains NaN; impute before calling.")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # carry forward the PRIOR encounter's own value; first encounter has no
    # prior snapshot, so it is 0, not NaN -- fillna must happen before the
    # int cast, since NaN cannot be cast to int directly
    out[out_col] = (
        out.groupby(patient_col)[emer_col].shift(1).fillna(0)
    ).astype(int)

    return out.sort_values("_pos").drop(columns="_pos")  

# main method
if __name__ == "__main__":
    # Example usage
    data = {
        "patient_nbr": [1, 1, 2, 2, 2],
        "encounter_id": [101, 102, 201, 202, 203],
        "number_emergency": [0, 1, 0, 1, 0],
    }
    df_example = pd.DataFrame(data)
    print(df_example.groupby("patient_nbr")["number_emergency"].cumsum())
    df_with_features = add_cumulative_emergency_visits(df_example)
    print(df_with_features)