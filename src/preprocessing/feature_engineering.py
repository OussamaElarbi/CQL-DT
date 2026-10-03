import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['patient_nbr', 'encounter_id']).copy()
    df = add_emergency_trend(df)
    df = add_inpatient_trend(df)
    df = add_rolling_avg_time_in_hospital(df)
    df = add_glycemic_trend(df, col='A1Cresult', prefix='A1c')
    df = add_glycemic_trend(df, col='max_glu_serum', prefix='glu')
    df = add_drug_action_delta(df)            
    df = add_comorbidity_velocity(df)
    df = add_days_since_last_discharge(df)  
    return df


TREND_CATEGORIES = ["NoPriorHistory", "Decreasing", "Stable", "Increasing"]


def add_emergency_trend(
    df: pd.DataFrame,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
    emer_col: str = "number_emergency",
    out_col: str = "emergency_trend",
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
    # compare each encounter to the PRIOR encounter of the same patient; the
    # first encounter has no prior snapshot, so its diff is NaN, which none of
    # the comparisons below match -> falls through to "NoPriorHistory"
    diff = out[emer_col] - out.groupby(patient_col)[emer_col].shift(1)
    trend = np.select(
        [diff > 0, diff == 0, diff < 0],
        ["Increasing", "Stable", "Decreasing"],
        default="NoPriorHistory",
    )
    # fixed categories so one-hot encoding yields the same columns on any split
    out[out_col] = pd.Categorical(trend, categories=TREND_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")


def add_inpatient_trend(
    df: pd.DataFrame,
    patient_col: str = "patient_nbr",
    order_col: str = "encounter_id",
    inp_col: str = "number_inpatient",
    out_col: str = "inpatient_trend",
) -> pd.DataFrame:
    required = {patient_col, order_col, inp_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if df[inp_col].isna().any():
        raise ValueError(f"{inp_col} contains NaN; impute before calling.")
    if df.duplicated([patient_col, order_col]).any():
        raise ValueError(f"Duplicate ({patient_col}, {order_col}) pairs found.")

    out = df.copy()
    out["_pos"] = np.arange(len(out))                       # remember original order

    out = out.sort_values([patient_col, order_col])         # chronological per patient
    # same scheme as add_emergency_trend: NaN diff on the first encounter
    # matches no comparison -> falls through to "NoPriorHistory"
    diff = out[inp_col] - out.groupby(patient_col)[inp_col].shift(1)
    trend = np.select(
        [diff > 0, diff == 0, diff < 0],
        ["Increasing", "Stable", "Decreasing"],
        default="NoPriorHistory",
    )
    out[out_col] = pd.Categorical(trend, categories=TREND_CATEGORIES)

    return out.sort_values("_pos").drop(columns="_pos")

# main method
if __name__ == "__main__":
    # Example usage
    data = {
        "patient_nbr": [1, 1, 2, 2, 2],
        "encounter_id": [101, 102, 201, 202, 203],
        "number_emergency": [0, 1, 0, 1, 0],
        "number_inpatient": [1, 1, 0, 2, 1],
    }
    df_example = pd.DataFrame(data)
    df_with_features = add_inpatient_trend(add_emergency_trend(df_example))
    print(df_with_features)