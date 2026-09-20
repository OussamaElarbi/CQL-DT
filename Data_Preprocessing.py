
def load_raw(csv_path: str) -> pd.DataFrame:
    """Load the raw UCI CSV. The dataset encodes missing values as '?', not NaN.

    A1Cresult and max_glu_serum use the literal string 'None' as a valid clinical category ('test not ordered' — this is exactly the
    MNAR signal your 3.4.4(e) glycaemic trend feature depends on). pandas'
    default read_csv treats the bare word 'None' as a missing-value token and
    silently converts it to NaN, which quietly destroys that category before
    you ever see it. keep_default_na=False + an explicit na_values=['?'] stops
    that. This is a real bug that has bitten published work on this exact
    dataset — worth a one-line footnote in your 3.4.1 write-up."""
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=["?"])
    print(f"[3.3] Loaded raw dataset: {len(df):,} encounters, "
          f"{df['patient_nbr'].nunique():,} unique patients.")
    return df