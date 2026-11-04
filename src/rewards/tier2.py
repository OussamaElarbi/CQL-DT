"""
Tier-2 reward: readmission outcome at every visit (D15).

Each variant maps the visit's own readmitted label to a raw value, then
divides by the variant's largest absolute value, so every variant lies in
[-1, 1] with max |value| = 1. λ is not applied here (D16).
"""

import pandas as pd

READMISSION_LABELS = ["NO", ">30", "<30"]


def compute_tier2(readmitted: pd.Series, cfg: dict) -> pd.DataFrame:
    """
    One scaled Tier-2 column per variant.

    tier2_<variant> = value[label] / max(|value|) over the variant's
    values, for every variant in cfg['tier2']['variants'].

    Parameters
    ----------
    readmitted : pd.Series
        readmitted label of each visit, in READMISSION_LABELS.
    cfg : dict
        Reward config, with a 'tier2' key.

    Returns
    -------
    pd.DataFrame
        float32 tier2_<variant> columns, aligned with readmitted.

    Raises
    ------
    ValueError
        If a label is outside READMISSION_LABELS, a variant misses a label
        or has an extra one, a variant is all zero, or scale is not
        'max_abs'.
    """
    tcfg = cfg['tier2']
    if tcfg['scale'] != "max_abs":
        raise ValueError(f"Unsupported tier2.scale: {tcfg['scale']!r} (only 'max_abs').")
    labels = readmitted.astype(object)
    invalid = set(labels.unique()) - set(READMISSION_LABELS)
    if invalid:
        raise ValueError(f"readmitted has values outside {READMISSION_LABELS}: {sorted(map(str, invalid))}")

    out = {}
    for name, values in tcfg['variants'].items():
        if set(values) != set(READMISSION_LABELS):
            raise ValueError(f"tier2 variant {name} must map exactly {READMISSION_LABELS}, got {sorted(values)}")
        scale = max(abs(v) for v in values.values())
        if scale == 0:
            raise ValueError(f"tier2 variant {name} is all zero; cannot scale.")
        out[f"tier2_{name}"] = labels.map({k: v / scale for k, v in values.items()}).astype("float32")
    return pd.DataFrame(out, index=readmitted.index)
