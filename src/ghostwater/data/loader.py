from pathlib import Path

import pandas as pd

KINDS = ["Pressures", "Flows", "Levels", "Demands"]


def read_scada_file(path):
    """Read one BattLeDIM CSV: ';' separator, ',' decimals, Timestamp index."""
    return pd.read_csv(
        path,
        sep=";",
        decimal=",",
        parse_dates=["Timestamp"],
        index_col="Timestamp",
    )


def load_year(raw_dir, year):
    """Load pressures, flows, levels and demands for one year into a dict."""
    raw_dir = Path(raw_dir)
    out = {}
    for kind in KINDS:
        out[kind.lower()] = read_scada_file(raw_dir / f"{year}_SCADA_{kind}.csv")
    return out


def validate_frame(df, freq="5min"):
    """Return simple data-quality numbers for one table."""
    full = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    nan_cells = int(df.isna().sum().sum())
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "sorted": bool(df.index.is_monotonic_increasing),
        "dup_timestamps": int(df.index.duplicated().sum()),
        "missing_steps": len(full.difference(df.index)),
        "nan_cells": nan_cells,
        "nan_pct": round(100 * nan_cells / df.size, 3),
    }
def load_leaks(raw_dir, year):
    """Leak flow (m3/h) per pipe over time. For labels and scoring only."""
    return read_scada_file(Path(raw_dir) / f"{year}_Leakages.csv")