import numpy as np
import pandas as pd


def robust_z(x, win=28):
    """Compare each day with the median of the previous `win` days (never today)."""
    prev = x.shift(1)
    med = prev.rolling(win, min_periods=win).median()
    mad = prev.rolling(win, min_periods=win).apply(
        lambda v: np.median(np.abs(v - np.median(v))), raw=True
    )
    mad = mad.where(mad > 0)  # a flat sensor gives NaN, not infinity
    return (x - med) / (1.4826 * mad)


def cusum_down(z, k=0.5, h=5.0):
    """One-sided CUSUM that flags sustained drops. Returns a bool Series."""
    s = 0.0
    out = []
    for v in z.fillna(0.0).values:
        s = max(0.0, s - v - k)
        hit = s > h
        out.append(hit)
        if hit:
            s = 0.0
    return pd.Series(out, index=z.index)


def cusum_count(z, sign=1.0, k=0.5, h=5.0):
    """How many columns alarm on each day. sign=-1 watches for rises."""
    z = (sign * z).clip(-10, 10)
    hits = [cusum_down(z[c], k, h) for c in z.columns]
    return pd.concat(hits, axis=1).sum(axis=1)


def any_cusum(z, sign=1.0, k=0.5, h=5.0):
    """A day alarms if any column alarms."""
    return cusum_count(z, sign, k, h) > 0