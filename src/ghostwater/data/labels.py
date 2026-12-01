import pandas as pd


def leak_flag(leaks, thr=0.0):
    """True at each timestamp where any pipe is leaking."""
    return (leaks > thr).any(axis=1)


def leak_events(leaks, thr=0.0, step_min=5):
    """One row per leaking pipe: start, end, active hours, peak flow (m3/h)."""
    rows = []
    for pipe in leaks.columns:
        on = leaks[pipe] > thr
        if not on.any():
            continue
        t = leaks.index[on]
        rows.append(
            {
                "pipe": pipe,
                "start": t.min(),
                "end": t.max(),
                "hours": on.sum() * step_min / 60,
                "peak": leaks.loc[on, pipe].max(),
            }
        )
    return pd.DataFrame(rows)