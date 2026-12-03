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

def effective_start(leaks, min_flow=1.0):
    """First time each pipe leaks at least min_flow (m3/h). Skips pipes that never do."""
    first = {}
    for pipe in leaks.columns:
        on = leaks[pipe] >= min_flow
        if on.any():
            first[pipe] = leaks.index[on][0]
    return pd.Series(first, dtype="datetime64[ns]")