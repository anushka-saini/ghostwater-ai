import numpy as np
import pandas as pd


def label_events(y, step_min=30):
    """One row per run of leak labels: start, end (inclusive), steps, hours."""
    y = np.asarray(y, dtype=int)
    d = np.diff(np.concatenate(([0], y, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    steps = ends - starts + 1
    return pd.DataFrame(
        {
            "start": starts,
            "end": ends,
            "steps": steps,
            "hours": steps * step_min / 60,
        }
    )


def leak_fraction(y):
    """Share of timesteps labelled as leaking."""
    y = np.asarray(y, dtype=int)
    return float(y.mean()) if len(y) else 0.0
