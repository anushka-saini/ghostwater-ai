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


def save_scenario(path, y, sensors, step_min=30):
    """Write one scenario's labels, its events and its sensor count to .npz."""
    ev = label_events(y, step_min)
    np.savez_compressed(
        path,
        y=np.asarray(y, dtype=np.int8),
        sensors=sensors,
        **{c: ev[c].to_numpy() for c in ev.columns},
    )


def load_scenario(path):
    """Read what save_scenario wrote: labels, events table, sensor count."""
    with np.load(path) as z:
        y = z["y"].astype(int)
        ev = pd.DataFrame({c: z[c] for c in ("start", "end", "steps", "hours")})
        sensors = int(z["sensors"])
    return y, ev, sensors
