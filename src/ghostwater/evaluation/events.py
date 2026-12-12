import numpy as np
import pandas as pd


def episode_starts(alarm):
    """Days where a run of alarms begins (back-to-back alarm days count once)."""
    prev = alarm.shift(1, fill_value=False)
    return alarm.index[(alarm & ~prev).values]


def score_events(alarm_days, starts, ends, valid_from, max_delay=30):
    """Per-leak result plus the number of alarm episodes near no new leak.

    A leak's window runs from its start to the earlier of start + max_delay
    and its end. Each alarm is credited to one leak only: the most recent onset.
    """
    wins = []
    for pipe, s in starts.items():
        s = s.normalize()
        if s < valid_from:
            continue
        e = min(s + pd.Timedelta(days=max_delay), ends[pipe].normalize())
        wins.append((pipe, s, e))
    got = {}
    unmatched = 0
    for d in alarm_days:
        if d < valid_from:
            continue
        cand = [w for w in wins if w[1] <= d <= w[2]]
        if not cand:
            unmatched += 1
            continue
        pipe, _, _ = max(cand, key=lambda w: w[1])
        got.setdefault(pipe, d)
    rows = []
    for pipe, s, _ in wins:
        d = got.get(pipe)
        rows.append(
            {
                "pipe": pipe,
                "start": s,
                "detected": d is not None,
                "delay_days": (d - s).days if d is not None else None,
            }
        )
    return pd.DataFrame(rows), unmatched


def placebo_rate(alarm_days, starts, valid_from, last_day, max_delay=30, n=200, seed=0):
    """Hit rate when the same number of fake leaks start on random days."""
    rng = np.random.default_rng(seed)
    k = int((starts.dt.normalize() >= valid_from).sum())
    span = (last_day - valid_from).days - max_delay
    names = [f"fake{i}" for i in range(k)]
    rates = []
    for _ in range(n):
        offs = rng.integers(0, span, size=k)
        fs = pd.Series([valid_from + pd.Timedelta(days=int(o)) for o in offs], index=names)
        fe = fs + pd.Timedelta(days=max_delay)
        ev, _ = score_events(alarm_days, fs, fe, valid_from, max_delay)
        rates.append(ev["detected"].mean())
    return float(np.mean(rates)), float(np.percentile(rates, 95))

def summarize(ev, chance, p95):
    """Catch rate vs chance. Everything here is a fraction, never a percent."""
    rate = float(ev["detected"].mean())
    return {"rate": rate, "chance": chance, "p95": p95, "beats": rate > p95}