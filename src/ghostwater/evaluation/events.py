import pandas as pd


def episode_starts(alarm):
    """Days where a run of alarms begins (back-to-back alarm days count once)."""
    prev = alarm.shift(1, fill_value=False)
    return alarm.index[(alarm & ~prev).values]


def score_events(alarm_days, starts, valid_from, max_delay=30):
    """Per-leak result plus the number of alarm episodes near no new leak."""
    rows = []
    wins = []
    for pipe, s in starts.items():
        s = s.normalize()
        if s < valid_from:
            continue
        end = s + pd.Timedelta(days=max_delay)
        wins.append((s, end))
        hit = alarm_days[(alarm_days >= s) & (alarm_days <= end)]
        rows.append(
            {
                "pipe": pipe,
                "start": s,
                "detected": len(hit) > 0,
                "delay_days": (hit[0] - s).days if len(hit) else None,
            }
        )
    unmatched = [
        d
        for d in alarm_days
        if d >= valid_from and not any(a <= d <= b for a, b in wins)
    ]
    return pd.DataFrame(rows), len(unmatched)