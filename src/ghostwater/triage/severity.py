
def extra_night_flow(flows, win=28, start=2, end=4):
    """Total night inflow minus its own trailing median (m3/h), per day.

    The trailing window ends the day before, so today is never in its own
    baseline. This is a proxy: it sums all flow sensors, so it cannot separate
    two simultaneous leaks, and anything else that moves night flow shows up
    as extra.
    """
    h = flows.index.hour
    night = flows[(h >= start) & (h < end)].resample("1D").mean()
    total = night.sum(axis=1, min_count=1)
    med = total.shift(1).rolling(win, min_periods=win).median()
    return total - med


def litres_per_day(m3h):
    """Convert a flow in m3/h to litres/day (1 m3 = 1000 L, 24 h per day)."""
    return m3h * 1000.0 * 24.0
