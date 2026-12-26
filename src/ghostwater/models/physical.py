"""Leak detection on night pressure drop in metres, not in z-scores.

The z-score detector divides each residual by a rolling MAD of the residuals
themselves. In a leakier year concurrent leaks inflate that MAD, which shrinks
every z-score and suppresses the CUSUM, so a threshold set on one year means
something else in the next. Here nothing is divided: residuals stay in metres
of pressure, and h and k are in metre-days. A threshold set on one year keeps
the same physical meaning in another.

cusum_count clips its input to [-10, 10], which here means drops beyond 10 m
count as 10 m.
"""
from ghostwater.features.night import night_summary
from ghostwater.features.residual import loo_residual
from ghostwater.models.baselines import cusum_count


def centred(x, win=28):
    """x minus the median of the previous `win` days (never today). Same units as x."""
    med = x.shift(1).rolling(win, min_periods=win).median()
    return x - med


def sensor_drop(pres, start=2, end=4, win=28):
    """Daily per-sensor residual night pressure change, in metres. Negative is a drop."""
    night = night_summary(pres, start, end)
    return loo_residual(night).apply(centred, win=win)


def detect_drop(pres, need=2, h=1.0, k=1.0 / 32, start=2, end=4, win=28):
    """Daily alarms when at least `need` sensors show a sustained drop.

    h and k are in metre-days. The defaults are not tuned: choose h from an
    alarm budget.
    """
    drop = sensor_drop(pres, start, end, win)
    return cusum_count(drop, k=k, h=h) >= need
