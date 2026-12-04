from ghostwater.features.night import night_summary
from ghostwater.features.residual import loo_residual
from ghostwater.models.baselines import cusum_count, robust_z


def sensor_z(pres, start=2, end=4, win=28):
    """Daily per-sensor residual z-score. Negative means locally low pressure."""
    night = night_summary(pres, start, end)
    return loo_residual(night).apply(robust_z, win=win)


def detect(pres, need=2, h=16.0, start=2, end=4, win=28):
    """Daily leak alarms from night pressure. Returns a bool Series."""
    z = sensor_z(pres, start, end, win)
    return cusum_count(z, h=h) >= need