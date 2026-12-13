from ghostwater.evaluation.events import episode_starts
from ghostwater.models.baselines import cusum_count


def alarm_counts(z, hs, need=2):
    """Number of alarm episodes for each CUSUM threshold h."""
    return {h: len(episode_starts(cusum_count(z, h=h) >= need)) for h in hs}


def pick_h(counts, target, h0):
    """The h whose alarm count is closest to target.

    Ties go to the h nearest h0, then to the smaller h.
    """
    return min(counts, key=lambda h: (abs(counts[h] - target), abs(h - h0), h))


def matched_alarms(z, target, hs, h0, need=2):
    """Alarm episode days at the h whose count is closest to target. Returns (h, days)."""
    h = pick_h(alarm_counts(z, hs, need), target, h0)
    return h, episode_starts(cusum_count(z, h=h) >= need)
