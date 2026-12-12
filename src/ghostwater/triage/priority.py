def confidence(n_sensors, full=5):
    """Sensor agreement scaled to [0, 1]: n_sensors / full, capped at 1.

    NOT a calibrated probability. 0.6 does not mean a 60% chance of a leak.
    It only orders alerts by how many sensors agree.
    """
    return min(max(n_sensors, 0) / full, 1.0)


def priority(loss_lpd, conf, cost):
    """Rank score: litres lost per day * confidence / repair cost."""
    if cost <= 0:
        raise ValueError("cost must be positive")
    return loss_lpd * conf / cost


def action(loss_lpd, conf, loss_high=10000.0, conf_high=0.6):
    """'dispatch' if loss and confidence are both high, 'inspect' if one is."""
    n = int(loss_lpd >= loss_high) + int(conf >= conf_high)
    return ["watch", "inspect", "dispatch"][n]
