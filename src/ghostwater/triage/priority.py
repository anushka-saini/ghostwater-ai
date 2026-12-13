def confidence(n_sensors, full=5):
    """Sensor agreement scaled to [0, 1]: n_sensors / full, capped at 1.

    NOT a calibrated probability. 0.6 does not mean a 60% chance of a leak.
    It only orders alerts by how many sensors agree.
    """
    return min(max(n_sensors, 0) / full, 1.0)


def priority(score, conf, cost):
    """Rank score: severity score * confidence / repair cost.

    Only orders alerts against each other. Not a volume of water, and not
    money saved.
    """
    if cost <= 0:
        raise ValueError("cost must be positive")
    return score * conf / cost


def action(score, conf, loss_high=10000.0, conf_high=0.6):
    """'dispatch' if severity score and confidence are both high, 'inspect' if one is.

    loss_high is in the same units as score; callers should pass their own.
    """
    n = int(score >= loss_high) + int(conf >= conf_high)
    return ["watch", "inspect", "dispatch"][n]
