def top_sensors(z_day, k=3):
    """The k sensors with the lowest z, most negative first."""
    return list(z_day.dropna().nsmallest(k).index)


def predict_xy(z_day, xy, k=3):
    """Weighted centroid of the k most negative sensors, weight = -z.

    A leak pulls pressure down hardest at the nearest sensors. Sensors missing
    from xy are ignored. Returns None if no sensor is negative.
    """
    z = z_day.dropna()
    z = z[z.index.isin(list(xy))]
    z = z[z < 0].nsmallest(k)
    if z.empty:
        return None
    w = -z
    x = sum(w[s] * xy[s][0] for s in z.index) / w.sum()
    y = sum(w[s] * xy[s][1] for s in z.index) / w.sum()
    return (float(x), float(y))
