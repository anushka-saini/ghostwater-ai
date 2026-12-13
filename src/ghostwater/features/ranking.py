"""Rank pressure sensors by how clearly past leaks showed up in them.

Sensor placement is usually chosen from a calibrated hydraulic model's pressure
sensitivity matrix (Nejjari et al., Sarrate et al., Barcelona DMA studies); many
utilities have no such model, so this ranks from historical SCADA residuals alone.
"""
import pandas as pd


def rank_sensors(z, starts, days=7):
    """Sensors ordered by how far their z drops after leaks start, best first.

    For each leak, take the `days` days from its effective start (start day
    included) and subtract each sensor's mean z over the whole record from its
    mean z in that window. Average over leaks. More negative = more
    informative. Leaks whose window has no z at all are skipped.

    This uses leak labels. Ranking and then scoring on the same year is
    optimistic by construction; only a held-out year tests the ranking fairly.
    """
    base = z.mean()
    gaps = []
    for s in starts:
        d0 = pd.Timestamp(s).normalize()
        win = z.loc[d0 : d0 + pd.Timedelta(days=days - 1)]
        if win.dropna(how="all").empty:
            continue
        gaps.append(win.mean() - base)
    if not gaps:
        return pd.Series(dtype=float)
    return pd.concat(gaps, axis=1).mean(axis=1).sort_values()
