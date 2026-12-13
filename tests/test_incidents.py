import datetime as dt

import pandas as pd

from ghostwater.triage.incidents import group


def alerts(rows):
    """rows: (day of October, top3, loss)"""
    return pd.DataFrame(
        [{"day": dt.date(2018, 10, d), "top3": t, "severity_score": x, "priority": x} for d, t, x in rows]
    )


def test_repeats_of_one_leak_become_one_incident():
    inc = group(alerts([(6, "a b c", 10.0), (13, "a d c", 30.0), (15, "a d e", 20.0)]))
    assert len(inc) == 1
    row = inc.iloc[0]
    assert row["first_day"] == dt.date(2018, 10, 6)
    assert row["last_day"] == dt.date(2018, 10, 15)
    assert row["n_alerts"] == 3
    assert row["top_sensors"] == "a b c d e"
    assert row["severity_score"] == 30.0


def test_gap_too_long_or_no_shared_sensor_splits():
    assert len(group(alerts([(1, "a b c", 1.0), (9, "a b c", 1.0)]), gap_days=7)) == 2
    assert len(group(alerts([(1, "a b c", 1.0), (8, "a b c", 1.0)]), gap_days=7)) == 1
    assert len(group(alerts([(1, "a b c", 1.0), (2, "x y z", 1.0)]))) == 2


def test_min_shared_is_a_keyword():
    a = alerts([(1, "a b c", 1.0), (2, "a y z", 1.0)])
    assert len(group(a, min_shared=1)) == 1
    assert len(group(a, min_shared=2)) == 2


def test_interleaved_leaks_stay_apart():
    a = alerts([(1, "a b c", 1.0), (2, "x y z", 1.0), (3, "a b q", 1.0), (4, "x y r", 1.0)])
    inc = group(a)
    assert list(inc["n_alerts"]) == [2, 2]
    assert list(inc["top_sensors"]) == ["a b c q", "x y z r"]
