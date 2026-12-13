import pandas as pd

from ghostwater.evaluation.budget import alarm_counts, matched_alarms, pick_h


def test_pick_h_takes_the_closest_count():
    counts = {4.0: 40, 8.0: 31, 16.0: 12}
    assert pick_h(counts, 30, h0=16.0) == 8.0


def test_pick_h_breaks_ties_towards_h0_then_smaller():
    assert pick_h({4.0: 30, 12.0: 30, 20.0: 30}, 30, h0=16.0) == 12.0
    assert pick_h({12.0: 30, 20.0: 30}, 30, h0=16.0) == 12.0


def test_alarm_counts_fall_as_h_rises():
    idx = pd.date_range("2018-01-01", periods=20, freq="D")
    z = pd.DataFrame({"a": 0.0, "b": 0.0}, index=idx)
    z.iloc[10:13] = -4.0  # both sensors drop for three days
    counts = alarm_counts(z, [2.0, 5.0, 50.0], need=2)
    assert counts[2.0] >= counts[5.0] >= 1
    assert counts[50.0] == 0


def test_matched_alarms_returns_the_days_for_the_chosen_h():
    idx = pd.date_range("2018-01-01", periods=20, freq="D")
    z = pd.DataFrame({"a": 0.0, "b": 0.0}, index=idx)
    z.iloc[10:13] = -4.0
    h, days = matched_alarms(z, target=0, hs=[2.0, 50.0], h0=2.0, need=2)
    assert h == 50.0
    assert len(days) == 0
