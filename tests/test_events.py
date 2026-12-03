import pandas as pd

from ghostwater.evaluation.events import episode_starts, score_events

D0 = pd.Timestamp("2018-01-01")


def test_episode_starts_collapse_runs():
    idx = pd.date_range(D0, periods=5, freq="D")
    alarm = pd.Series([False, True, True, False, True], index=idx)
    assert list(episode_starts(alarm)) == [idx[1], idx[4]]


def test_score_events_hit_delay_and_unmatched():
    starts = pd.Series({"a": D0 + pd.Timedelta(days=10)})
    alarm_days = pd.DatetimeIndex([D0 + pd.Timedelta(days=12), D0 + pd.Timedelta(days=100)])
    ev, unmatched = score_events(alarm_days, starts, valid_from=D0)
    assert bool(ev.loc[0, "detected"]) is True
    assert ev.loc[0, "delay_days"] == 2
    assert unmatched == 1