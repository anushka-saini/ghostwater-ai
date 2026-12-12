import pandas as pd

from ghostwater.evaluation.events import episode_starts, placebo_rate, score_events

D0 = pd.Timestamp("2018-01-01")


def day(n):
    return D0 + pd.Timedelta(days=n)


def test_episode_starts_collapse_runs():
    idx = pd.date_range(D0, periods=5, freq="D")
    alarm = pd.Series([False, True, True, False, True], index=idx)
    assert list(episode_starts(alarm)) == [idx[1], idx[4]]


def test_hit_delay_and_unmatched():
    starts = pd.Series({"a": day(10)})
    ends = pd.Series({"a": day(200)})
    alarms = pd.DatetimeIndex([day(12), day(100)])
    ev, unmatched = score_events(alarms, starts, ends, valid_from=D0)
    assert bool(ev.loc[0, "detected"]) is True
    assert ev.loc[0, "delay_days"] == 2
    assert unmatched == 1


def test_one_alarm_is_credited_to_one_leak_only():
    starts = pd.Series({"a": day(10), "b": day(5)})
    ends = pd.Series({"a": day(200), "b": day(200)})
    ev, _ = score_events(pd.DatetimeIndex([day(12)]), starts, ends, valid_from=D0)
    got = ev.set_index("pipe")["detected"]
    assert bool(got["a"]) is True
    assert bool(got["b"]) is False


def test_window_stops_when_the_leak_ends():
    starts = pd.Series({"a": day(10)})
    ends = pd.Series({"a": day(11)})
    ev, unmatched = score_events(pd.DatetimeIndex([day(12)]), starts, ends, valid_from=D0)
    assert bool(ev.loc[0, "detected"]) is False
    assert unmatched == 1


def test_placebo_is_zero_with_no_alarms():
    starts = pd.Series({"a": day(40), "b": day(80)})
    mean, p95 = placebo_rate(pd.DatetimeIndex([]), starts, D0, day(300), n=20)
    assert mean == 0.0 and p95 == 0.0

def test_summarize_compares_like_with_like():
    from ghostwater.evaluation.events import summarize

    ev = pd.DataFrame({"detected": [True, True, False, False]})
    assert summarize(ev, 0.20, 0.30)["beats"] is True
    assert summarize(ev, 0.40, 0.60)["beats"] is False