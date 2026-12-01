import pandas as pd

from ghostwater.data.labels import leak_events, leak_flag


def make_leaks():
    idx = pd.date_range("2018-01-01", periods=6, freq="5min")
    return pd.DataFrame(
        {"a": [0, 0, 1.0, 2.0, 0, 0], "b": [0, 0, 0, 0, 0, 0]}, index=idx
    )


def test_flag_counts_leaking_steps():
    assert leak_flag(make_leaks()).sum() == 2


def test_events_skip_pipes_without_leaks():
    ev = leak_events(make_leaks())
    assert list(ev["pipe"]) == ["a"]
    assert ev.loc[0, "peak"] == 2.0
    assert abs(ev.loc[0, "hours"] - 2 * 5 / 60) < 1e-9