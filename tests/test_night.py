import pandas as pd

from ghostwater.features.night import night_summary


def test_night_summary_picks_night_hours():
    idx = pd.date_range("2018-01-01", periods=2 * 288, freq="5min")
    df = pd.DataFrame({"a": idx.hour}, index=idx)
    out = night_summary(df, 2, 4)
    assert len(out) == 2
    assert (out["a"] == 2.5).all()