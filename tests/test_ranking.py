import numpy as np
import pandas as pd

from ghostwater.features.ranking import rank_sensors

IDX = pd.date_range("2018-01-01", periods=30, freq="D")


def test_sensor_that_drops_after_the_start_ranks_first():
    z = pd.DataFrame({"a": 0.0, "b": 0.0, "c": 0.0}, index=IDX)
    z.loc["2018-01-10":"2018-01-16", "b"] = -3.0
    z.loc["2018-01-10":"2018-01-16", "c"] = -1.0
    out = rank_sensors(z, pd.Series({"p1": pd.Timestamp("2018-01-10 04:00")}))
    assert list(out.index) == ["b", "c", "a"]
    assert out["b"] < out["c"] < 0


def test_only_the_window_after_the_start_counts():
    z = pd.DataFrame({"a": 0.0, "b": 0.0}, index=IDX)
    z.loc["2018-01-20":"2018-01-25", "a"] = -5.0  # after the 3-day window
    z.loc["2018-01-10":"2018-01-12", "b"] = -1.0  # inside it
    out = rank_sensors(z, pd.Series({"p1": pd.Timestamp("2018-01-10")}), days=3)
    assert out.index[0] == "b"


def test_leaks_with_no_z_in_their_window_are_skipped():
    z = pd.DataFrame({"a": 0.0, "b": 0.0}, index=IDX)
    z.iloc[:5] = np.nan
    z.loc["2018-01-15":"2018-01-21", "a"] = -2.0
    starts = pd.Series({"early": pd.Timestamp("2018-01-01"), "p1": pd.Timestamp("2018-01-15")})
    both = rank_sensors(z, starts, days=3)
    one = rank_sensors(z, starts[["p1"]], days=3)
    pd.testing.assert_series_equal(both, one)
