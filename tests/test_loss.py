import pandas as pd

from ghostwater.evaluation.loss import compare, true_night_flow


def test_true_night_flow_sums_pipes_in_the_night_window():
    idx = pd.date_range("2018-01-01", periods=288, freq="5min")
    leaks = pd.DataFrame({"p1": 1.0, "p2": 2.0}, index=idx)
    leaks.loc[idx.hour == 12, "p1"] = 50.0  # daytime spike is ignored
    out = true_night_flow(leaks, 2, 4)
    assert out.loc["2018-01-01"] == 3.0


def test_compare_ratio_and_over_count():
    days = pd.date_range("2018-01-01", periods=3, freq="D")
    est = pd.Series([4.0, 1.0, 6.0], index=days)
    true = pd.Series([2.0, 2.0, 3.0], index=days)
    df, s = compare(est, true, days)
    assert list(df["ratio"]) == [2.0, 0.5, 2.0]
    assert s["median_ratio"] == 2.0
    assert s["over"] == 2


def test_compare_skips_ratio_when_nothing_leaks():
    days = pd.date_range("2018-01-01", periods=2, freq="D")
    est = pd.Series([5.0, 4.0], index=days)
    true = pd.Series([0.0, 2.0], index=days)
    df, s = compare(est, true, days)
    assert pd.isna(df["ratio"].iloc[0])
    assert s["ratio_days"] == 1
    assert s["over"] == 2


def test_compare_leaves_out_days_with_no_estimate():
    days = pd.date_range("2018-01-01", periods=3, freq="D")
    est = pd.Series([None, 3.0, 1.0], index=days)
    true = pd.Series([1.0, 1.0, 2.0], index=days)
    _, s = compare(est, true, days)
    assert s["days"] == 3
    assert s["scored"] == 2
    assert s["over"] == 1
