import pandas as pd

from ghostwater.triage.severity import extra_night_flow, litres_per_day


def fake_flows(jump_day=None, days=40):
    idx = pd.date_range("2018-01-01", periods=days * 288, freq="5min")
    df = pd.DataFrame({"a": 10.0, "b": 5.0}, index=idx)
    if jump_day:
        df.loc[idx >= pd.Timestamp(jump_day), "a"] += 3.0
    return df


def test_litres_per_day_conversion():
    assert litres_per_day(1.0) == 24000.0
    assert litres_per_day(0.5) == 12000.0
    assert litres_per_day(0.0) == 0.0


def test_flat_flow_has_no_extra():
    extra = extra_night_flow(fake_flows()).dropna()
    assert (extra == 0).all()


def test_rise_is_measured_against_the_days_before():
    extra = extra_night_flow(fake_flows("2018-02-05"))
    assert extra.loc["2018-02-05"] == 3.0


def test_today_is_not_in_its_own_baseline():
    extra = extra_night_flow(fake_flows("2018-01-30"), win=28)
    assert extra.loc["2018-01-29"] == 0.0
    assert extra.loc["2018-01-30"] == 3.0
    assert extra.iloc[:28].isna().all()
