import numpy as np
import pandas as pd

from ghostwater.models.detector import detect, sensor_z


def fake_pressures(drop_from=None, drop_cols=()):
    idx = pd.date_range("2018-01-01", periods=60 * 288, freq="5min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {c: 50.0 + rng.normal(0, 0.05, len(idx)) for c in "abcdef"}, index=idx
    )
    if drop_from:
        hit = idx >= pd.Timestamp(drop_from)
        for c in drop_cols:
            df.loc[hit, c] -= 2.0
    return df


def test_no_alarm_before_the_baseline_is_ready():
    alarm = detect(fake_pressures())
    assert not alarm.iloc[:28].any()


def test_alarm_fires_after_two_sensors_drop():
    df = fake_pressures("2018-02-10", ("a", "b"))
    alarm = detect(df)
    assert alarm.loc["2018-02-10":"2018-02-20"].any()


def test_the_dropped_sensors_have_the_lowest_z():
    df = fake_pressures("2018-02-10", ("a", "b"))
    z = sensor_z(df).loc["2018-02-15"]
    assert set(z.nsmallest(2).index) == {"a", "b"}