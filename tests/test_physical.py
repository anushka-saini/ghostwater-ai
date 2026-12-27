import numpy as np
import pandas as pd

from ghostwater.models.physical import centred, detect_drop, sensor_drop


def fake_pressures(drop_from=None, drop_cols=(), metres=2.0):
    idx = pd.date_range("2018-01-01", periods=60 * 288, freq="5min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {c: 50.0 + rng.normal(0, 0.05, len(idx)) for c in "abcdef"}, index=idx
    )
    if drop_from:
        hit = idx >= pd.Timestamp(drop_from)
        for c in drop_cols:
            df.loc[hit, c] -= metres
    return df


def test_centred_is_nan_until_the_window_is_full():
    idx = pd.date_range("2018-01-01", periods=10, freq="D")
    out = centred(pd.Series(5.0, index=idx), win=4)
    assert out.iloc[:4].isna().all()
    assert (out.iloc[4:] == 0.0).all()


def test_a_known_drop_comes_out_in_metres():
    df = fake_pressures("2018-02-10", ("a",), metres=2.0)
    drop = sensor_drop(df).loc["2018-02-15", "a"]
    assert abs(drop - (-2.0)) < 0.05


def test_detect_drop_fires_after_two_sensors_drop_and_not_before():
    df = fake_pressures("2018-02-10", ("a", "b"))
    alarm = detect_drop(df, h=1.0)
    assert not alarm.loc[:"2018-02-09"].any()
    assert alarm.loc["2018-02-10":"2018-02-20"].any()
