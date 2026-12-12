import pandas as pd

from ghostwater.features.residual import loo_residual


def test_residual_is_zero_when_all_sensors_move_together():
    idx = pd.date_range("2018-01-01", periods=3, freq="D")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, index=idx)
    assert (loo_residual(df).abs() < 1e-9).all().all()


def test_residual_isolates_one_sensor():
    idx = pd.date_range("2018-01-01", periods=2, freq="D")
    df = pd.DataFrame({"a": [1.0, 1.0], "b": [3.0, 3.0]}, index=idx)
    out = loo_residual(df)
    assert out["a"].iloc[0] == -2.0
    assert out["b"].iloc[0] == 2.0