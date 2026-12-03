import pandas as pd

from ghostwater.models.baselines import any_cusum, cusum_down, robust_z


def test_robust_z_flags_a_drop_and_waits_for_history():
    vals = [10 + 0.1 * (i % 2) for i in range(40)] + [8.0]
    x = pd.Series(vals, index=pd.date_range("2018-01-01", periods=41, freq="D"))
    z = robust_z(x, win=28)
    assert z.iloc[:28].isna().all()
    assert z.iloc[-1] < -10


def test_robust_z_is_nan_for_a_flat_sensor():
    x = pd.Series(5.0, index=pd.date_range("2018-01-01", periods=40, freq="D"))
    assert robust_z(x).isna().all()


def test_cusum_alarms_on_sustained_drop_only():
    idx = pd.date_range("2018-01-01", periods=10, freq="D")
    flat = cusum_down(pd.Series(0.0, index=idx))
    drop = cusum_down(pd.Series(-2.0, index=idx), k=0.5, h=5.0)
    assert not flat.any()
    assert drop.iloc[3] and not drop.iloc[:3].any()


def test_any_cusum_flags_the_column_that_changes():
    idx = pd.date_range("2018-01-01", periods=10, freq="D")
    z = pd.DataFrame({"a": 0.0, "b": -2.0}, index=idx)
    assert any_cusum(z).iloc[3]
    assert not any_cusum(z[["a"]]).any()
    up = pd.DataFrame({"f": 2.0}, index=idx)  # flows rise when a leak starts
    assert any_cusum(up, sign=-1.0).iloc[3]

def test_cusum_count_counts_alarming_columns():
    idx = pd.date_range("2018-01-01", periods=10, freq="D")
    z = pd.DataFrame({"a": -2.0, "b": -2.0, "c": 0.0}, index=idx)
    from ghostwater.models.baselines import cusum_count

    assert cusum_count(z).iloc[3] == 2