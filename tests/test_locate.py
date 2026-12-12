import pandas as pd

from ghostwater.localization.locate import predict_xy, top_sensors

XY = {"a": (0.0, 0.0), "b": (10.0, 0.0), "c": (0.0, 10.0), "d": (50.0, 50.0)}


def test_top_sensors_most_negative_first():
    z = pd.Series({"a": -1.0, "b": -3.0, "c": 0.5, "d": -2.0})
    assert top_sensors(z, k=2) == ["b", "d"]


def test_centroid_is_weighted_by_minus_z():
    z = pd.Series({"a": -1.0, "b": -3.0, "c": 1.0, "d": 1.0})
    assert predict_xy(z, XY, k=2) == (7.5, 0.0)


def test_none_when_nothing_is_negative():
    z = pd.Series({"a": 0.0, "b": 1.0, "c": 2.0, "d": 0.5})
    assert predict_xy(z, XY) is None


def test_sensors_absent_from_xy_are_ignored():
    z = pd.Series({"a": -1.0, "ghost": -9.0})
    assert predict_xy(z, XY) == (0.0, 0.0)
