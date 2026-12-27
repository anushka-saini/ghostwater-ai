import math

from ghostwater.evaluation.protocols import (
    adjust,
    event_level,
    point_adjusted,
    pointwise,
)

#        0  1  2  3  4  5  6  7  8  9
TRUE = [0, 1, 1, 1, 1, 0, 0, 1, 1, 0]
PRED = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]


def test_pointwise_hand_counts():
    # tp 1 (index 2), fp 1 (index 6), fn 5, tn 3
    s = pointwise(PRED, TRUE)
    assert s["accuracy"] == 4 / 10
    assert s["precision"] == 1 / 2
    assert s["recall"] == 1 / 6
    assert s["f1"] == 2 / 8


def test_adjust_fills_only_events_that_were_hit():
    assert list(adjust(PRED, TRUE)) == [0, 1, 1, 1, 1, 0, 1, 0, 0, 0]


def test_point_adjusted_beats_pointwise_on_the_same_prediction():
    pw = pointwise(PRED, TRUE)
    pa = point_adjusted(PRED, TRUE)
    # after adjustment: tp 4, fp 1, fn 2, tn 3
    assert pa["recall"] == 4 / 6
    assert pa["f1"] == 8 / 11
    assert pa["recall"] > pw["recall"]
    assert pa["f1"] > pw["f1"]
    assert pa["accuracy"] > pw["accuracy"]


def test_one_flag_in_a_long_event_gives_near_perfect_adjusted_recall():
    y_true = [0] * 10 + [1] * 1000 + [0] * 10
    y_pred = [0] * len(y_true)
    y_pred[500] = 1
    assert pointwise(y_pred, y_true)["recall"] == 1 / 1000
    pa = point_adjusted(y_pred, y_true)
    assert pa["recall"] == 1.0
    assert pa["precision"] == 1.0


def test_event_level_counts_hits_misses_and_false_runs():
    assert event_level(PRED, TRUE) == {"detected": 1, "missed": 1, "false_runs": 1}


def test_a_run_overlapping_an_event_is_not_a_false_run():
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 1, 0, 0]
    assert event_level(y_pred, y_true) == {"detected": 1, "missed": 0, "false_runs": 0}


def test_no_predictions_leave_precision_undefined():
    s = pointwise([0, 0, 0, 0], [0, 1, 1, 0])
    assert math.isnan(s["precision"])
    assert s["recall"] == 0.0
    assert s["f1"] == 0.0
    assert event_level([0, 0, 0, 0], [0, 1, 1, 0]) == {
        "detected": 0,
        "missed": 1,
        "false_runs": 0,
    }
