import pytest

from ghostwater.triage.priority import action, confidence, priority


def test_confidence_scales_and_caps():
    assert confidence(0) == 0.0
    assert confidence(2, full=4) == 0.5
    assert confidence(9, full=5) == 1.0


def test_priority_is_loss_times_conf_over_cost():
    assert priority(1000.0, 0.5, 2.0) == 250.0


def test_priority_rejects_bad_cost():
    with pytest.raises(ValueError):
        priority(1000.0, 0.5, 0)
    with pytest.raises(ValueError):
        priority(1000.0, 0.5, -1.0)


def test_action_levels_and_thresholds():
    assert action(20000.0, 0.8) == "dispatch"
    assert action(20000.0, 0.2) == "inspect"
    assert action(500.0, 0.8) == "inspect"
    assert action(500.0, 0.2) == "watch"
    assert action(500.0, 0.2, loss_high=100.0, conf_high=0.1) == "dispatch"
