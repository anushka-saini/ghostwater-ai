from ghostwater.data.leakdb import (
    label_events,
    leak_fraction,
    load_scenario,
    save_scenario,
)


def test_no_leak_gives_no_events():
    ev = label_events([0, 0, 0, 0])
    assert len(ev) == 0


def test_two_runs_give_two_events():
    ev = label_events([0, 1, 1, 0, 0, 1, 1, 1, 0])
    assert list(ev["start"]) == [1, 5]
    assert list(ev["end"]) == [2, 7]
    assert list(ev["steps"]) == [2, 3]
    assert list(ev["hours"]) == [1.0, 1.5]


def test_run_at_end_is_counted():
    ev = label_events([0, 0, 1, 1])
    assert list(ev["start"]) == [2]
    assert list(ev["end"]) == [3]
    assert list(ev["steps"]) == [2]


def test_run_at_start_is_counted():
    ev = label_events([1, 1, 0])
    assert list(ev["start"]) == [0]
    assert list(ev["steps"]) == [2]


def test_step_size_sets_hours():
    ev = label_events([1, 1, 1], step_min=5)
    assert ev.loc[0, "hours"] == 0.25


def test_fraction_matches_hand_count():
    assert leak_fraction([0, 1, 1, 0, 0, 1, 1, 1, 0, 0]) == 0.5
    assert leak_fraction([0, 0, 0]) == 0.0


def test_saved_scenario_reads_back_the_same(tmp_path):
    y = [0, 1, 1, 0, 0, 1, 1, 1, 0]
    path = tmp_path / "s.npz"
    save_scenario(path, y, sensors=24)
    y2, ev, sensors = load_scenario(path)
    assert list(y2) == y
    assert sensors == 24
    assert ev.equals(label_events(y))


def test_saved_scenario_without_leaks(tmp_path):
    path = tmp_path / "s.npz"
    save_scenario(path, [0, 0, 0], sensors=3)
    y2, ev, _ = load_scenario(path)
    assert list(y2) == [0, 0, 0]
    assert len(ev) == 0
