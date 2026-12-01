import pytest

from rsf_waypoint_manager.yield_logic import backup_distance


def slip_backup(last, now, xy):
    return backup_distance(last, now, xy, step=0.3, limit=0.9, near=2.0)


def test_slip_backup_grows_at_the_same_place_and_never_gives_up():
    last, dists = None, []
    for i in range(5):
        d, last = slip_backup(last, 10.0 * i, (0.5 * (i % 2), 0.0))
        dists.append(d)
    assert dists == pytest.approx([0.3, 0.6, 0.9, 0.9, 0.9])


def test_slip_backup_resets_elsewhere_or_later():
    _, last = slip_backup(None, 0.0, (0.0, 0.0))
    assert slip_backup(last, 5.0, (5.0, 0.0))[0] == pytest.approx(0.3)
    assert slip_backup(last, 100.0, (0.0, 0.0))[0] == pytest.approx(0.3)
