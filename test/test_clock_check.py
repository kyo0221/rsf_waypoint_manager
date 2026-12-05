from rsf_waypoint_manager.utils.clock_check import ClockOffset


def test_no_data_is_not_a_problem():
    assert ClockOffset(0.15).problem(100.0) is None


def test_synced_clock_passes():
    check = ClockOffset(0.15)
    for i in range(5):
        check.add(100.0 + i, 100.0 + i - 0.02)
    assert check.problem(104.5) is None


def test_pc_clock_ahead_is_reported():
    check = ClockOffset(0.15)
    for i in range(5):
        check.add(100.0 + i, 100.0 + i - 0.36 - 0.01 * i)
    assert abs(check.offset(104.5) - 0.36) < 1e-6
    assert '+0.36' in check.problem(104.5)


def test_pc_clock_behind_is_reported():
    check = ClockOffset(0.15)
    check.add(100.0, 100.5)
    assert '-0.50' in check.problem(100.1)


def test_one_late_message_does_not_trip():
    check = ClockOffset(0.15)
    check.add(100.0, 99.98)
    check.add(101.4, 101.0)
    assert check.problem(101.5) is None


def test_stale_data_is_ignored():
    check = ClockOffset(0.15)
    check.add(100.0, 99.5)
    assert check.problem(110.0) is None


def test_zero_limit_disables():
    check = ClockOffset(0.0)
    check.add(100.0, 99.0)
    assert check.problem(100.1) is None
