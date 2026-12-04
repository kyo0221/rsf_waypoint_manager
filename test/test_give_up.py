from rsf_waypoint_manager.utils.navigation_system import WaypointSystem


def make(waypoints, max_failures=2):
    system = object.__new__(WaypointSystem)
    system.waypoints = waypoints
    system.max_failures = max_failures
    return system


def test_gives_up_ordinary_waypoint_after_max_failures():
    system = make([{'stop': False}, {'stop': False}])
    assert not system.can_give_up(0, 1)
    assert system.can_give_up(0, 2)


def test_never_gives_up_no_skip_waypoint():
    system = make([{'stop': False, 'no_skip': True}, {'stop': False}])
    assert not system.can_give_up(0, 10)
