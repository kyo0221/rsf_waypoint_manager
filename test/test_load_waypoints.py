from rsf_waypoint_manager.utils.waypoint_data import load_waypoints


def test_no_skip_is_kept_only_when_true(tmp_path):
    path = tmp_path / 'wp.yaml'
    path.write_text('waypoints:\n- {x: 0, y: 0, no_skip: true}\n- {x: 1, y: 0, no_skip: false}\n- {x: 2, y: 0}\n')
    w = load_waypoints(str(path))
    assert w[0]['no_skip'] is True
    assert 'no_skip' not in w[1] and 'no_skip' not in w[2]
