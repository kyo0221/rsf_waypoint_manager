import os

import yaml

from rsf_waypoint_manager.utils.waypoint_data import save_waypoints


def test_save_through_symlink_writes_real_file_and_returns_its_path(tmp_path):
    # install/.../tsukuba_wp.yaml -> src/.../tsukuba_wp.yaml (symlink-install と同じ形)
    real = tmp_path / 'src' / 'wp.yaml'
    real.parent.mkdir()
    real.write_text('waypoints: []\n')
    link = tmp_path / 'install' / 'wp.yaml'
    link.parent.mkdir()
    link.symlink_to(real)

    saved = save_waypoints(str(link), [{'x': 1.0, 'y': 2.0, 'yaw': 0.0}])

    assert saved == os.path.realpath(real)
    assert os.path.islink(link)  # リンクは置き換えない
    assert yaml.safe_load(real.read_text()) == {'waypoints': [{'x': 1.0, 'y': 2.0, 'yaw': 0.0}]}


def test_save_plain_file_returns_its_path(tmp_path):
    path = tmp_path / 'wp.yaml'
    saved = save_waypoints(str(path), [])
    assert saved == os.path.realpath(path)
    assert yaml.safe_load(path.read_text()) == {'waypoints': []}
