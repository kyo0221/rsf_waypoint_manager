"""global 用芝生マスク (tsukuba_grass_center.pgm) の確認: WP10-11 の通路の谷は中央より進行方向の右 (山側) へずれ, 他の区間と芝生は元のまま."""
import os
import sys

import numpy as np
import yaml

CONFIG = os.path.join(os.path.dirname(__file__), '..', '..', 'rsf_navigation_executor', 'config')
WAYPOINTS = os.path.join(os.path.dirname(__file__), '..', 'waypoints', 'tsukuba_wp.yaml')
SCRIPTS = os.path.join(os.path.dirname(__file__), '..', '..', 'rsf_navigation_executor', 'scripts')
RES, OX, OY = 0.2, -80.0, -10.0

sys.path.insert(0, SCRIPTS)
from add_center_ramp import center_ramp, route_side, section_cells  # noqa: E402


def read_pgm(name):
    data = open(os.path.join(CONFIG, name), 'rb').read()
    fields = data.split(maxsplit=4)
    w, h = int(fields[1]), int(fields[2])
    return np.flipud(np.frombuffer(fields[4], dtype=np.uint8)[:w * h].reshape(h, w)).astype(int)


def test_global_mask_points_to_center_pgm():
    assert yaml.safe_load(open(os.path.join(CONFIG, 'tsukuba_grass.yaml')))['image'] == 'tsukuba_grass_center.pgm'
    assert yaml.safe_load(open(os.path.join(CONFIG, 'tsukuba_grass_soft.yaml')))['image'] == 'tsukuba_grass.pgm'


def corridor_profile(center, p, q):
    """WP p と q の中点の列で, 通路 (芝生の間) の断面を行の小さい側から返す"""
    w = yaml.safe_load(open(WAYPOINTS))['waypoints']
    col = int(((w[p]['x'] + w[q]['x']) / 2.0 - OX) / RES)
    row = int(((w[p]['y'] + w[q]['y']) / 2.0 - OY) / RES)
    up = next(r for r in range(row, row + 40) if center[r, col] >= 100)
    down = next(r for r in range(row, row - 40, -1) if center[r, col] >= 100)
    return center[down + 1:up, col]


def valley_offset(profile):
    """谷 (最小値) の位置の通路中央からのずれ [セル]. 行の大きい側 (北) が正"""
    return np.flatnonzero(profile == profile.min()).mean() - (len(profile) - 1) / 2.0


def test_wp10_to_wp11_valley_is_shifted_to_the_right_of_the_route():
    base, center = read_pgm('tsukuba_grass.pgm'), read_pgm('tsukuba_grass_center.pgm')
    assert (center >= base).all()
    assert (center[base >= 100] == 100).all()
    assert (center < 100).sum() == (base < 100).sum()  # 芝生は増やさない
    profile = corridor_profile(center, 10, 11)
    assert profile.min() < profile[0] and profile.min() < profile[-1]
    assert 1 <= valley_offset(profile) <= 3  # 西向きの区間なので右 = 北 (行が大きい側) へ 0.2-0.6m


def test_wp11_to_wp12_corner_valley_is_not_shifted():
    profile = corridor_profile(read_pgm('tsukuba_grass_center.pgm'), 11, 12)
    assert abs(valley_offset(profile)) <= 1


def band_world(route_pts):
    """y=48 以下と y=52 以上が芝生の人工マップと, route_pts の折れ線に対する左右 / 区間のセル"""
    occ = np.zeros((650, 950), dtype=np.uint8)
    occ[:290], occ[310:] = 100, 100
    return occ, route_side(route_pts, occ.shape), section_cells(route_pts, 0, 0, 0, occ.shape)


def artificial_valley(route_pts, shift):
    occ, side, section = band_world(route_pts)
    out = center_ramp(occ, section, side=side, shift=shift, shift_section=section)
    col = int((15.0 - OX) / RES)
    return valley_offset(out[291:310, col].astype(int))


def test_valley_is_centered_without_shift():
    assert abs(artificial_valley([(0.0, 50.0), (30.0, 50.0)], 0.0)) <= 0.5


def test_valley_moves_to_the_right_of_the_route_by_shift():
    assert -2.5 <= artificial_valley([(0.0, 50.0), (30.0, 50.0)], 0.4) <= -1.5  # 東向きの右 = 南 (行が小さい側)


def test_valley_moves_the_other_way_when_the_route_is_reversed():
    assert 1.5 <= artificial_valley([(30.0, 50.0), (0.0, 50.0)], 0.4) <= 2.5


def test_negative_shift_moves_to_the_left():
    assert 1.5 <= artificial_valley([(0.0, 50.0), (30.0, 50.0)], -0.4) <= 2.5


def test_shift_zero_equals_unsided_ramp():
    occ, side, section = band_world([(0.0, 50.0), (30.0, 50.0)])
    assert (center_ramp(occ, section) == center_ramp(occ, section, side=side)).all()
