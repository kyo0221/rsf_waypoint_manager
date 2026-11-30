"""tsudanuma_wp.yaml の検証."""
import os

import numpy as np
import yaml
from PIL import Image

HERE = os.path.dirname(__file__)
WP_FILE = os.path.join(HERE, '..', 'waypoints', 'tsudanuma_wp.yaml')
CFG = os.path.join(HERE, '..', '..', 'rsf_navigation_executor', 'config')


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)['waypoints']


def test_count_and_keys():
    w = load(WP_FILE)
    assert len(w) == 342
    for p in w:
        for k in ('x', 'y', 'yaw', 'radius', 'stop'):
            assert k in p


def test_profiles_exist():
    with open(os.path.join(CFG, 'nav_profiles.yaml')) as f:
        profiles = yaml.safe_load(f)['profiles']
    for p in load(WP_FILE):
        if 'profile' in p:
            assert p['profile'] in profiles


def test_waypoints_in_free_space_with_clearance():
    with open(os.path.join(CFG, 'tsudanuma.yaml')) as f:
        m = yaml.safe_load(f)
    img = np.array(Image.open(os.path.join(CFG, m['image'])))
    res = m['resolution']
    ox, oy = m['origin'][0], m['origin'][1]
    h = img.shape[0]
    occ = np.argwhere(img < 100)
    occ_xy = np.stack([ox + (occ[:, 1] + 0.5) * res, oy + (h - 1 - occ[:, 0] + 0.5) * res], axis=1)
    for i, p in enumerate(load(WP_FILE)):
        col = int((p['x'] - ox) / res)
        row = h - 1 - int((p['y'] - oy) / res)
        assert 0 <= row < h and 0 <= col < img.shape[1], i
        assert img[row, col] >= 100, f'WP{i} が占有セル上'
        d = np.hypot(occ_xy[:, 0] - p['x'], occ_xy[:, 1] - p['y']).min()
        assert d >= 0.6, f'WP{i} は占有まで {d:.2f} m'


def test_profiles_follow_road_width():
    """つくばの使い分けを道幅で割り当てる: 広い道は wide_road, 中幅は default, 歩道は road_edge_keep, 植え込みの間は narrow"""
    w = load(WP_FILE)
    starts = {i: p['profile'] for i, p in enumerate(w) if 'profile' in p}
    assert starts == {
        0: 'wide_road', 13: 'road_edge_keep', 33: 'default', 51: 'wide_road', 91: 'default', 152: 'narrow',
        156: 'road_edge_keep', 185: 'wide_road', 198: 'road_edge_keep', 230: 'wide_road', 243: 'road_edge_keep',
        255: 'wide_road', 273: 'speed_down_following', 281: 'default', 306: 'road_edge_keep'}
    assert [i for i, p in enumerate(w) if p['stop']] == [279]
