import math

from rsf_waypoint_manager.utils.zone_mask import polyline_to_zones, rasterize_zones


def square(x0, y0, size, name='s'):
    return {'name': name, 'type': 'roadway',
            'points': [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]]}


def test_rasterize_single_square():
    ox, oy, w, h, data = rasterize_zones([square(10.0, 20.0, 2.0)], 0.1, 1.0, 100)
    assert (ox, oy) == (9.0, 19.0)
    assert (w, h) == (40, 40)
    assert len(data) == w * h
    assert sum(1 for v in data if v == 100) == 400
    assert set(data) == {0, 100}
    # 行優先: セル (col, row) の中心が多角形の内側
    assert data[15 * w + 15] == 100  # (10.55, 20.55)
    assert data[5 * w + 5] == 0


def test_rasterize_two_polygons_bounding_box():
    ox, oy, w, h, data = rasterize_zones([square(0.0, 0.0, 1.0), square(5.0, 3.0, 1.0)], 0.5, 0.5, 80)
    assert (ox, oy) == (-0.5, -0.5)
    assert (w, h) == (14, 10)
    assert sum(1 for v in data if v == 80) == 8


def test_rasterize_empty():
    assert rasterize_zones([], 0.1, 1.0, 100) == (0.0, 0.0, 1, 1, [0])


def seg_cross(a, b, c, d):
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def test_polyline_to_zones_goes_opposite_to_route():
    route = [(float(x), 0.0) for x in range(0, 11)]
    zones = polyline_to_zones([(0.0, 3.0), (5.0, 3.0), (10.0, 3.0)], route, 2.0, 'rs')
    assert [z['name'] for z in zones] == ['rs_0', 'rs_1']
    for z in zones:
        assert z['type'] == 'roadway' and len(z['points']) == 4
        ys = [p[1] for p in z['points']]
        assert min(ys) >= 3.0 - 1e-9 and math.isclose(max(ys), 5.0)  # 経路 (y=0) と反対の +y 側
    # 反対側の経路でも逆向きに出る
    zones = polyline_to_zones([(0.0, -3.0), (10.0, -3.0)], route, 2.0, 'rs')
    assert math.isclose(min(p[1] for p in zones[0]['points']), -5.0)
    assert max(p[1] for p in zones[0]['points']) <= -3.0 + 1e-9


def test_polyline_to_zones_does_not_cross_route():
    route = [(float(x), 0.0) for x in range(0, 11)]
    zones = polyline_to_zones([(0.0, 3.0), (5.0, 3.0)], route, 2.0, 'rs')
    pts = zones[0]['points']
    for i in range(4):
        for j in range(len(route) - 1):
            assert not seg_cross(pts[i], pts[(i + 1) % 4], route[j], route[j + 1])


def test_polyline_to_zones_side_uses_nearest_point_on_route_not_vertex():
    """WP の間隔が粗くても, 急な短い区間を経路と反対側へ広げる (最寄りの頂点でなく経路の線上の最寄り点で向きを決める)"""
    from rsf_waypoint_manager.utils.zone_mask import polyline_to_zones
    zones = polyline_to_zones([(4.0, 1.0), (4.2, 1.5)], [(0.0, 0.0), (10.0, 0.0)], 2.0, 'z')
    outer = zones[0]['points'][2:]
    assert all(p[1] > 1.0 for p in outer)


def cell_value(ox, oy, w, data, x, y, res):
    return data[int((y - oy) / res) * w + int((x - ox) / res)]


def test_band_disabled_by_default_keeps_old_output():
    zones = [square(10.0, 20.0, 2.0)]
    assert rasterize_zones(zones, 0.1, 1.0, 100) == rasterize_zones(zones, 0.1, 1.0, 100, band_width=0.0)


def test_band_outside_zone_is_max_within_core_and_decays_to_zero():
    # 正方形 x 10..12. 右の縁 x=12 から外へ: 0.45m までは band_value, 1.0m で 0 へ直線で下がる
    res = 0.05
    ox, oy, w, h, data = rasterize_zones([square(10.0, 20.0, 2.0)], res, 1.0, 100,
                                         band_width=1.0, band_core=0.45, band_value=98)
    v = lambda x: cell_value(ox, oy, w, data, x, 21.0, res)
    assert v(11.0) == 100                      # 中は従来どおり
    assert v(12.0 + 0.025) == 98               # 縁のすぐ外
    assert v(12.0 + 0.425) == 98               # core の内側
    mid = v(12.0 + 0.725)                      # core と width の中間付近
    assert 40 <= mid <= 58
    assert v(12.0 + 0.975) <= 5


def test_band_value_decreases_monotonically_away_from_zone():
    res = 0.05
    ox, oy, w, h, data = rasterize_zones([square(10.0, 20.0, 2.0)], res, 1.0, 100,
                                         band_width=1.0, band_core=0.45, band_value=98)
    vals = [cell_value(ox, oy, w, data, 12.0 + 0.025 + k * res, 21.0, res) for k in range(20)]  # 縁から 0.975m まで
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert vals[0] == 98 and vals[-1] < 10


def test_band_grid_extends_to_cover_band_even_with_small_margin():
    ox, oy, w, h, data = rasterize_zones([square(10.0, 20.0, 2.0)], 0.1, 0.2, 100,
                                         band_width=1.0, band_core=0.45, band_value=98)
    assert ox <= 9.0 + 1e-9 and oy <= 19.0 + 1e-9
    assert ox + w * 0.1 >= 13.0 - 1e-9 and oy + h * 0.1 >= 23.0 - 1e-9


def test_band_takes_max_where_two_zones_bands_overlap_and_never_overwrites_zone():
    res = 0.1
    zones = [square(0.0, 0.0, 1.0, 'a'), square(1.6, 0.0, 1.0, 'b')]  # 隙間 0.6m
    ox, oy, w, h, data = rasterize_zones(zones, res, 1.0, 100, band_width=1.0, band_core=0.45, band_value=98)
    assert cell_value(ox, oy, w, data, 0.5, 0.5, res) == 100
    assert cell_value(ox, oy, w, data, 2.1, 0.5, res) == 100
    assert cell_value(ox, oy, w, data, 1.3, 0.5, res) == 98  # 両方の縁から 0.25-0.35m


def test_band_hard_part_near_edge_blocks_planner_center():
    # 縁から band_hard[m] までは band_hard_value (99 -> cost 253: SmacPlanner2D の中心で通れない). その外は従来の帯
    res = 0.05
    ox, oy, w, h, data = rasterize_zones([square(10.0, 20.0, 2.0)], res, 1.0, 100,
                                         band_width=1.0, band_core=0.45, band_value=98, band_hard=0.33, band_hard_value=99)
    v = lambda x: cell_value(ox, oy, w, data, x, 21.0, res)
    assert v(11.0) == 100
    assert v(12.0 + 0.025) == 99
    assert v(12.0 + 0.275) == 99
    assert v(12.0 + 0.425) == 98   # 硬い所の外は core の値
    assert v(12.0 + 0.975) <= 5


def test_band_hard_disabled_by_default():
    zones = [square(10.0, 20.0, 2.0)]
    kw = dict(band_width=1.0, band_core=0.45, band_value=98)
    assert rasterize_zones(zones, 0.1, 1.0, 100, **kw) == rasterize_zones(zones, 0.1, 1.0, 100, band_hard=0.0, **kw)


def test_launch_keeps_robot_out_of_vermilion_zones():
    """朱色 (失格) は local でも禁止 (soft_value 100: MPPI が詰まっても通らない).
    global は縁から 0.42m を禁止にして, 経路の中心を車体の半幅 + local の余白 (0.26 + 0.15) より縁に近づけない
    (近いと local の禁止に足跡が触れて動けなくなる)"""
    import os
    src = open(os.path.join(os.path.dirname(__file__), '..', 'launch', 'waypoint_navigation.launch.py')).read()
    assert "'soft_value': 100," in src
    assert "'band_hard': 0.42," in src
    assert "'band_hard_value': 100," in src

