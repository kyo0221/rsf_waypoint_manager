"""tsukuba_wp.yaml の profile の付け方の確認."""
import os

import yaml

WP_FILE = os.path.join(os.path.dirname(__file__), '..', 'waypoints', 'tsukuba_wp.yaml')


def load():
    with open(WP_FILE) as f:
        return yaml.safe_load(f)['waypoints']


def test_following_starts_at_wp10_not_wp9():
    """WP9 で止まり続けたので, 細い通路の追従は WP10 から. WP9 は既定 (確認走行区間の wide_road を引き継ぐ)"""
    w = load()
    assert 'profile' not in w[9]
    assert w[10].get('profile') == 'following_center'


def profile_at(w, k):
    """WP k へ向かう区間に効くプロファイル (k から逆にたどって最初に付いているもの)"""
    return next((w[i]['profile'] for i in range(k, -1, -1) if 'profile' in w[i]), 'default')


def test_pole_gates_on_wp105_to_108_use_poles_profile():
    """WP105->106 と WP107->108 のポールの門 (x 465, 484) も, 歩行者側へ回り込まず門の真ん中を通す. 門の後は road_edge_keep に戻す"""
    w = load()
    for k in (106, 107, 108):
        assert profile_at(w, k) == 'road_edge_keep_poles'
    assert profile_at(w, 109) == 'road_edge_keep'


def test_return_pole_gate_on_wp197_to_199_uses_poles_profile():
    """復路の WP197->199 のポールの門 (x 339.4) も歩行者側や北へ回り込まず門の間を通す"""
    w = load()
    for k in (198, 199):
        assert profile_at(w, k) == 'road_edge_keep_poles'
    assert profile_at(w, 200) == 'following'


def test_hotel_section_wp138_to_160_keeps_road_edge():
    """ホテル周辺 (WP138-160) は走行領域が狭く, はみ出しが失格に直結するので road_edge_keep で走る.
    朱色路側帯沿いの狭い所 (WP146-160) は追い越さずに追従する (road_edge_keep_following):
    人に道をふさがれたとき, その場で向きを変え続けたり植え込みの脇へ遠回りしたりせず, 後ろで待つ"""
    w = load()
    for k in range(138, 146):
        assert profile_at(w, k) == 'road_edge_keep'
    for k in range(146, 161):
        assert profile_at(w, k) == 'road_edge_keep_following'
    assert profile_at(w, 161) == 'road_edge_keep'


def test_hotel_section_wp138_to_160_uses_small_radius():
    """ホテル周辺 (WP138-160) は走行領域が狭いので, waypoint の半径を元 (1.3, 2.0m) の 2/3 にして経路の角を内側へ切らない"""
    w = load()
    assert {w[k]['radius'] for k in range(138, 161)} <= {0.87, 1.33}
HOTEL_JOG_CONES = [(416.6, -40.1), (421.1, -40.3), (427.0, -40.7)]  # 実走 bag の緑コーン (朱色路側帯の車道側の縁)


def test_hotel_jog_wp148_to_150_run_inside_vermilion_strip():
    """WP148-150 は朱色路側帯の中 (コーンの線より 0.5m 以上南) に置き, 走行禁止の境をコーンの線にできるようにする"""
    import numpy as np
    w = load()
    cx, cy = zip(*HOTEL_JOG_CONES)
    for k in (148, 149, 150):
        assert w[k]['y'] <= float(np.interp(w[k]['x'], cx, cy)) - 0.5


def test_waypoints_keep_clear_of_roadside_zones():
    """どの waypoint も朱色路側帯の走行禁止の多角形から 0.5m 以上離れている (経路そのものを塞がない)"""
    import math
    from rsf_waypoint_manager.yield_logic import load_zones, point_in_polygon
    zones = load_zones(os.path.join(os.path.dirname(WP_FILE), 'tsukuba_roadside_zones.yaml'))

    def dist(p, a, b):
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        t = max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / max((bx - ax) ** 2 + (by - ay) ** 2, 1e-9)))
        return math.hypot(ax + (bx - ax) * t - p[0], ay + (by - ay) * t - p[1])
    for w in load():
        p = (w['x'], w['y'])
        for z in zones:
            pts = z['points']
            assert not point_in_polygon(p, pts)
            assert min(dist(p, pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))) >= 0.5


def test_signal_crosswalks_use_wide_road_and_road_edge_keep_after():
    """信号の横断歩道 (往路 WP88->89, 復路 WP202->203) は道幅があるので global の障害物層を戻し (wide_road),
    正面から来て止まった相手を経路ごと避ける. 渡った後は waypoint を減らす前 (c6cc785) と同じ road_edge_keep"""
    w = load()
    assert profile_at(w, 88) == 'following'  # 信号待ちの列までは追従
    assert profile_at(w, 89) == 'wide_road'
    for k in (90, 91, 92):
        assert profile_at(w, k) == 'road_edge_keep'
    assert profile_at(w, 201) == 'following'
    assert profile_at(w, 202) == 'road_edge_keep'
    assert profile_at(w, 203) == 'wide_road'
    for k in range(204, 221):
        assert profile_at(w, k) == 'road_edge_keep'


def test_return_last_stretch_from_wp221_uses_wide_road():
    """復路の終盤 (WP221-238) は waypoint を減らす前と同じく wide_road (遅いロボットを追い越す)"""
    w = load()
    for k in range(221, 239):
        assert profile_at(w, k) == 'wide_road'
    assert profile_at(w, 239) == 'default'



def test_return_s3_wp188_to_199_uses_poles_profile_like_outbound():
    """復路の S3 (WP188-199) にも往路と同じくポールの門 (空き約 1.0m) が並ぶ (WP188->189, 190->191, 191->192, 192->193, 194->195,
    196->197, 198->199). road_edge_keep (global の余白 0.25) だと門に経路を引けず, 門の列の外 (経路から 1.3〜1.8m) を走る.
    往路 (WP93-108) と同じ road_edge_keep_poles にする"""
    w = load()
    for k in range(189, 200):
        assert profile_at(w, k) == 'road_edge_keep_poles'
    assert profile_at(w, 200) == 'following'


def test_wp140_to_168_are_not_skipped_when_blocked():
    w = load()
    assert [k for k, x in enumerate(w) if x.get('no_skip')] == list(range(140, 169))
