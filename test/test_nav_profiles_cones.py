"""待機列の後ろで止まるプロファイルが, 歩道のコーン列 (経路の横 0.7-1.0m, 直径 0.36m) で止まり続けない設定になっているか"""
import os

import yaml

PROFILES = os.path.join(os.path.dirname(__file__), '..', '..', 'rsf_navigation_executor', 'config', 'nav_profiles.yaml')
CONE_BLOB = 0.45  # costmap 上のコーンの塊の大きさ (0.05m 格子で 9 セル)


def queue_guard(name):
    return yaml.safe_load(open(PROFILES))['profiles'][name]['parameters']['/queue_guard']


def test_queue_profiles_ignore_cones_but_count_people():
    for name in ('following', 'signal_queue', 'speed_down_following'):
        qg = queue_guard(name)
        assert qg['enabled']
        assert qg['min_object_size'] > CONE_BLOB, name
        assert 0.7 < qg['tall_span'] <= 0.8, name  # 点の縦の幅: コーン (0.7m) は越え, 0.2m 上り坂の人 (0.8m) は入る


def test_signal_queue_looks_only_at_the_waypoint_line():
    """信号前の列は waypoint の線上に並ぶ. 横のコーン列 (経路の横 0.7m 以上, 表面は 0.52m 以上) は検出幅の外"""
    qg = queue_guard('signal_queue')
    assert qg['use_route']
    assert qg['half_width'] < 0.7 - 0.18
    assert qg['half_width'] >= 0.4  # 線上に並ぶ人 (半径 0.25) が少しずれても拾う


def test_following_center_local_costmap_has_no_footprint_padding():
    """芝生の縁の物体と柱の隙間 (約 1.4m) で止まりかけないよう, local costmap の足跡の余白を 0 にする"""
    local = yaml.safe_load(open(PROFILES))['profiles']['following_center']['parameters']['/local_costmap/local_costmap']
    assert local['footprint_padding'] == 0.0
    assert local['inflation_layer.inflation_radius'] == 0.5
    assert local['inflation_layer.cost_scaling_factor'] == 6.0


def test_poles_profile_local_costmap_has_no_footprint_padding():
    """ポールの門 (空き約 0.9m) へ斜めに入っても MPPI の全軌道が衝突扱いにならないよう, local costmap の足跡の余白を 0 にする"""
    p = yaml.safe_load(open(PROFILES))['profiles']['road_edge_keep_poles']['parameters']
    # 0.0 だと S3 で対向ロボットの脇を 0.05m まで寄って抜ける. 0.08 でも門は通れ (S3 の通過時間は同じ), 脇の間隔は 0.15m 以上になる
    assert p['/local_costmap/local_costmap']['footprint_padding'] == 0.08
    assert p['/global_costmap/global_costmap']['footprint_padding'] == 0.22


def test_signal_queue_uses_small_static_margin():
    """信号の停止線は植え込み等の固定物に近い. 既定の 0.5m だと停止線に並ぶ人やロボットまで固定物とみなして列を見落とし,
    列の横の隙間へ入り込んで動けなくなる (詰まりの後退で列の後ろへ下がる) ので, 列を見る間は 0.2m にする"""
    q = yaml.safe_load(open(PROFILES))['profiles']['signal_queue']['parameters']['/queue_guard']
    assert q['static_margin'] == 0.2



def test_signal_queue_allows_waiting_in_queue():
    """停止点の手前の列で待つのは意図した停止なので, progress checker (既定 10 秒) で失敗にしない (失敗すると BT の待機 15 秒が入る)"""
    c = yaml.safe_load(open(PROFILES))['profiles']['signal_queue']['parameters']['/controller_server']
    assert c['progress_checker.movement_time_allowance'] == 180.0
