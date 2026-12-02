import pytest
from rsf_waypoint_manager.guard_factor import (
    EventHold, build_factor, hex_to_rgba, none_factor, queue_specs, select_factor, speed_limit_value, yield_specs)

KEYS = {'state', 'distance', 'speed_limit', 'crossing', 'target_index'}


def test_none_factor_has_all_keys_and_level_zero():
    f = none_factor('yield_guard')
    assert f['name'] == 'yield_guard' and f['level'] == 0 and f['message'] == ''
    assert set(f['values']) == KEYS
    assert f['values'] == {'state': 'none', 'distance': '', 'speed_limit': '', 'crossing': 'false', 'target_index': ''}


def test_build_factor_formats_and_levels():
    f = build_factor('yield_guard', 'following', 'following leader at 3.2 m', distance=3.24, speed_limit=0.5)
    assert f['level'] == 1
    assert f['values']['distance'] == '3.2' and f['values']['speed_limit'] == '0.50'
    assert build_factor('yield_guard', 'backing_up', 'backing up 0.8 m', distance=0.8)['level'] == 2
    assert build_factor('yield_guard', 'slip_recovery', 'x')['level'] == 2
    assert build_factor('yield_guard', 'skip', 'x', target_index='88->89')['values']['target_index'] == '88->89'
    assert build_factor('queue_guard', 'queue', 'q', speed_limit=0.0)['values']['speed_limit'] == '0.00'


def test_message_truncated_to_60():
    assert len(build_factor('yield_guard', 'waiting', 'a' * 100)['message']) == 60


def test_speed_limit_value_only_when_below_normal():
    assert speed_limit_value(0.5, 1.0) == 0.5
    assert speed_limit_value(0.0, 1.0) == 0.0
    assert speed_limit_value(1.0, 1.0) is None
    assert speed_limit_value(None, 1.0) is None


def test_select_priority():
    name = 'yield_guard'
    follow = build_factor(name, 'following', 'f')
    skip = build_factor(name, 'skip', 's')
    wait = build_factor(name, 'waiting', 'w')
    back = build_factor(name, 'backing_up', 'b')
    slip = build_factor(name, 'slip_recovery', 'sl')
    assert select_factor(name, False, [follow, skip, wait, back, slip])['values']['state'] == 'backing_up'
    assert select_factor(name, False, [follow, skip, wait, slip])['values']['state'] == 'slip_recovery'
    assert select_factor(name, False, [follow, skip, wait])['values']['state'] == 'waiting'
    assert select_factor(name, False, [follow, skip])['values']['state'] == 'skip'
    assert select_factor(name, False, [follow])['values']['state'] == 'following'
    assert select_factor(name, False, [])['values']['state'] == 'none'
    for s in ('pausing', 'yielding', 'waiting'):
        assert select_factor(name, False, [follow, build_factor(name, s, 'x')])['values']['state'] == s


def test_select_applies_current_crossing():
    f = build_factor('yield_guard', 'skip', 's', crossing=False)
    assert select_factor('yield_guard', True, [f])['values']['crossing'] == 'true'
    assert select_factor('yield_guard', True, [])['values']['crossing'] == 'true'
    assert f['values']['crossing'] == 'false'  # 元は変えない


def test_event_hold_keeps_for_two_seconds():
    hold = EventHold(2.0)
    skip = build_factor('yield_guard', 'skip', 'skip WP 88 -> 89', target_index='88->89')
    assert hold.active(0.0) == []
    hold.hold(10.0, skip)
    assert hold.active(10.0) == [skip]
    assert hold.active(11.9) == [skip]
    assert hold.active(12.1) == []


def test_event_hold_keeps_one_per_state():
    hold = EventHold(2.0)
    hold.hold(0.0, build_factor('yield_guard', 'skip', 'a'))
    hold.hold(1.0, build_factor('yield_guard', 'skip', 'b'))
    hold.hold(1.0, build_factor('yield_guard', 'slip_recovery', 'c'))
    msgs = sorted(f['message'] for f in hold.active(1.5))
    assert msgs == ['b', 'c']
    assert [f['message'] for f in hold.active(3.5)] == []


def test_hex_to_rgba():
    r, g, b, a = hex_to_rgba('#F0BC8B', 0.6)
    assert (round(r * 255), round(g * 255), round(b * 255), a) == (0xF0, 0xBC, 0x8B, 0.6)


def test_yield_specs_empty_when_no_target():
    assert yield_specs(None, None, None) == []


def test_yield_specs_leader_and_oncoming_and_refuge():
    specs = yield_specs((1.0, 2.0, 3.24), (5.0, 6.0, 4.1), (7.0, 8.0))
    by = {(s['ns'], s['id']): s for s in specs}
    leader, label = by[('leader', 0)], by[('leader', 1)]
    assert leader['shape'] == 'cube' and (leader['x'], leader['y']) == (1.0, 2.0)
    assert leader['scale'] == (0.6, 0.6, 1.2) and leader['rgba'][3] == 0.9
    assert leader['z'] == pytest.approx(0.9)
    assert label['shape'] == 'text' and label['text'] == 'leader 3.2 m' and label['scale'][2] == 0.6
    assert label['z'] == 2.6 and label['rgba'] == hex_to_rgba('#F0BC8B', 1.0)
    # 真上から見たとき板が本体を隠さないよう, ラベルと板は本体の +y 側 1.0m にずらす
    assert (label['x'], label['y']) == (1.0, 3.0)
    plate = by[('leader', 2)]
    assert plate['shape'] == 'cube' and (plate['x'], plate['y'], plate['z']) == (1.0, 3.0, 2.5)
    assert plate['rgba'] == hex_to_rgba('#0F1417', 0.85)
    assert plate['scale'] == pytest.approx((0.36 * len('leader 3.2 m') + 0.4, 0.8, 0.02))
    assert by[('oncoming', 1)]['text'] == 'oncoming 4.1 m'
    assert by[('oncoming', 0)]['rgba'][:3] == hex_to_rgba('#F08B8B', 1.0)[:3]
    refuge = by[('refuge', 0)]
    assert refuge['shape'] == 'cylinder' and refuge['scale'] == (1.0, 1.0, 0.1) and refuge['rgba'][3] == 0.9
    assert refuge['z'] == 1.5 and by[('refuge', 1)]['rgba'] == hex_to_rgba('#8DF08B', 1.0)
    assert by[('refuge', 1)]['text'] == 'refuge'


def test_yield_specs_only_given_targets():
    specs = yield_specs((1.0, 2.0, 3.0), None, None)
    assert {s['ns'] for s in specs} == {'leader'}


def test_queue_specs():
    assert queue_specs(None) == []
    specs = queue_specs((1.0, 2.0, 1.5))
    assert {s['ns'] for s in specs} == {'queue'}
    assert [s for s in specs if s['shape'] == 'text'][0]['text'] == 'queue 1.5 m'
    body = [s for s in specs if s['id'] == 0][0]
    assert body['rgba'][:3] == hex_to_rgba('#EEF08B', 1.0)[:3] and body['rgba'][3] == 0.9
    assert len([s for s in specs if s['id'] == 2]) == 1
