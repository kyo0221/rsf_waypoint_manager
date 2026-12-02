"""yield_guard / queue_guard が「なぜ速度を落とした・止まったか」を出すための ROS に依存しない部品"""

OK, WARN, ERROR = 0, 1, 2  # diagnostic_msgs/DiagnosticStatus と同じ値
MAX_MESSAGE = 60
HOLD_SECONDS = 2.0

STATE_LEVEL = {
    'none': OK, 'following': WARN, 'pausing': WARN, 'yielding': WARN, 'waiting': WARN, 'skip': WARN,
    'queue': WARN, 'backing_up': ERROR, 'slip_recovery': ERROR}
# 先頭ほど優先: backing_up/slip_recovery > yielding/waiting/pausing > skip > following > none
PRIORITY = ('backing_up', 'slip_recovery', 'yielding', 'waiting', 'pausing', 'skip', 'following', 'queue', 'none')


def build_factor(name, state, message='', distance=None, speed_limit=None, crossing=False, target_index=''):
    return {
        'name': name, 'level': STATE_LEVEL[state], 'message': message[:MAX_MESSAGE],
        'values': {
            'state': state,
            'distance': '' if distance is None else '%.1f' % distance,
            'speed_limit': '' if speed_limit is None else '%.2f' % speed_limit,
            'crossing': 'true' if crossing else 'false',
            'target_index': target_index}}


def none_factor(name, crossing=False):
    return build_factor(name, 'none', crossing=crossing)


def speed_limit_value(value, normal_max):
    """この node が speed_override で実際に抑えているときだけ値を返す (通常の上限以上なら None)"""
    if value is None or value >= normal_max - 1e-6:
        return None
    return value


def select_factor(name, crossing, candidates):
    """候補から優先度の最も高い要因を選ぶ. 無ければ none. crossing は現在の値に差し替える"""
    best = min(candidates, key=lambda f: PRIORITY.index(f['values']['state']), default=None)
    if best is None:
        return none_factor(name, crossing)
    return {**best, 'values': {**best['values'], 'crossing': 'true' if crossing else 'false'}}


class EventHold:
    """一瞬で終わる出来事 (skip 等) を duration 秒だけ見えるまま保持する. 同じ状態は新しい方で置き換える"""

    def __init__(self, duration=HOLD_SECONDS):
        self.duration = duration
        self.events = {}

    def hold(self, now, factor):
        self.events[factor['values']['state']] = (now, factor)

    def active(self, now):
        self.events = {k: (t, f) for k, (t, f) in self.events.items() if now - t <= self.duration}
        return [f for _, f in self.events.values()]


def hex_to_rgba(color, alpha):
    h = color.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)) + (alpha,)


# 三人称視点で浮いて見えないよう, waypoint の表示 (z=0 の円盤) からわずかに上に置く
WAYPOINT_Z = 0.0
LIFT = 0.05  # waypoint より上に描く高さの差 [m]
BODY_THICKNESS = 0.05
BODY_SCALE = (0.6, 0.6, BODY_THICKNESS)
BODY_ALPHA = 0.9
LABEL_HEIGHT = 0.7
LABEL_Z = WAYPOINT_Z + LIFT + LABEL_HEIGHT / 2.0  # 文字の下端が waypoint から LIFT 上


def _spec(ns, shape, x, y, z, scale, rgba, text='', id_=None):
    if id_ is None:
        id_ = 0 if shape != 'text' else 1
    return {'ns': ns, 'id': id_, 'shape': shape, 'x': x, 'y': y, 'z': z,
            'scale': scale, 'rgba': rgba, 'text': text}


def _target(ns, shape, scale, color, x, y, label):
    """本体 (平たい形) と, その真上の文字. 背景の板は視点によって棒に見えるので出さない"""
    body = _spec(ns, shape, x, y, WAYPOINT_Z + LIFT + scale[2] / 2.0, scale, hex_to_rgba(color, BODY_ALPHA))
    text = _spec(ns, 'text', x, y, LABEL_Z, (0.0, 0.0, LABEL_HEIGHT), hex_to_rgba(color, 1.0), label)
    return [body, text]


def yield_specs(leader, oncoming, refuge):
    """leader / oncoming は (x, y, 距離), refuge は (x, y) か None. マーカーの仕様 (dict) の一覧"""
    specs = []
    if leader is not None:
        specs += _target('leader', 'cube', BODY_SCALE, '#F0BC8B', leader[0], leader[1], 'leader %.1f m' % leader[2])
    if oncoming is not None:
        specs += _target('oncoming', 'cube', BODY_SCALE, '#F08B8B', oncoming[0], oncoming[1],
                         'oncoming %.1f m' % oncoming[2])
    if refuge is not None:
        specs += _target('refuge', 'cylinder', (1.0, 1.0, BODY_THICKNESS), '#8DF08B', refuge[0], refuge[1], 'refuge')
    return specs


def queue_specs(queue):
    """queue は (x, y, 距離) か None"""
    if queue is None:
        return []
    return _target('queue', 'cube', BODY_SCALE, '#EEF08B', queue[0], queue[1], 'queue %.1f m' % queue[2])


def to_status(factor):
    """要因 (dict) -> diagnostic_msgs/DiagnosticStatus"""
    from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
    msg = DiagnosticStatus()
    msg.level = (DiagnosticStatus.OK, DiagnosticStatus.WARN, DiagnosticStatus.ERROR)[factor['level']]
    msg.name, msg.message = factor['name'], factor['message']
    msg.values = [KeyValue(key=k, value=v) for k, v in factor['values'].items()]
    return msg


def to_markers(specs, frame_id, stamp):
    """マーカーの仕様 -> MarkerArray. 仕様が空なら DELETEALL 1 つ"""
    from builtin_interfaces.msg import Duration
    from visualization_msgs.msg import Marker, MarkerArray
    array = MarkerArray()
    if not specs:
        array.markers.append(Marker(action=Marker.DELETEALL))
        return array
    shapes = {'cube': Marker.CUBE, 'cylinder': Marker.CYLINDER, 'text': Marker.TEXT_VIEW_FACING}
    for s in specs:
        m = Marker(ns=s['ns'], id=s['id'], type=shapes[s['shape']], action=Marker.ADD, text=s['text'])
        m.header.frame_id, m.header.stamp = frame_id, stamp
        m.pose.position.x, m.pose.position.y, m.pose.position.z = s['x'], s['y'], s['z']
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = s['scale']
        m.color.r, m.color.g, m.color.b, m.color.a = s['rgba']
        m.lifetime = Duration(sec=1)
        array.markers.append(m)
    return array
