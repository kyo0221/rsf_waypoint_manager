import rclpy
import yaml
from nav2_msgs.msg import SpeedLimit
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String

import copy
import math

DEFAULT = 'default'
SIGNAL_QUEUE = 'signal_queue'
QUEUE_ZONE = 0.0
PASSING_SPEED = 0.4


def near_stop(waypoints, index, within):
    """waypoint index が停止点か, 経路に沿って within[m] 以内の先に停止点がある (信号待ちの列に並ぶ区間) なら True"""
    dist = 0.0
    for j in range(index, len(waypoints)):
        if j > index:
            dist += math.hypot(waypoints[j]['x'] - waypoints[j - 1]['x'], waypoints[j]['y'] - waypoints[j - 1]['y'])
        if dist > within:
            return False
        if waypoints[j].get('stop'):
            return True
    return False


def speed_limit_for(profile_limit, override, approach, passing, crossing):
    """速度上限 (0 は上限なし). 横断中は停止点の手前の減速だけ残し, プロファイル・追従・待機列・すれ違いでは減速しない"""
    candidates = (approach,) if crossing else (profile_limit, override, approach, PASSING_SPEED if passing else 0.0)
    limits = [v for v in candidates if v > 0.0]
    return min(limits) if limits else 0.0


DEFERRED_REMOTES = ('/controller_server',)


def split_deferred(updates, held, defer):
    """{remote: {param: value}} を今送る分と持っておく分に分ける (defer 中は controller_server 宛てを持つ)"""
    held = {remote: dict(params) for remote, params in held.items()}
    send = {}
    for remote, params in updates.items():
        if defer and remote in DEFERRED_REMOTES:
            held.setdefault(remote, {}).update(params)
        else:
            send[remote] = {**held.pop(remote, {}), **params}
    if not defer:
        for remote in list(held):
            send[remote] = held.pop(remote)
    return send, held


def queue_profile_name(name, near, oncoming, available):
    """停止点へ向かう最後の区間なら signal_queue を重ねた名前. 対向ロボットが前に残っている間は重ねない"""
    if available and near and not oncoming and name != SIGNAL_QUEUE:
        return f'{name}+{SIGNAL_QUEUE}'
    return name


def merge_profile(base, overlay):
    """base のパラメータに overlay を重ねた新しいプロファイル (速度上限は base のまま)"""
    merged = copy.deepcopy(base)
    for remote, params in overlay['parameters'].items():
        merged['parameters'].setdefault(remote, {}).update(params)
    return merged


def load_profiles(path, waypoints):
    data = {}
    if path:
        with open(path) as profile_file:
            data = yaml.safe_load(profile_file) or {}
    profiles = {DEFAULT: {'speed_limit': 0.0, 'parameters': {}}}
    for name, profile in (data.get('profiles') or {}).items():
        profile = profile or {}
        unknown = sorted(set(profile) - {'speed_limit', 'parameters'})
        if unknown:
            raise ValueError(f'profile {name} has unknown keys: {unknown}')
        profiles[name] = {
            'speed_limit': float(profile.get('speed_limit', 0.0)),
            'parameters': {
                remote: dict(params)
                for remote, params in (profile.get('parameters') or {}).items()},
        }
    missing = sorted({w['profile'] for w in waypoints if 'profile' in w} - set(profiles))
    if missing:
        raise ValueError(f'profiles not defined in {path or "profiles_file"}: {missing}')
    return profiles


class ProfileManager:

    def __init__(self, node, waypoints, path):
        self.node = node
        self.waypoints = waypoints
        self.profiles = load_profiles(path, waypoints)
        self.speed_pub = node.create_publisher(SpeedLimit, 'speed_limit', 1)
        self.profile_pub = node.create_publisher(
            String, '~/profile', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.clients = {}
        self.defaults = {}
        self.waited = set()
        self.deferred = {}
        self.current = None
        self.override = 0.0
        self.approach = 0.0
        self.crossing = False
        node.create_subscription(Float32, '~/speed_override', self.on_override, 10)
        self.oncoming = False
        node.create_subscription(Bool, '/yield_guard/oncoming_ahead', self.on_oncoming, 10)
        self.passing = False
        node.create_subscription(Bool, '/yield_guard/passing', self.on_passing, 10)
        node.create_timer(0.1, self.publish_speed)

    def on_passing(self, msg):
        self.passing = msg.data

    def on_oncoming(self, msg):
        self.oncoming = msg.data

    def on_override(self, msg):
        self.override = msg.data

    def publish_speed(self):
        if self.current is None:
            return
        limit = speed_limit_for(self.profiles[self.current]['speed_limit'], self.override, self.approach,
                                self.passing, self.crossing)
        msg = SpeedLimit()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.percentage = False
        msg.speed_limit = limit
        self.speed_pub.publish(msg)

    def profile_for(self, index):
        name = DEFAULT
        for waypoint in reversed(self.waypoints[:index + 1]):
            if 'profile' in waypoint:
                name = waypoint['profile']
                break
        merged = queue_profile_name(name, near_stop(self.waypoints, index, QUEUE_ZONE), self.oncoming,
                                    SIGNAL_QUEUE in self.profiles)
        if merged not in self.profiles:
            self.profiles[merged] = merge_profile(self.profiles[name], self.profiles[SIGNAL_QUEUE])
        return merged

    def client(self, remote):
        if remote not in self.clients:
            self.clients[remote] = AsyncParameterClient(self.node, remote)
        return self.clients[remote]

    def fetch_defaults(self):
        wanted = {}
        for profile in self.profiles.values():
            for remote, params in profile['parameters'].items():
                wanted.setdefault(remote, set()).update(params)
        for remote, names in wanted.items():
            names = sorted(name for name in names if (remote, name) not in self.defaults)
            if not names:
                continue
            client = self.client(remote)
            # 初回は起動の遅いノードを待つ (後でプロファイル適用後の値を既定値として取り込むと元に戻せなくなる)
            timeout = 2.0 if remote in self.waited else 30.0
            self.waited.add(remote)
            if not client.wait_for_services(timeout_sec=timeout):
                self.node.get_logger().error(f'parameter services of {remote} not available')
                continue
            future = client.get_parameters(names)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=2.0)
            if future.result() is None:
                self.node.get_logger().error(f'failed to get parameters of {remote}')
                continue
            for name, value in zip(names, future.result().values):
                self.defaults[(remote, name)] = value

    def apply(self, name, defer=False):
        # defer: 経路追従の取り消しと同時の MPPI の reset とパラメータ変更の reset が別スレッドで重なりヒープが壊れるのを避ける
        if name == self.current:
            if not defer:
                self.send_updates({})
            return
        profile = self.profiles[name]
        previous = self.profiles[self.current]['parameters'] if self.current else {}
        self.current = name
        self.publish_speed()
        self.profile_pub.publish(String(data=name))

        target = {
            (remote, param): value
            for remote, params in profile['parameters'].items()
            for param, value in params.items()}
        updates = {}
        for remote, params in previous.items():
            for param in params:
                key = (remote, param)
                if key not in target and key in self.defaults:
                    updates.setdefault(remote, {})[param] = self.default_msg(key)
        for (remote, param), value in target.items():
            updates.setdefault(remote, {})[param] = Parameter(param, value=value).to_parameter_msg()
        self.send_updates(updates, defer)
        self.node.get_logger().info(
            f'profile {name}: speed_limit {profile["speed_limit"]}, '
            f'parameters {profile["parameters"] or "default"}')

    def send_updates(self, updates, defer=False):
        send, self.deferred = split_deferred(updates, self.deferred, defer)
        for remote, params in send.items():
            self.client(remote).set_parameters(list(params.values()), callback=self.on_set(remote))

    def reset(self):
        """一時停止・終了時: controller_server 宛ては次の走行開始まで送らない"""
        self.apply(DEFAULT, defer=True)

    def default_msg(self, key):
        msg = Parameter(key[1]).to_parameter_msg()
        msg.value = self.defaults[key]
        return msg

    def on_set(self, remote):
        def callback(future):
            result = future.result()
            if result is None or not all(r.successful for r in result.results):
                self.node.get_logger().error(f'failed to set parameters on {remote}: {result}')
        return callback
