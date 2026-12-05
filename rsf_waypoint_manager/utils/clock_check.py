from collections import deque

from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import NavSatFix


class ClockOffset:
    """PC の時計と RSF (GNSS 時刻) のずれを, 受信時刻 - スタンプ の最近の最小値で見積もる."""

    def __init__(self, limit, window=10, timeout=5.0):
        self.limit = limit
        self.timeout = timeout
        self.samples = deque(maxlen=window)
        self.last_received = None

    def add(self, received, stamp):
        self.samples.append(received - stamp)
        self.last_received = received

    def offset(self, now):
        """ずれ [s]. PC が進んでいれば正. データが無い, または古いときは None."""
        if self.last_received is None or now - self.last_received > self.timeout:
            return None
        return min(self.samples, key=abs)

    def problem(self, now):
        """走行を始めてはいけない理由. 問題が無い, または判定できないときは None."""
        offset = self.offset(now)
        if self.limit <= 0.0 or offset is None or abs(offset) <= self.limit:
            return None
        return (f'PC clock is {offset:+.2f} s off the RSF (GNSS) time, limit {self.limit:.2f} s: '
                'sync the PC clock (chronyc tracking / chronyc makestep) before starting')


class ClockCheck:
    """RSF のスタンプと PC の時計を比べ, ずれていれば警告し, 走行開始を断る材料を出す."""

    def __init__(self, node):
        self.node = node
        self.enabled = not node.get_parameter('use_sim_time').value
        self.offset = ClockOffset(node.declare_parameter('max_clock_offset', 0.15).value)
        topic = node.declare_parameter('clock_check_topic', '/rsf/nav_sat_fix').value
        if self.enabled:
            node.create_subscription(NavSatFix, topic, self.on_fix, qos_profile_sensor_data)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def on_fix(self, msg):
        self.offset.add(self.now(), Time.from_msg(msg.header.stamp).nanoseconds * 1e-9)
        problem = self.offset.problem(self.now())
        if problem:
            self.node.get_logger().warn(problem, throttle_duration_sec=10.0)

    def problem(self):
        return self.offset.problem(self.now()) if self.enabled else None
