import math

import numpy as np
import rclpy
import yaml
from map_msgs.msg import OccupancyGridUpdate
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy import ndimage
from diagnostic_msgs.msg import DiagnosticStatus
from std_msgs.msg import Float32
from visualization_msgs.msg import MarkerArray
from tf2_ros import Buffer, TransformListener

from rsf_waypoint_manager.guard_factor import (
    build_factor, none_factor, queue_specs, speed_limit_value, to_markers, to_status)


def dilate(mask, resolution, radius):
    """bool マスクを半径 radius [m] の円で膨らませる"""
    cells = math.ceil(radius / resolution)
    if cells <= 0:
        return mask
    y, x = np.ogrid[-cells:cells + 1, -cells:cells + 1]
    return ndimage.binary_dilation(mask, structure=(x * x + y * y) <= cells * cells)


def static_mask(grid, resolution, margin):
    """占有 (>=65) セルを margin [m] だけ膨らませた bool マスク"""
    return dilate(grid >= 65, resolution, max(margin, resolution))


def blob_spans(labels, count, points, info, radius):
    """各塊 (label) の radius [m] 以内に落ちる点の高さの幅 (最も高い点 - 最も低い点). 点が無ければ 0.
    ロボットの足元からの高さそのものでなく幅で見るので, 坂の上下にある物でも背の高さが分かる"""
    spans = np.zeros(count + 1)
    if points is None or len(points) == 0 or count == 0:
        return spans
    i = np.floor((points[:, 0] - info.origin.position.x) / info.resolution).astype(int)
    j = np.floor((points[:, 1] - info.origin.position.y) / info.resolution).astype(int)
    z = points[:, 2]
    cells = math.ceil(radius / info.resolution)
    y, x = np.ogrid[-cells:cells + 1, -cells:cells + 1]
    disk = (x * x + y * y) <= cells * cells
    # 塊ごとに外接矩形を radius 広げた窓の中だけで膨らませる (隣の塊と近くても点を両方に数える)
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        j0, j1 = sl[0].start - cells, sl[0].stop + cells
        i0, i1 = sl[1].start - cells, sl[1].stop + cells
        sel = (j >= j0) & (j < j1) & (i >= i0) & (i < i1)
        if not sel.any():
            continue
        win = np.zeros((j1 - j0, i1 - i0), dtype=bool)
        cj0, ci0 = max(j0, 0), max(i0, 0)
        win[cj0 - j0:min(j1, labels.shape[0]) - j0, ci0 - i0:min(i1, labels.shape[1]) - i0] = \
            labels[cj0:min(j1, labels.shape[0]), ci0:min(i1, labels.shape[1])] == k
        if cells > 0:
            win = ndimage.binary_dilation(win, structure=disk)
        zk = z[sel][win[j[sel] - j0, i[sel] - i0]]
        if len(zk):
            spans[k] = float(zk.max() - zk.min())
    spans[0] = 0.0
    return spans


def queue_objects(lethal, resolution, min_size, max_size, points=None, info=None, radius=0.3, tall_span=0.0):
    """前に並ぶ物体として数えるセルの bool マスク.
    max_size [m] を超える塊 (壁・植え込み) は数えない. min_size [m] 未満の塊 (コーン等) は,
    上に乗る点群 (points: 格子の座標系の [x, y, z]) の高さの幅が tall_span 以上のときだけ数える:
    人は LiDAR で脚 2 本の小さな塊に分かれても, 胴体の点が上にあって縦に長い (コーンは 0.7m)"""
    labels, count = ndimage.label(lethal, structure=np.ones((3, 3)))
    has_tall = np.zeros(count + 1, dtype=bool)
    if tall_span > 0.0 and info is not None:
        has_tall = blob_spans(labels, count, points, info, radius) >= tall_span
    keep = np.zeros(count + 1, dtype=bool)
    lower, limit = min_size / resolution, max_size / resolution
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        size = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        keep[k] = size <= limit and (size >= lower or has_tall[k])
    return keep[labels]


def static_masks(grids, margin):
    """{topic: (info, 占有の格子)} を margin [m] だけ膨らませた {topic: (info, bool マスク)}"""
    return {topic: (info, static_mask(grid, info.resolution, margin)) for topic, (info, grid) in grids.items()}


def static_hit(statics, px, py):
    """map 座標の点 (px, py) が, いずれかの静的マスク [(info, mask), ...] に入っていれば True"""
    hit = np.zeros(np.shape(px), dtype=bool)
    for info, mask in statics:
        mi = np.floor((px - info.origin.position.x) / info.resolution).astype(int)
        mj = np.floor((py - info.origin.position.y) / info.resolution).astype(int)
        ok = (mi >= 0) & (mi < info.width) & (mj >= 0) & (mj < info.height)
        hit[ok] |= mask[mj[ok], mi[ok]]
    return hit


class QueueGuard(Node):

    def __init__(self):
        super().__init__('queue_guard')
        self.declare_parameter('waypoints_file', '')
        self.declare_parameter('enabled', False)
        self.declare_parameter('half_width', 1.5)
        self.declare_parameter('lookahead', 4.5)
        self.declare_parameter('standoff', 1.5)
        self.declare_parameter('time_gap', 1.5)
        self.declare_parameter('max_speed', 1.0)
        self.declare_parameter('static_margin', 0.5)
        self.declare_parameter('lethal', 100)
        self.declare_parameter('max_object_size', 1.5)
        self.declare_parameter('use_route', False)  # 経路 (/plan) でなく waypoint の線に沿って前の物体を探す (経路が列を回り込んでも止まる)
        self.declare_parameter('min_object_size', 0.0)  # これより小さい塊 (コーン等) は, 縦に長く (tall_span) なければ前の物体として数えない
        # 人の判定: 塊の点群の高さの幅 [m] がこれ以上なら小さくても数える (足元からの高さだと上り坂のコーンを拾う). 0 で無効
        self.declare_parameter('tall_span', 0.0)
        self.declare_parameter('tall_radius', 0.3)  # 胴体の点と脚の塊を結びつける距離 [m]
        self.declare_parameter('tall_points_topic', '/ground_segmentation/obstacle_points')
        # 前走物体として数えない静的マスク. 芝生マスク (keepout) を local costmap に入れると,
        # その縁が小さな塊として「前方の物体」に見えて停止するため, /map と同様に除外する
        self.declare_parameter('static_mask_topics', ['/map', '/grass_filter_mask'])
        self.route = []
        path = self.get_parameter('waypoints_file').value
        if path:
            with open(path) as f:
                self.route = [(float(w['x']), float(w['y'])) for w in yaml.safe_load(f)['waypoints']]
        self.plan = []
        self.local = None
        self.grid = None
        self.objects = None
        self.statics = {}
        self.static_grids, self.statics_margin = {}, None  # プロファイルで static_margin が変われば膨らませ直す
        self.cloud = None
        self.active = False
        transient = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Path, '/plan', self.on_plan, 1)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self.on_local, 1)
        self.create_subscription(OccupancyGridUpdate, '/local_costmap/costmap_updates', self.on_local_update, 10)
        for topic in self.get_parameter('static_mask_topics').value:
            self.create_subscription(
                OccupancyGrid, topic, lambda msg, topic=topic: self.on_map(topic, msg), transient)
        self.create_subscription(PointCloud2, self.get_parameter('tall_points_topic').value, self.on_cloud, 1)
        self.pub = self.create_publisher(Float32, '/waypoint_navigator/speed_override', 10)
        self.distance_pub = self.create_publisher(Float32, '~/obstacle_distance', 10)
        self.factor_pub = self.create_publisher(DiagnosticStatus, '~/factor', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '~/markers', 10)
        self.obstacle_pos, self.had_markers = None, None
        self.buf = Buffer()
        TransformListener(self.buf, self)
        self.create_timer(0.1, self.tick)

    def on_plan(self, msg):
        self.plan = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

    def on_local(self, msg):
        self.local = msg
        self.grid = np.frombuffer(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width).copy()
        self.objects = None

    def on_local_update(self, msg):
        if self.grid is None:
            return
        patch = np.frombuffer(msg.data, dtype=np.int8).reshape(msg.height, msg.width)
        self.grid[msg.y:msg.y + msg.height, msg.x:msg.x + msg.width] = patch
        self.objects = None

    def on_cloud(self, msg):
        self.cloud = msg
        self.objects = None

    def cloud_points(self):
        """点群 (地面を除いた障害物の点) を local costmap の座標系の [x, y, z] にしたもの. 使わない設定なら None"""
        if self.get_parameter('tall_span').value <= 0.0 or self.cloud is None:
            return None
        points = point_cloud2.read_points_numpy(self.cloud, field_names=('x', 'y', 'z'), skip_nans=True)
        if len(points):
            ox, oy, oyaw = self.pose(self.local.header.frame_id, self.cloud.header.frame_id)
            c, s = math.cos(oyaw), math.sin(oyaw)
            points = np.stack([ox + points[:, 0] * c - points[:, 1] * s, oy + points[:, 0] * s + points[:, 1] * c, points[:, 2]], axis=1)
        return points

    def object_mask(self):
        if self.objects is None:
            self.objects = queue_objects(
                self.grid >= self.get_parameter('lethal').value, self.local.info.resolution,
                self.get_parameter('min_object_size').value, self.get_parameter('max_object_size').value,
                self.cloud_points(), self.local.info, self.get_parameter('tall_radius').value,
                self.get_parameter('tall_span').value)
        return self.objects

    def on_map(self, topic, msg):
        grid = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        self.static_grids[topic] = (msg.info, grid)
        self.statics_margin = self.get_parameter('static_margin').value
        self.statics = static_masks(self.static_grids, self.statics_margin)

    def pose(self, target, source):
        tf = self.buf.lookup_transform(target, source, rclpy.time.Time())
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return tf.transform.translation.x, tf.transform.translation.y, yaw

    def lane(self, rx, ry, lookahead):
        pts = list(self.plan)
        if self.get_parameter('use_route').value and self.route and pts:
            # 経路の終点 (今向かっている waypoint) から先の waypoint の線 (往復で重なる区間の取り違えを防ぐ)
            ex, ey = pts[-1]
            j = min(range(len(self.route)), key=lambda i: math.hypot(self.route[i][0] - ex, self.route[i][1] - ey))
            pts = [(rx, ry)] + self.route[j:j + 3]
        elif pts:
            i0 = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - rx, pts[i][1] - ry))
            pts = pts[i0:]
        else:
            pts = [(rx, ry)]
        if self.route and not self.get_parameter('use_route').value:
            ex, ey = pts[-1]
            j = min(range(len(self.route)), key=lambda i: math.hypot(self.route[i][0] - ex, self.route[i][1] - ey))
            pts += self.route[j + 1:j + 4]
        xs, ys, ds = [pts[0][0]], [pts[0][1]], [0.0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-6:
                continue
            n = max(1, int(seg / 0.1))
            for k in range(1, n + 1):
                t = k / n
                xs.append(x0 + t * (x1 - x0))
                ys.append(y0 + t * (y1 - y0))
                ds.append(ds[-1] + seg / n)
                if ds[-1] >= lookahead:
                    return np.array(xs), np.array(ys), np.array(ds)
        return np.array(xs), np.array(ys), np.array(ds)

    def obstacle_distance(self):
        margin = self.get_parameter('static_margin').value
        if self.static_grids and margin != self.statics_margin:
            self.statics_margin, self.statics = margin, static_masks(self.static_grids, margin)
        rx, ry, _ = self.pose('map', 'base_footprint')
        xs, ys, ds = self.lane(rx, ry, self.get_parameter('lookahead').value)
        if len(xs) < 2:
            return None
        hx = np.gradient(xs)
        hy = np.gradient(ys)
        norm = np.hypot(hx, hy) + 1e-9
        nx, ny = -hy / norm, hx / norm
        half = self.get_parameter('half_width').value
        offsets = np.arange(-half, half + 1e-6, 0.05)
        px = xs[:, None] + nx[:, None] * offsets[None, :]
        py = ys[:, None] + ny[:, None] * offsets[None, :]
        g = self.local
        ox, oy, oyaw = self.pose(g.header.frame_id, 'map')
        c, s = math.cos(oyaw), math.sin(oyaw)
        lx = ox + px * c - py * s
        ly = oy + px * s + py * c
        ci = np.floor((lx - g.info.origin.position.x) / g.info.resolution).astype(int)
        cj = np.floor((ly - g.info.origin.position.y) / g.info.resolution).astype(int)
        inside = (ci >= 0) & (ci < g.info.width) & (cj >= 0) & (cj < g.info.height)
        objects = self.object_mask()
        hit = np.zeros(ci.shape, dtype=bool)
        hit[inside] = objects[cj[inside], ci[inside]]
        hit &= ~static_hit(list(self.statics.values()), px, py)
        rows = np.where(hit.any(axis=1))[0]
        if len(rows) == 0:
            self.obstacle_pos = None
            return None
        self.obstacle_pos = (float(xs[rows[0]]), float(ys[rows[0]]))  # 車線の中心線上の, 最初に物体に当たる点
        return float(ds[rows[0]])

    def publish_factor(self, distance=None, speed=None):
        """止めている (速度を抑えている) 理由を ~/factor と ~/markers に出す. distance が None なら要因なし"""
        limit = None if distance is None else speed_limit_value(speed, self.get_parameter('max_speed').value)
        if limit is None:
            self.factor_pub.publish(to_status(none_factor('queue_guard')))
            specs = []
        else:
            self.factor_pub.publish(to_status(build_factor(
                'queue_guard', 'queue', 'queue ahead at %.1f m' % distance, distance=distance, speed_limit=limit)))
            pos = self.obstacle_pos
            if pos is None:
                specs = []
            else:
                specs = queue_specs((pos[0], pos[1], distance))
        if specs or self.had_markers is not False:
            self.marker_pub.publish(to_markers(specs, 'map', self.get_clock().now().to_msg()))
        self.had_markers = bool(specs)

    def tick(self):
        enabled = self.get_parameter('enabled').value
        if not enabled or self.local is None:
            self.publish_factor()
            if self.active:
                self.pub.publish(Float32(data=0.0))
                self.active = False
            return
        try:
            distance = self.obstacle_distance()
        except Exception as e:
            self.get_logger().warn(f'queue guard skipped: {e}', throttle_duration_sec=5.0)
            return
        if distance is None:
            speed = 0.0
            self.distance_pub.publish(Float32(data=-1.0))
        else:
            standoff = self.get_parameter('standoff').value
            speed = (distance - standoff) / self.get_parameter('time_gap').value
            speed = min(self.get_parameter('max_speed').value, max(0.005, speed))
            self.distance_pub.publish(Float32(data=distance))
        self.pub.publish(Float32(data=speed))
        self.publish_factor(distance, speed)
        self.active = True


def main():
    rclpy.init()
    rclpy.spin(QueueGuard())


if __name__ == '__main__':
    main()
