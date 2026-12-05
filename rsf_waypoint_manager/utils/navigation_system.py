from enum import Enum
import math

import rclpy
from nav2_simple_commander.robot_navigator import TaskResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from rsf_waypoint_manager.utils.clock_check import ClockCheck
from rsf_waypoint_manager.utils.profile_manager import ProfileManager
from rsf_waypoint_manager.utils.recovery_log import RecoveryLog
from rsf_waypoint_manager.utils.waypoint_data import to_pose_stamped
from rsf_waypoint_manager.yield_logic import load_zones, update_crossing, zones_file_for

PLANNER = '/planner_server'
GOAL_TOLERANCE_PARAMETER = 'GridBased.tolerance'
GOAL_TOLERANCE_MARGIN = 0.5
MIN_GOAL_TOLERANCE = 0.125
STOP_DECELERATION = 0.16
STOP_MIN_SPEED = 0.2
STOP_APPROACH_DISTANCE = 3.0


class State(Enum):
    IDLE = 'idle'
    RUNNING = 'running'
    PAUSED = 'paused'
    STOPPED = 'stopped'


class WaypointSystem:

    def __init__(self, node, waypoints, profiles_file):
        self.node = node
        self.waypoints = waypoints
        self.state = State.IDLE
        self.start_index = 0
        self.goal_end_index = 0
        self.pause_requested = False
        self.pending_start = False
        self.pending_start_index = 0
        self.pending_pause = False
        self.pending_resume = False
        self.pending_next_waypoint = False
        self.pending_previous_waypoint = False
        self.entered_goal = False
        self.entered_index = -1
        self.result = 'idle'
        self.status = None
        self.status_pub = node.create_publisher(
            String, '~/status', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        self.profiles = ProfileManager(node, waypoints, profiles_file)
        zones_path = zones_file_for(node.get_parameter('waypoints_file').value)
        self.zones = load_zones(zones_path)
        self.crossing_margin = node.declare_parameter('crossing_margin', 2.0).value
        node.get_logger().info(f'{len(self.zones)} crossing zones loaded from {zones_path}')
        self.max_failures = node.declare_parameter('max_waypoint_failures', 2).value
        node.declare_parameter('start_index', 0)
        self.failures = {}
        self.clock_check = ClockCheck(node)
        self.log = RecoveryLog(node, self, node.declare_parameter('event_log_file', '').value)
        node.create_service(Trigger, '~/start', self.on_start)
        node.create_service(Trigger, '~/start_waypoint_nav', self.on_start)
        node.create_service(Trigger, '~/pause', self.on_pause)
        node.create_service(Trigger, '~/resume', self.on_resume)
        node.create_service(Trigger, '~/next_waypoint', self.on_next_waypoint)
        node.create_service(Trigger, '~/prev_waypoint', self.on_previous_waypoint)

    def on_start(self, request, response):
        index = self.node.get_parameter('start_index').value
        if self.state == State.RUNNING:
            response.success = False
            response.message = 'already running'
        elif not 0 <= index < len(self.waypoints):
            response.success = False
            response.message = f'start_index {index} is out of range'
        elif not self.node.follow_waypoints_client.server_is_ready():
            response.success = False
            response.message = 'follow_waypoints action server not available'
        elif self.clock_check.problem():
            response.success = False
            response.message = self.clock_check.problem()
            self.node.get_logger().error(response.message)
        else:
            self.pending_start = True
            self.pending_start_index = index
            response.success = True
            response.message = f'starting from waypoint {index}'
        return response

    def on_pause(self, request, response):
        response.success = self.state == State.RUNNING
        if response.success:
            self.pending_pause = True
        else:
            response.message = 'already paused' if self.state == State.PAUSED else 'not running'
        return response

    def on_resume(self, request, response):
        response.success = self.state == State.PAUSED
        if response.success:
            self.pending_resume = True
        else:
            response.message = 'not paused' if self.state == State.RUNNING else 'not running'
        return response

    def on_next_waypoint(self, request, response):
        response.success = self.state == State.STOPPED
        if response.success:
            self.pending_next_waypoint = True
        else:
            response.message = 'not stopped at a stop waypoint'
        return response

    def on_previous_waypoint(self, request, response):
        response.success = self.state == State.STOPPED and self.start_index > 0
        if response.success:
            self.pending_previous_waypoint = True
        else:
            response.message = 'no previous waypoint is available'
        return response

    def run(self):
        while rclpy.ok():
            if self.state == State.RUNNING:
                if self.node.isTaskComplete():
                    self.handle_result()
                else:
                    index = self.start_index + self.current_waypoint_index()
                    if index > self.entered_index + 1 and not self.entered_goal:
                        self.handle_skipped(self.entered_index + 1)
                        continue
                    self.profiles.apply(self.profiles.profile_for(index))
                    position = self.robot_position()
                    self.profiles.approach = self.approach_speed(index, position)
                    self.update_crossing(position)
                    self.check_entered(index, position)
            else:
                self.profiles.approach = 0.0
                rclpy.spin_once(self.node, timeout_sec=0.1)
            self.process_requests()
            self.publish_status()

    def publish_status(self):
        total = len(self.waypoints)
        if self.state == State.RUNNING:
            status = f'running {self.start_index + self.current_waypoint_index()} {total}'
        elif self.state == State.STOPPED:
            status = f'stopped {self.goal_end_index} {total}'
        elif self.state == State.PAUSED:
            status = f'paused {self.start_index} {total}'
        else:
            status = f'{self.result} {self.start_index + self.current_waypoint_index()} {total}'
        if status != self.status:
            self.status = status
            self.status_pub.publish(String(data=status))

    def process_requests(self):
        if self.pending_start:
            self.pending_start = False
            self.send_from(self.pending_start_index)
        if self.pending_pause:
            self.pending_pause = False
            self.pause_requested = True
            self.node.cancelTask()
        if self.pending_resume:
            self.pending_resume = False
            self.send_from(self.start_index)
        if self.pending_next_waypoint:
            self.pending_next_waypoint = False
            self.send_from(self.start_index)
        if self.pending_previous_waypoint:
            self.pending_previous_waypoint = False
            self.send_from(max(0, self.start_index - 1))

    def update_crossing(self, position):
        crossing = update_crossing(self.profiles.crossing, position, self.zones, self.crossing_margin)
        if crossing != self.profiles.crossing:
            self.node.get_logger().info(
                f'crossing {"started: only the stop approach limits speed" if crossing else "ended"}')
            self.profiles.crossing = crossing

    def robot_position(self):
        try:
            transform = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return None
        return transform.transform.translation.x, transform.transform.translation.y

    def approach_speed(self, index, position):
        # 周回コースでは始点が終点の近くにあるので, 終点に向かう時だけ減速する
        if position is None or index != self.goal_end_index:
            return 0.0
        waypoint = self.waypoints[self.goal_end_index]
        distance = math.hypot(waypoint['x'] - position[0], waypoint['y'] - position[1]) - waypoint['radius']
        if distance >= STOP_APPROACH_DISTANCE:
            return 0.0
        return max(STOP_MIN_SPEED, math.sqrt(2.0 * STOP_DECELERATION * max(distance, 0.0)))

    def check_entered(self, index, position):
        if self.entered_goal or self.pause_requested:
            return
        if position is None:
            return
        waypoint = self.waypoints[index]
        if math.hypot(waypoint['x'] - position[0], waypoint['y'] - position[1]) > waypoint['radius']:
            return
        self.node.get_logger().info(f'entered waypoint {index}')
        self.entered_index = index
        self.failures.pop(index, None)
        if index < self.goal_end_index:
            self.send_from(index + 1)
        else:
            self.entered_goal = True
            self.node.cancelTask()

    def handle_skipped(self, index):
        position = self.robot_position()
        waypoint = self.waypoints[index]
        if position is not None and math.hypot(
                waypoint['x'] - position[0], waypoint['y'] - position[1]) <= waypoint['radius']:
            self.node.get_logger().info(f'entered waypoint {index}')
            self.entered_index = index
            self.failures.pop(index, None)
            return
        count = self.record_failure(index)
        if self.can_give_up(index, count):
            self.log.write('give_up', index, f'failures {count}')
            self.entered_index = index
            self.failures.pop(index, None)
            return
        self.node.get_logger().warn(f'waypoint {index} was skipped by the follower, resending')
        self.send_from(index)

    def record_failure(self, index):
        count = self.failures.get(index, 0) + 1
        self.failures[index] = count
        self.log.write('waypoint_failed', index, f'failures {count}')
        return count

    def can_give_up(self, index, count):
        return (self.max_failures > 0 and count >= self.max_failures and
                not self.waypoints[index]['stop'] and not self.waypoints[index].get('no_skip', False)
                and index < len(self.waypoints) - 1)

    def reached(self, index):
        position = self.robot_position()
        waypoint = self.waypoints[index]
        return position is not None and math.hypot(
            waypoint['x'] - position[0], waypoint['y'] - position[1]) <= waypoint['radius']

    def current_index(self):
        if self.state != State.RUNNING:
            return self.start_index
        return self.start_index + self.current_waypoint_index()

    def handle_result(self):
        pause_requested = self.pause_requested
        self.pause_requested = False
        entered_goal = self.entered_goal
        self.entered_goal = False
        self.profiles.reset()

        if (not entered_goal and not pause_requested and
                self.node.getResult() == TaskResult.SUCCEEDED and
                not self.reached(self.goal_end_index)):
            self.record_failure(self.goal_end_index)
            self.node.get_logger().warn(
                f'waypoint {self.goal_end_index} was missed by the follower, resending')
            self.send_from(self.goal_end_index)
            return

        if entered_goal or self.node.getResult() == TaskResult.SUCCEEDED:
            if (self.goal_end_index < len(self.waypoints) - 1 and
                    self.waypoints[self.goal_end_index]['stop']):
                self.start_index = self.goal_end_index + 1
                self.node.get_logger().info(
                    f'stopped at waypoint {self.goal_end_index}; call next_waypoint to continue')
                self.state = State.STOPPED
            else:
                self.node.get_logger().info('finished')
                self.result = 'finished'
                self.state = State.IDLE
        elif pause_requested:
            self.start_index += self.current_waypoint_index()
            self.node.get_logger().info(f'paused at waypoint {self.start_index}')
            self.state = State.PAUSED
        else:
            self.node.get_logger().warn('waypoint following failed, stopping')
            self.result = 'failed'
            self.state = State.IDLE

    def set_goal_tolerance(self, radius):
        tolerance = max(radius - GOAL_TOLERANCE_MARGIN, MIN_GOAL_TOLERANCE)
        self.profiles.client(PLANNER).set_parameters(
            [Parameter(GOAL_TOLERANCE_PARAMETER, value=tolerance).to_parameter_msg()],
            callback=self.profiles.on_set(PLANNER))

    def current_waypoint_index(self):
        feedback = self.node.getFeedback()
        if feedback is None:
            return 0
        remaining = len(self.waypoints) - self.start_index
        index = feedback.current_waypoint
        return index if 0 <= index < remaining else 0

    def send_from(self, index):
        if not self.node.follow_waypoints_client.wait_for_server(timeout_sec=5.0):
            self.node.get_logger().error('follow_waypoints action server not available, stopping')
            self.result = 'failed'
            self.state = State.IDLE
            return

        self.start_index = index
        self.entered_goal = False
        self.entered_index = index - 1
        self.goal_end_index = next(
            (waypoint_index for waypoint_index in range(index, len(self.waypoints))
             if self.waypoints[waypoint_index]['stop']),
            len(self.waypoints) - 1)
        self.node.feedback = None
        self.profiles.fetch_defaults()
        self.profiles.apply(self.profiles.profile_for(index))
        self.set_goal_tolerance(self.waypoints[index]['radius'])
        stamp = self.node.get_clock().now().to_msg()
        poses = [
            to_pose_stamped(waypoint, stamp)
            for waypoint in self.waypoints[index:self.goal_end_index + 1]
        ]
        if not self.node.followWaypoints(poses):
            self.node.get_logger().error('waypoint goal was rejected')
            self.result = 'failed'
            self.state = State.IDLE
            return
        self.state = State.RUNNING
