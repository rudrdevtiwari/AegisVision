"""
ROS 2 Robotics Bridge for AegisVision 3D Spatial Perception.
Publishes real-time metric object poses to ROS 2 topics for robotic manipulators
(e.g., MoveIt 2, Nav2, or custom robotic arm pick-and-place controllers).
Gracefully falls back to standalone mock broadcasting when rclpy is not installed.
"""

from typing import List, Optional, Dict, Any
import time

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseArray, PoseStamped, Pose, Point, Quaternion
    from std_msgs.msg import Header
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    Node = object

from src.spatial_engine import SpatialDetection


class SpatialRoboticsBridge:
    """
    ROS 2 Bridge Node that broadcasts 3D camera-frame Cartesian coordinates
    to robotic grasp synthesis and manipulation nodes.
    """

    def __init__(
        self,
        node_name: str = "aegis_spatial_perception_bridge",
        topic_poses: str = "/detected_objects/poses",
        topic_primary: str = "/detected_objects/primary_pose",
        default_frame_id: str = "camera_optical_frame",
        enable_ros2: bool = True,
    ):
        self.node_name = node_name
        self.topic_poses = topic_poses
        self.topic_primary = topic_primary
        self.default_frame_id = default_frame_id
        self.ros2_enabled = enable_ros2 and ROS2_AVAILABLE

        self.node = None
        self.pose_array_pub = None
        self.primary_pose_pub = None
        self._last_published_data: List[Dict[str, Any]] = []

        if self.ros2_enabled:
            try:
                if not rclpy.ok():
                    rclpy.init()
                self.node = Node(self.node_name)
                self.pose_array_pub = self.node.create_publisher(PoseArray, self.topic_poses, 10)
                self.primary_pose_pub = self.node.create_publisher(PoseStamped, self.topic_primary, 10)
                print(f"[AEGIS ROS 2] Initialized ROS 2 node '{self.node_name}' publishing to '{self.topic_poses}'")
            except Exception as err:
                print(f"[AEGIS ROS 2] Could not initialize rclpy node: {err}. Switching to standalone mode.")
                self.ros2_enabled = False
        else:
            status_msg = "ROS 2 not found (rclpy missing)" if not ROS2_AVAILABLE else "ROS 2 disabled by configuration"
            print(f"[AEGIS ROS 2] Running in STANDALONE mode ({status_msg}). Telemetry cached in memory.")

    def is_active(self) -> bool:
        """Return True if connected to an active ROS 2 graph."""
        return self.ros2_enabled and self.node is not None

    def publish_detections(
        self,
        detections: List[SpatialDetection],
        frame_id: Optional[str] = None,
    ) -> bool:
        """
        Publish detected objects' 3D Cartesian coordinates to ROS 2 topics.
        Also persists telemetry for web studio & headless subscribers.
        """
        target_frame = frame_id or self.default_frame_id
        current_time = time.time()

        # Cache structured telemetry for standalone dashboards / logging
        self._last_published_data = [
            {
                "label": d.label,
                "confidence": d.confidence,
                "x": d.x,
                "y": d.y,
                "z": d.z,
                "depth_source": d.depth_source,
                "frame_id": target_frame,
                "timestamp": current_time,
            }
            for d in detections
        ]

        if not self.is_active() or not detections:
            return False

        try:
            # 1. Broadcast PoseArray on /detected_objects/poses
            pose_array_msg = PoseArray()
            pose_array_msg.header = Header()
            pose_array_msg.header.stamp = self.node.get_clock().now().to_msg()
            pose_array_msg.header.frame_id = target_frame

            for det in detections:
                pose = Pose()
                pose.position = Point(x=float(det.x), y=float(det.y), z=float(det.z))
                # Default identity orientation (quaternion w=1.0)
                pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
                pose_array_msg.poses.append(pose)

            self.pose_array_pub.publish(pose_array_msg)

            # 2. Broadcast primary (highest confidence) object on /detected_objects/primary_pose
            primary = max(detections, key=lambda d: d.confidence)
            single_msg = PoseStamped()
            single_msg.header = pose_array_msg.header
            single_msg.pose.position = Point(x=float(primary.x), y=float(primary.y), z=float(primary.z))
            single_msg.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            self.primary_pose_pub.publish(single_msg)

            # Spin once non-blocking to flush publishers
            rclpy.spin_once(self.node, timeout_sec=0.0)
            return True

        except Exception as pub_err:
            print(f"[AEGIS ROS 2] Publish error: {pub_err}")
            return False

    def get_latest_telemetry(self) -> List[Dict[str, Any]]:
        """Fetch the most recent spatial detection telemetry dictionary."""
        return self._last_published_data

    def shutdown(self):
        """Cleanly tear down the ROS 2 node and context."""
        if self.is_active():
            try:
                self.node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass
        self.ros2_enabled = False
