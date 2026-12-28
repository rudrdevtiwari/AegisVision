"""
SpatialVision ROS 2 Node: High-Speed Metric Pose Broadcasting.
Publishes 3D detected object poses to ROS 2 topics for downstream
robotic manipulation planning (e.g. MoveIt 2, Nav2, grasping inverse kinematics).
Falls back to standalone in-memory broadcasting if rclpy is not present.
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

from src.depth_engine import SpatialObject3D
from src.config import DEFAULT_INTRINSICS, NON_PICKABLE_CLASSES, HUMAN_SAFETY_DISTANCE_M


class SpatialPerceptionNode:
    """
    ROS 2 Perception Node.
    Broadcasts /detected_objects/poses (PoseArray) and /detected_objects/primary_pose (PoseStamped).
    """

    def __init__(
        self,
        node_name: str = "spatialvision_perception_node",
        topic_poses: str = "/detected_objects/poses",
        topic_primary: str = "/detected_objects/primary_pose",
        optical_frame_id: str = DEFAULT_INTRINSICS.optical_frame_id,
        enable_ros2: bool = True,
    ):
        self.node_name = node_name
        self.topic_poses = topic_poses
        self.topic_primary = topic_primary
        self.optical_frame_id = optical_frame_id
        self.ros2_enabled = enable_ros2 and ROS2_AVAILABLE

        self.node = None
        self.pose_array_pub = None
        self.primary_pose_pub = None
        self._cached_telemetry: List[Dict[str, Any]] = []
        self._primary_pick_target: Optional[SpatialObject3D] = None
        self._human_safety_alert: Optional[Dict[str, Any]] = None

        if self.ros2_enabled:
            try:
                if not rclpy.ok():
                    rclpy.init()
                self.node = Node(self.node_name)
                self.pose_array_pub = self.node.create_publisher(PoseArray, self.topic_poses, 10)
                self.primary_pose_pub = self.node.create_publisher(PoseStamped, self.topic_primary, 10)
                print(f"[ROS 2] Node '{self.node_name}' initialized. Publishing to: {self.topic_poses}")
            except Exception as err:
                print(f"[ROS 2] Initialization error: {err}. Falling back to Standalone.")
                self.ros2_enabled = False
        else:
            status = "ROS 2 (rclpy) not found" if not ROS2_AVAILABLE else "ROS 2 disabled by user"
            print(f"[ROS 2] Running in STANDALONE mode ({status}). Coordinates buffered in memory.")

    def is_active(self) -> bool:
        """Check whether ROS 2 publication is actively connected."""
        return self.ros2_enabled and self.node is not None

    def publish_objects(
        self,
        spatial_objects: List[SpatialObject3D],
        frame_id: Optional[str] = None,
    ) -> bool:
        """
        Broadcast 3D metric coordinates of detected objects to ROS 2 topics.
        """
        target_frame = frame_id or self.optical_frame_id
        now = time.time()

        # Cache telemetry for Web Studio and CLI consumers
        self._cached_telemetry = [
            {
                "label": obj.label,
                "confidence": obj.confidence,
                "x": obj.x,
                "y": obj.y,
                "z": obj.z,
                "distance": obj.distance,
                "depth_source": obj.depth_source,
                "pickable": obj.label.lower() not in NON_PICKABLE_CLASSES,
                "frame_id": target_frame,
                "timestamp": now,
            }
            for obj in spatial_objects
        ]

        # Evaluate Human Safety Zone (exclude humans from pickable targets)
        humans_in_zone = [
            obj for obj in spatial_objects
            if obj.label.lower() == "person" and obj.distance < HUMAN_SAFETY_DISTANCE_M
        ]
        if humans_in_zone:
            nearest_human = min(humans_in_zone, key=lambda o: o.distance)
            self._human_safety_alert = {
                "active": True,
                "distance_m": round(nearest_human.distance, 3),
                "xyz": nearest_human.xyz,
                "threshold_m": HUMAN_SAFETY_DISTANCE_M,
            }
        else:
            self._human_safety_alert = None

        # Select primary manipulation target (only pickable objects, never humans/furniture)
        pickable_objects = [
            obj for obj in spatial_objects
            if obj.label.lower() not in NON_PICKABLE_CLASSES
        ]
        self._primary_pick_target = (
            max(pickable_objects, key=lambda o: o.confidence)
            if pickable_objects
            else None
        )

        if not self.is_active() or not spatial_objects:
            return False

        try:
            # 1. Publish PoseArray on /detected_objects/poses (pickable objects only)
            pose_array = PoseArray()
            pose_array.header = Header()
            pose_array.header.stamp = self.node.get_clock().now().to_msg()
            pose_array.header.frame_id = target_frame

            for obj in pickable_objects:
                pose = Pose()
                pose.position = Point(x=float(obj.x), y=float(obj.y), z=float(obj.z))
                # Default identity orientation
                pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
                pose_array.poses.append(pose)

            self.pose_array_pub.publish(pose_array)

            # 2. Publish primary pickable object on /detected_objects/primary_pose (skip if safety alert active)
            if self._primary_pick_target is not None and self._human_safety_alert is None:
                primary = self._primary_pick_target
                primary_msg = PoseStamped()
                primary_msg.header = pose_array.header
                primary_msg.pose.position = Point(x=float(primary.x), y=float(primary.y), z=float(primary.z))
                primary_msg.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
                self.primary_pose_pub.publish(primary_msg)

            rclpy.spin_once(self.node, timeout_sec=0.0)
            return True

        except Exception as pub_err:
            print(f"[ROS 2] Publication exception: {pub_err}")
            return False

    def get_latest_telemetry(self) -> List[Dict[str, Any]]:
        """Fetch latest telemetry snapshot."""
        return self._cached_telemetry

    def get_primary_target(self) -> Optional[SpatialObject3D]:
        """Return the highest-confidence pickable manipulation target (never a person)."""
        return self._primary_pick_target

    def get_safety_status(self) -> Optional[Dict[str, Any]]:
        """Return active human safety zone alert if an operator is within HUMAN_SAFETY_DISTANCE_M."""
        return self._human_safety_alert

    def shutdown(self):
        """Cleanly shutdown node."""
        if self.is_active():
            try:
                self.node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass
        self.ros2_enabled = False
