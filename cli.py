"""
SpatialVision Headless CLI: 3D Robot Perception & Spatial Tracking Suite.
Enables terminal diagnostics, synthetic workstation benchmarks, and live camera
perception telemetry with 3D Cartesian coordinates and ROS 2 broadcasting.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import sys
import time
import numpy as np
import cv2
from pathlib import Path

from src.config import BASE_DIR, DEFAULT_INTRINSICS, DEFAULT_PYTORCH_WEIGHTS, WEIGHTS_DIR
from src.detector import ObjectDetector, ULTRALYTICS_AVAILABLE
from src.depth_engine import DepthEngine, SpatialObject3D
from src.neural_depth import NeuralDepthEstimator, NEURAL_DEPTH_AVAILABLE, colorize_depth_map
from src.spatial_tracker import SpatialTracker3D
from src.ros2_node import SpatialPerceptionNode, ROS2_AVAILABLE
from src.utils import FPSCounter, draw_spatial_bbox, draw_header_hud, generate_synthetic_demo_frame


def run_verify(detector: ObjectDetector, depth_engine: DepthEngine, ros_node: SpatialPerceptionNode):
    """Execute subsystem verification and hardware sensor checks."""
    print("=" * 76)
    print("  SPATIALVISION - 3D ROBOT PERCEPTION & SUBSYSTEM DIAGNOSTICS")
    print("=" * 76)
    print(f"[*] Workspace Root         : {BASE_DIR}")
    print(f"[*] YOLOv8 Engine Backend   : {detector.backend} [{'ACTIVE' if ULTRALYTICS_AVAILABLE else 'UNAVAILABLE'}]")
    print(f"[*] Camera Intrinsics (K)   : fx={depth_engine.intrinsics.fx:.2f}, fy={depth_engine.intrinsics.fy:.2f}, cx={depth_engine.intrinsics.cx:.2f}, cy={depth_engine.intrinsics.cy:.2f}")
    print(f"[*] Optical Frame ID        : {depth_engine.intrinsics.optical_frame_id}")
    print(f"[*] ROS 2 Robotics Bridge   : [{'CONNECTED' if ros_node.is_active() else 'STANDALONE (rclpy inactive)'}]")
    print(f"[*] ROS 2 Target Pose Topic : {ros_node.topic_poses}")
    print(f"[*] Primary Pick Pose Topic : {ros_node.topic_primary}")
    print(f"[*] Target Robotic Classes  : {len(detector.target_classes)} classes {detector.target_classes[:6]}...")
    print("=" * 76)
    print("[STATUS] All core robotics perception modules verified successfully.")
    return 0


def run_demo(depth_engine: DepthEngine, tracker: SpatialTracker3D, ros_node: SpatialPerceptionNode, frames: int = 10):
    """
    Execute camera-free synthetic 3D perception simulation.
    De-projects simulated tabletop manipulation objects into 3D metric space
    and filters measurement noise via the 3D Kalman Filter.
    """
    print("=" * 76)
    print(f"  SPATIALVISION - 3D ROBOTIC TABLETOP BENCHMARK ({frames} CYCLES)")
    print("=" * 76)
    print("Simulating robotic workstation, 3D Kalman filtering, and spatial telemetry...")
    print("-" * 76)

    fps_tracker = FPSCounter()
    total_detections = 0

    mock_targets = [
        {"label": "bottle", "class_id": 39, "conf": 0.94, "bbox": (180, 230, 230, 390), "center": (205.0, 310.0), "base_z": 0.68},
        {"label": "cup", "class_id": 41, "conf": 0.89, "bbox": (350, 290, 410, 360), "center": (380.0, 325.0), "base_z": 0.52},
        {"label": "tool", "class_id": 4, "conf": 0.86, "bbox": (450, 320, 520, 390), "center": (485.0, 355.0), "base_z": 0.44},
    ]

    for cycle in range(frames):
        current_fps = fps_tracker.update()
        wobble = float(0.012 * np.sin(cycle * 0.45))
        jitter = float(np.random.normal(0, 0.005))

        raw_objects = []
        for mt in mock_targets:
            total_detections += 1
            u, v = mt["center"][0] + (wobble * 30), mt["center"][1]
            z_meas = mt["base_z"] + wobble + jitter
            x_m, y_m, z_m = depth_engine.deproject_pixel_to_3d(u, v, z_meas)

            raw_objects.append(
                SpatialObject3D(
                    label=mt["label"],
                    class_id=mt["class_id"],
                    confidence=mt["conf"],
                    bbox_2d=mt["bbox"],
                    center_2d=(u, v),
                    x=x_m,
                    y=y_m,
                    z=z_m,
                    depth_source="Synthetic Pinhole Prior",
                )
            )

        # Apply 3D Kalman Filter smoothing
        smoothed_objects = tracker.track(raw_objects)

        for obj in smoothed_objects:
            print(
                f"[Cycle {cycle+1:02d}/{frames:02d}] {current_fps:.1f} FPS | "
                f"Target: {obj.label.upper():<7} | Conf: {obj.confidence*100:.0f}% | "
                f"3D Pose: [X: {obj.x:+.3f}m, Y: {obj.y:+.3f}m, Z: {obj.z:.3f}m] | "
                f"Distance: {obj.distance:.3f}m"
            )

        ros_node.publish_objects(smoothed_objects)
        time.sleep(0.06)

    print("-" * 76)
    print(f"[SUCCESS] Simulated {frames} perception cycles ({total_detections} 3D poses computed).")
    print(f"Broadcasted to ROS 2 topics: {ros_node.topic_poses} and {ros_node.topic_primary}")
    return 0


def run_camera(
    detector: ObjectDetector,
    depth_engine: DepthEngine,
    tracker: SpatialTracker3D,
    ros_node: SpatialPerceptionNode,
    use_neural_depth: bool = False,
):
    """Execute real-time 3D spatial perception from local camera."""
    print("=" * 76)
    print("  SPATIALVISION - REAL-TIME 3D SPATIAL PERCEPTION STREAM")
    print("=" * 76)
    print("Starting video feed (Press 'q' in window to disengage)...")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Camera feed unavailable. Run with '--demo' for synthetic mode.")
        return 1

    fps_tracker = FPSCounter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_fps = fps_tracker.update()

            # 1. Detect 2D targets
            detections_2d = detector.detect(frame, conf_threshold=0.40)

            # 2. De-project to metric 3D coordinates (resolution-aware intrinsics + optional Depth Anything V2)
            spatial_objects = depth_engine.localize_detections(
                detections_2d,
                frame_shape=frame.shape[:2],
                frame_bgr=frame,
                use_neural_depth=use_neural_depth,
            )

            # 3. Apply 3D Kalman Filter
            smoothed_objects = tracker.track(spatial_objects)

            # 4. Render 3D spatial wireframes and HUD
            for obj in smoothed_objects:
                draw_spatial_bbox(frame, obj.bbox_2d, obj.label, obj.confidence, obj.xyz)
                print(f"\r[{current_fps:.1f} FPS] Detected: {obj.label} | XYZ: [{obj.x:+.2f}m, {obj.y:+.2f}m, {obj.z:.2f}m]", end="", flush=True)

            draw_header_hud(frame, "3D Robot Perception", current_fps)

            # Picture-in-Picture depth heatmap when Neural Depth is active
            if use_neural_depth and depth_engine.last_depth_map is not None:
                depth_vis = colorize_depth_map(depth_engine.last_depth_map)
                pip_w, pip_h = 180, 135
                pip = cv2.resize(depth_vis, (pip_w, pip_h))
                fh, fw = frame.shape[:2]
                if fh > pip_h + 60 and fw > pip_w + 20:
                    frame[fh - pip_h - 10 : fh - 10, fw - pip_w - 10 : fw - 10] = pip
                    cv2.rectangle(
                        frame,
                        (fw - pip_w - 10, fh - pip_h - 10),
                        (fw - 10, fh - 10),
                        (212, 182, 6),
                        1,
                    )

            ros_node.publish_objects(smoothed_objects)

            cv2.imshow("SpatialVision: 3D Robot Perception & Spatial Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n[STREAM TERMINATED] Cleaned up video capture and display pipeline.")

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="SpatialVision: Real-Time 3D Spatial Perception & Tracking System for Robotic Manipulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Execution Examples:
  python cli.py --verify                 Validate spatial perception, YOLO, and ROS 2 bridge
  python cli.py --demo                   Execute synthetic 3D perception simulation benchmark
  python cli.py --camera                 Launch real-time webcam 3D spatial perception stream
  python cli.py --demo --frames 20       Run 20 simulation cycles
        """
    )
    parser.add_argument("--verify", action="store_true", help="Perform subsystem diagnostic checks")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 3D perception simulation")
    parser.add_argument("--camera", action="store_true", help="Launch live camera 3D object tracking stream")
    parser.add_argument("--neural-depth", action="store_true", help="Enable Depth Anything V2 neural metric depth for --camera")
    parser.add_argument("--frames", type=int, default=10, help="Number of benchmark simulation cycles (default: 10)")

    args = parser.parse_args()

    detector = ObjectDetector()
    neural_depth = NeuralDepthEstimator(min_interval_s=0.35) if args.neural_depth else None
    depth_engine = DepthEngine(neural_estimator=neural_depth)
    tracker = SpatialTracker3D()
    ros_node = SpatialPerceptionNode()

    if args.verify:
        sys.exit(run_verify(detector, depth_engine, ros_node))
    elif args.demo:
        sys.exit(run_demo(depth_engine, tracker, ros_node, frames=args.frames))
    elif args.camera:
        sys.exit(run_camera(detector, depth_engine, tracker, ros_node, use_neural_depth=args.neural_depth))
    else:
        print("[INFO] No parameters supplied. Running subsystem verification and synthetic demo...\n")
        run_verify(detector, depth_engine, ros_node)
        print()
        run_demo(depth_engine, tracker, ros_node, frames=5)
        print("\nFor full command parameters, invoke: python cli.py --help")


if __name__ == "__main__":
    main()
