"""
SpatialVision: Real-Time 3D Spatial Perception & Tracking System for Robotic Manipulation.
Interactive Streamlit 3D Studio featuring YOLOv8 Detection, Pinhole 3D De-projection,
3D Kalman Trajectory Filtering, Plotly 3D Point-Cloud Visualizer, and ROS 2 Robotics Bridge.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Prevent Streamlit's file watcher from crashing on PyTorch's dynamic torch.classes.__path__
try:
    import torch
    torch.classes.__path__ = []
except Exception:
    pass

import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import io
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path

from src.config import (
    DEFAULT_INTRINSICS,
    DEFAULT_TARGET_CLASSES,
    DEFAULT_WORLD_PROMPTS,
    OBJECT_METRIC_HEIGHTS,
    DEFAULT_PYTORCH_WEIGHTS,
    YOLOV8S_WEIGHTS,
    YOLOWORLD_WEIGHTS,
    FINETUNED_PYTORCH_WEIGHTS,
    FALLBACK_PYTORCH_WEIGHTS,
    DEFAULT_ONNX_WEIGHTS,
)
from src.detector import ObjectDetector, Detection2D, ULTRALYTICS_AVAILABLE
from src.depth_engine import DepthEngine, SpatialObject3D
from src.neural_depth import NeuralDepthEstimator, NEURAL_DEPTH_AVAILABLE, colorize_depth_map
from src.spatial_tracker import SpatialTracker3D
from src.ros2_node import SpatialPerceptionNode, ROS2_AVAILABLE
from src.utils import FPSCounter, draw_spatial_bbox, draw_header_hud, generate_synthetic_demo_frame

# Supported Upload Image Formats
SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp", "tiff"]


def load_image_from_upload(uploaded_file):
    """Robust image deserializer supporting standard and progressive formats."""
    if uploaded_file is None:
        return None
    try:
        raw_bytes = uploaded_file.getvalue()
        byte_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded_mat = cv2.imdecode(byte_buffer, cv2.IMREAD_COLOR)
        if decoded_mat is not None:
            return decoded_mat
        pil_frame = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil_frame), cv2.COLOR_RGB2BGR)
    except Exception as img_err:
        st.error(f"Image parsing error: {img_err}")
        return None


def get_object_color(label: str):
    """Assign semantic color coding based on robotics domain."""
    l = label.lower()
    if l == "person":
        return (60, 220, 80)     # Vibrant Green: Operator & Human Safety Zone
    elif l in ["bottle", "water bottle", "steel bottle", "shaker", "protein shaker", "cup", "wine glass", "bowl", "can", "box", "fork", "knife", "spoon", "apple", "banana", "orange"]:
        return (230, 180, 20)    # Teal/Cyan: Tabletop Manipulation Targets
    elif l in ["cell phone", "laptop", "mouse", "keyboard", "book", "scissors", "remote"]:
        return (240, 120, 20)    # Electric Blue: Workspace Electronics & Tools
    elif l in ["chair", "dining table", "backpack", "suitcase"]:
        return (180, 80, 240)    # Purple: Obstacle & Collision Avoidance
    return (40, 140, 255)        # Orange: Industrial Parts & Other Objects


def build_3d_spatial_plot(spatial_objects: list) -> go.Figure:
    """Construct an interactive 3D Cartesian point cloud visualization."""
    fig = go.Figure()

    # 1. Camera Optical Frame Origin (0, 0, 0)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode="markers+text",
        marker=dict(size=9, color="#ef4444", symbol="diamond"),
        text=["Camera Origin (0,0,0)"],
        textposition="bottom center",
        name="Camera Frame",
    ))

    # 2. Detected Targets in 3D Space
    if spatial_objects:
        xs = [obj.x for obj in spatial_objects]
        ys = [obj.y for obj in spatial_objects]
        zs = [obj.z for obj in spatial_objects]
        hover_texts = [
            f"<b>{obj.label.upper()}</b><br>Confidence: {obj.confidence*100:.1f}%<br>"
            f"X: {obj.x:+.3f}m | Y: {obj.y:+.3f}m | Z: {obj.z:.3f}m<br>"
            f"Distance: {obj.distance:.3f}m<br>Source: {obj.depth_source}"
            for obj in spatial_objects
        ]

        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers+text",
            marker=dict(size=11, color="#10b981", symbol="circle", opacity=0.9),
            text=[f"{obj.label.upper()} ({obj.z:.2f}m)" for obj in spatial_objects],
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            name="Target Objects",
        ))

        # Sightlines from camera to objects
        for obj in spatial_objects:
            fig.add_trace(go.Scatter3d(
                x=[0, obj.x], y=[0, obj.y], z=[0, obj.z],
                mode="lines",
                line=dict(color="rgba(6, 182, 212, 0.45)", width=2, dash="dash"),
                showlegend=False,
                hoverinfo="none",
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X (m, Right+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            yaxis=dict(title="Y (m, Down+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            zaxis=dict(title="Z (m, Forward+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            aspectmode="data",
            camera=dict(
                eye=dict(x=-1.2, y=-1.5, z=0.8),
                up=dict(x=0, y=-1, z=0),
            ),
        ),
        paper_bgcolor="#061215",
        plot_bgcolor="#061215",
        margin=dict(l=0, r=0, b=0, t=10),
        legend=dict(font=dict(color="#cbd5e1"), orientation="h", yanchor="bottom", y=1.02),
        height=480,
    )
    return fig


# Streamlit Setup
st.set_page_config(
    page_title="SpatialVision | 3D Robot Perception Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #061215; color: #e2e8f0; }
    .stMetric {
        background: linear-gradient(135deg, #0d282b 0%, #081d20 100%);
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #134e4a;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.12);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #10b981 0%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.0rem;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_perception_stack():
    detector = ObjectDetector()
    neural_depth = NeuralDepthEstimator(min_interval_s=0.4)
    depth_engine = DepthEngine(neural_estimator=neural_depth)
    tracker = SpatialTracker3D()
    ros_node = SpatialPerceptionNode()
    return detector, depth_engine, tracker, ros_node


detector, depth_engine, tracker, ros_node = get_perception_stack()

# Sidebar
st.sidebar.markdown("<h2 style='color:#10b981;'>🤖 SpatialVision</h2>", unsafe_allow_html=True)
st.sidebar.caption("3D Robot Perception & Spatial Tracking Engine | ROS 2 Ready")

menu_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "📹 3D Perception & Tracking Studio",
        "📑 Spatial Telemetry & Pose Ledger",
        "📚 System Architecture & Math",
    ],
)

# -------------------------------------------------------------
# TAB 1: 3D PERCEPTION & TRACKING STUDIO
# -------------------------------------------------------------
if menu_choice == "📹 3D Perception & Tracking Studio":
    st.markdown("<h1 class='hero-title'>Real-Time 3D Spatial Robot Perception</h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>YOLOv8 Object Localization, Inverse Pinhole 3D De-projection (X, Y, Z in meters), 3D Kalman Filter Trajectory Smoothing, and ROS 2 PoseArray Broadcasting.</p>", unsafe_allow_html=True)

    stream_col, control_col = st.columns([3, 2])

    with control_col:
        st.subheader("⚙️ Perception Controls")
        source_mode = st.radio(
            "Input Channel",
            [
                "Live Webcam Stream",
                "Browser WebRTC Camera (Snapshot)",
                "Synthetic Robotics Simulation",
                "Static Image Ingestion",
            ]
        )

        # Dynamic Model Weights Switcher
        model_options = {
            "Base YOLOv8n Fast (80 COCO Classes)": FALLBACK_PYTORCH_WEIGHTS,
            "YOLOv8s High-Accuracy (80 COCO Classes, ~45 mAP)": YOLOV8S_WEIGHTS,
            "YOLO-World v2 Open-Vocabulary (Custom Text Prompts)": YOLOWORLD_WEIGHTS,
        }
        if FINETUNED_PYTORCH_WEIGHTS.exists():
            model_options["Fine-Tuned Robotic Model (weights/best.pt)"] = FINETUNED_PYTORCH_WEIGHTS
        if DEFAULT_ONNX_WEIGHTS.exists():
            model_options["ONNX Edge Engine (weights/best.onnx)"] = DEFAULT_ONNX_WEIGHTS

        selected_model_name = st.selectbox("Perception Model Engine", list(model_options.keys()), index=0)
        active_weights = model_options[selected_model_name]
        if not hasattr(detector, "active_weights_path") or detector.active_weights_path != active_weights:
            with st.spinner(f"Loading {selected_model_name}..."):
                detector.load_weights(active_weights)
                detector.active_weights_path = active_weights

        # Open-Vocabulary Custom Text Prompts UI when YOLO-World is active
        if getattr(detector, "is_world_model", False):
            prompt_str = st.text_input(
                "YOLO-World Custom Objects (comma-separated)",
                value=", ".join(detector.custom_prompts or DEFAULT_WORLD_PROMPTS),
                help="Type any object names (e.g. protein shaker, steel bottle, charger, keys).",
            )
            parsed_prompts = [p.strip().lower() for p in prompt_str.split(",") if p.strip()]
            if parsed_prompts and parsed_prompts != detector.custom_prompts:
                detector.set_custom_classes(parsed_prompts)

        engage_stream = st.toggle("Engage 3D Perception Pipeline", value=False)
        enable_kalman = st.checkbox("Enable 3D Kalman Filter Smoothing", value=True)

        depth_mode_options = ["Pinhole Geometric Prior (Fast CPU)"]
        if NEURAL_DEPTH_AVAILABLE:
            depth_mode_options.append("Depth Anything V2 Metric (Neural AI Depth)")
        depth_mode = st.selectbox(
            "Monocular Depth Engine",
            depth_mode_options,
            index=0,
            help="Depth Anything V2 predicts dense metric depth maps (first run downloads ~95MB checkpoint).",
        )
        use_neural_depth = depth_mode.startswith("Depth Anything V2")
        show_depth_map = (
            st.checkbox("Show Live Depth Map (INFERNO Heatmap)", value=True)
            if use_neural_depth
            else False
        )

        conf_slider = st.slider("Detection Confidence Cutoff", 0.10, 0.90, 0.25, 0.05, help="Lower value increases sensitivity for webcams in low ambient lighting.")

        detect_all = st.checkbox("Detect All Recognized Objects (Unfiltered)", value=True, help="When checked, any recognized desktop/manipulation item is localized in 3D.")

        if not detect_all:
            target_categories = st.multiselect(
                "Target Robotic Manipulation Classes",
                options=DEFAULT_TARGET_CLASSES,
                default=["bottle", "cup", "bowl", "box", "tool", "mouse", "apple", "cell phone", "book", "scissors"],
            )
            detector.target_classes = target_categories

        st.divider()
        st.markdown("### 📡 ROS 2 Bridge Telemetry")
        if ros_node.is_active():
            st.success(f"🟢 Connected to ROS 2 | Topic: `{ros_node.topic_poses}`")
        else:
            st.info("ℹ️ Running in Standalone Mode (ROS 2 `rclpy` inactive). Coordinates buffered in memory.")

    with stream_col:
        video_canvas = st.empty()
        depth_canvas = st.empty()
        status_zone = st.empty()
        plot_zone = st.empty()

        if engage_stream:
            fps_counter = FPSCounter()

            if source_mode == "Live Webcam Stream":
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(0)

                if not cap.isOpened():
                    status_zone.error("⚠️ Local webcam feed unavailable. Please switch to 'Synthetic Robotics Simulation' or 'Browser WebRTC Camera (Snapshot)'.")
                else:
                    stop_btn = st.button("⏹️ Disengage Perception Feed")
                    last_plot_time = 0.0
                    plot_tick = 0
                    while engage_stream and cap.isOpened() and not stop_btn:
                        ok, live_frame = cap.read()
                        if not ok:
                            break

                        current_fps = fps_counter.update()
                        dets_2d = detector.detect(
                            live_frame,
                            conf_threshold=conf_slider,
                            filter_targets=not detect_all,
                        )
                        spatial_objs = depth_engine.localize_detections(
                            dets_2d,
                            frame_shape=live_frame.shape[:2],
                            frame_bgr=live_frame,
                            use_neural_depth=use_neural_depth,
                        )

                        if enable_kalman:
                            final_objs = tracker.track(spatial_objs)
                        else:
                            final_objs = spatial_objs

                        for obj in final_objs:
                            draw_spatial_bbox(
                                live_frame,
                                obj.bbox_2d,
                                obj.label,
                                obj.confidence,
                                obj.xyz,
                                color=get_object_color(obj.label),
                            )

                        draw_header_hud(live_frame, "3D Robot Perception", current_fps)
                        ros_node.publish_objects(final_objs)

                        safety = ros_node.get_safety_status()
                        primary = ros_node.get_primary_target()
                        if safety:
                            status_zone.warning(
                                f"⚠️ HUMAN SAFETY ZONE ACTIVE: Operator at {safety['distance_m']:.2f}m "
                                f"(< {safety['threshold_m']:.2f}m). Pick execution paused."
                            )
                        elif primary:
                            status_zone.success(
                                f"🎯 Primary Pick Target: {primary.label.upper()} | "
                                f"XYZ: [{primary.x:+.2f}m, {primary.y:+.2f}m, {primary.z:.2f}m]"
                            )
                        else:
                            status_zone.info("🔍 Scanning workspace for manipulation targets...")

                        video_canvas.image(cv2.cvtColor(live_frame, cv2.COLOR_BGR2RGB), channels="RGB")
                        if show_depth_map and depth_engine.last_depth_map is not None:
                            depth_vis = colorize_depth_map(depth_engine.last_depth_map)
                            depth_canvas.image(
                                cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB),
                                caption="Depth Anything V2 Metric Heatmap (Warm = Close, Dark = Far)",
                                channels="RGB",
                            )
                        else:
                            depth_canvas.empty()

                        now_ts = time.time()
                        if now_ts - last_plot_time >= 0.25:
                            plot_tick += 1
                            plot_zone.plotly_chart(
                                build_3d_spatial_plot(final_objs),
                                use_container_width=True,
                                key=f"live_3d_plot_{plot_tick}",
                            )
                            last_plot_time = now_ts

                        time.sleep(0.01)

                    cap.release()

            elif source_mode == "Synthetic Robotics Simulation":
                status_zone.success("🟢 Executing Synthetic 3D Robotics Workstation Simulation")
                for s_idx in range(40):
                    rate = fps_counter.update()
                    sim_canvas = generate_synthetic_demo_frame(step=s_idx)
                    wobble_x = float(0.012 * np.sin(s_idx * 0.3))

                    sim_objs = [
                        SpatialObject3D(
                            label="bottle",
                            class_id=39,
                            confidence=0.94,
                            bbox_2d=(180, 230, 230, 390),
                            center_2d=(205.0, 310.0),
                            x=round(-0.12 + wobble_x, 3),
                            y=+0.075,
                            z=0.68,
                            depth_source="Synthetic Metric Prior",
                        ),
                        SpatialObject3D(
                            label="cup",
                            class_id=41,
                            confidence=0.89,
                            bbox_2d=(350, 290, 410, 360),
                            center_2d=(380.0, 325.0),
                            x=+0.052,
                            y=+0.072,
                            z=0.52,
                            depth_source="Synthetic Metric Prior",
                        ),
                    ]

                    for so in sim_objs:
                        draw_spatial_bbox(
                            sim_canvas,
                            so.bbox_2d,
                            so.label,
                            so.confidence,
                            so.xyz,
                            color=get_object_color(so.label),
                        )

                    draw_header_hud(sim_canvas, "Synthetic Workstation Simulation", rate, mode_name="SIMULATION")
                    ros_node.publish_objects(sim_objs)

                    video_canvas.image(cv2.cvtColor(sim_canvas, cv2.COLOR_BGR2RGB), channels="RGB")
                    plot_zone.plotly_chart(build_3d_spatial_plot(sim_objs), use_container_width=True)
                    time.sleep(0.05)

            elif source_mode == "Browser WebRTC Camera (Snapshot)":
                cam_snap = st.camera_input("Capture Workspace Scene for 3D Target Localization")
                if cam_snap is not None:
                    parsed_mat = load_image_from_upload(cam_snap)
                    if parsed_mat is not None:
                        dets_2d = detector.detect(
                            parsed_mat,
                            conf_threshold=conf_slider,
                            filter_targets=not detect_all,
                        )
                        spatial_objs = depth_engine.localize_detections(
                            dets_2d,
                            frame_shape=parsed_mat.shape[:2],
                            frame_bgr=parsed_mat,
                            use_neural_depth=use_neural_depth,
                            force_neural_infer=True,
                        )

                        for obj in spatial_objs:
                            draw_spatial_bbox(
                                parsed_mat,
                                obj.bbox_2d,
                                obj.label,
                                obj.confidence,
                                obj.xyz,
                                color=get_object_color(obj.label),
                            )

                        draw_header_hud(parsed_mat, "3D Snapshot Perception", None, mode_name="SNAPSHOT")
                        ros_node.publish_objects(spatial_objs)
                        video_canvas.image(cv2.cvtColor(parsed_mat, cv2.COLOR_BGR2RGB), channels="RGB")
                        if show_depth_map and depth_engine.last_depth_map is not None:
                            depth_vis = colorize_depth_map(depth_engine.last_depth_map)
                            depth_canvas.image(
                                cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB),
                                caption="Depth Anything V2 Metric Heatmap (Warm = Close, Dark = Far)",
                                channels="RGB",
                            )
                        plot_zone.plotly_chart(build_3d_spatial_plot(spatial_objs), use_container_width=True)

                        if spatial_objs:
                            det_table = pd.DataFrame([
                                {
                                    "Target": obj.label.upper(),
                                    "Confidence": f"{obj.confidence*100:.1f}%",
                                    "X (Right)": f"{obj.x:+.3f}m",
                                    "Y (Down)": f"{obj.y:+.3f}m",
                                    "Z (Depth)": f"{obj.z:.3f}m",
                                    "Distance": f"{obj.distance:.3f}m",
                                    "Depth Source": obj.depth_source,
                                }
                                for obj in spatial_objs
                            ])
                            st.dataframe(det_table, use_container_width=True)

            elif source_mode == "Static Image Ingestion":
                uploaded_scene = st.file_uploader("Upload Workspace Image", type=SUPPORTED_IMAGE_TYPES)
                if uploaded_scene is not None:
                    parsed_mat = load_image_from_upload(uploaded_scene)
                    if parsed_mat is not None:
                        dets_2d = detector.detect(
                            parsed_mat,
                            conf_threshold=conf_slider,
                            filter_targets=not detect_all,
                        )
                        spatial_objs = depth_engine.localize_detections(
                            dets_2d,
                            frame_shape=parsed_mat.shape[:2],
                            frame_bgr=parsed_mat,
                            use_neural_depth=use_neural_depth,
                            force_neural_infer=True,
                        )

                        for obj in spatial_objs:
                            draw_spatial_bbox(
                                parsed_mat,
                                obj.bbox_2d,
                                obj.label,
                                obj.confidence,
                                obj.xyz,
                                color=get_object_color(obj.label),
                            )

                        draw_header_hud(parsed_mat, "Static Workspace Inspection", None, mode_name="STATIC")
                        ros_node.publish_objects(spatial_objs)
                        video_canvas.image(cv2.cvtColor(parsed_mat, cv2.COLOR_BGR2RGB), channels="RGB")
                        if show_depth_map and depth_engine.last_depth_map is not None:
                            depth_vis = colorize_depth_map(depth_engine.last_depth_map)
                            depth_canvas.image(
                                cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB),
                                caption="Depth Anything V2 Metric Heatmap (Warm = Close, Dark = Far)",
                                channels="RGB",
                            )
                        plot_zone.plotly_chart(build_3d_spatial_plot(spatial_objs), use_container_width=True)
        else:
            idle_canvas = generate_synthetic_demo_frame(step=0)
            idle_canvas = draw_header_hud(idle_canvas, "Perception Standby", None, mode_name="STANDBY")
            video_canvas.image(cv2.cvtColor(idle_canvas, cv2.COLOR_BGR2RGB), channels="RGB")
            status_zone.info("Activate 'Engage 3D Perception Pipeline' to initiate spatial object tracking.")

            demo_objs = [
                SpatialObject3D("bottle", 39, 0.94, (0, 0, 0, 0), (0, 0), -0.12, 0.08, 0.68, "Metric Prior"),
                SpatialObject3D("cup", 41, 0.89, (0, 0, 0, 0), (0, 0), 0.05, 0.07, 0.52, "Metric Prior"),
            ]
            plot_zone.plotly_chart(build_3d_spatial_plot(demo_objs), use_container_width=True)

# -------------------------------------------------------------
# TAB 2: SPATIAL TELEMETRY & POSE LEDGER
# -------------------------------------------------------------
elif menu_choice == "📑 Spatial Telemetry & Pose Ledger":
    st.markdown("<h1 class='hero-title'>3D Spatial Telemetry Ledger</h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>Metric Cartesian coordinates (X, Y, Z in meters) broadcasted for robotic motion planning.</p>", unsafe_allow_html=True)

    telemetry_data = ros_node.get_latest_telemetry()
    if telemetry_data:
        df = pd.DataFrame(telemetry_data)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "📥 Export Pose Telemetry (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"spatialvision_poses_{int(time.time())}.csv",
            mime="text/csv",
        )
    else:
        st.info("No active telemetry buffered. Run the 3D Perception Stream or Synthetic Simulation to capture poses.")

# -------------------------------------------------------------
# TAB 3: SYSTEM ARCHITECTURE & MATH
# -------------------------------------------------------------
elif menu_choice == "📚 System Architecture & Math":
    st.markdown("<h1 class='hero-title'>System Architecture & Mathematical Formulation</h1>", unsafe_allow_html=True)
    st.markdown("""
    ### 📐 1. Inverse Pinhole Camera De-Projection

    Given a camera intrinsic calibration matrix:
    $$\\mathbf{K} = \\begin{bmatrix} f_x & 0 & c_x \\\\ 0 & f_y & c_y \\\\ 0 & 0 & 1 \\end{bmatrix}$$

    For any detected 2D bounding box centroid $(u, v)$ with metric depth $Z$:
    $$X = \\frac{(u - c_x) \\cdot Z}{f_x}, \\quad Y = \\frac{(v - c_y) \\cdot Z}{f_y}, \\quad Z = Z$$

    - **$+X$**: Distance to the right of the optical axis (meters)
    - **$+Y$**: Distance downwards along optical vertical (meters)
    - **$+Z$**: Forward optical depth from lens center (meters)

    ---

    ### 🔄 2. 3D Kalman Filter State-Space Formulation

    To eliminate high-frequency depth sensor flicker and bounding box jitter, we formulate a 6-DoF state vector:
    $$\\mathbf{x}_k = \\begin{bmatrix} x & y & z & \\dot{x} & \\dot{y} & \\dot{z} \\end{bmatrix}^T$$

    State transition matrix:
    $$\\mathbf{F} = \\begin{bmatrix} \\mathbf{I}_{3\\times3} & \\Delta t \\cdot \\mathbf{I}_{3\\times3} \\\\ \\mathbf{0}_{3\\times3} & \\mathbf{I}_{3\\times3} \\end{bmatrix}$$

    Measurement update:
    $$\\mathbf{y}_k = \\mathbf{z}_k - \\mathbf{H}\\mathbf{x}_{k|k-1}, \\quad \\mathbf{K}_k = \\mathbf{P}_{k|k-1}\\mathbf{H}^T(\\mathbf{H}\\mathbf{P}_{k|k-1}\\mathbf{H}^T + \\mathbf{R})^{-1}$$

    ---

    ### 🤖 3. ROS 2 Pick-and-Place Bridge

    Target poses are packaged into `geometry_msgs/PoseArray` and published over `/detected_objects/poses` with coordinate frame `camera_color_optical_frame`. MoveIt 2 computes inverse kinematics (IK) and executes pick trajectories to grasp the object.
    """)
