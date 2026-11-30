"""
AegisVision: 3D Robot Perception & Spatial Object Tracking Suite
Interactive Streamlit Web Studio featuring 3D Pinhole De-projection,
Real-Time Plotly 3D Cartesian Point Cloud Visualization, and ROS 2 Robotics Bridge.
"""

import time
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import io
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path
from datetime import datetime

from src.config import BASE_DIR, DATA_DIR, FACES_DIR, LBPH_MODEL_PATH
from src.database import DatabaseManager
from src.face_engine import FaceEngine
from src.spatial_engine import SpatialEngine, CameraIntrinsics, SpatialDetection, ULTRALYTICS_AVAILABLE
from src.ros2_bridge import SpatialRoboticsBridge, ROS2_AVAILABLE
from src.utils import (
    FPSCounter,
    SpatialCoordinateFilter,
    draw_header_hud,
    draw_spatial_bbox,
    draw_styled_bbox,
    generate_synthetic_demo_frame,
)

# Supported Upload Image Formats
SUPPORTED_IMAGE_TYPES = [
    "jpg", "jpeg", "jpe", "jfif", "png", "webp", "bmp", "tiff", "tif", "avif"
]


def load_image_from_upload(uploaded_file):
    """Robust image deserializer supporting standard and progressive web formats."""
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


def build_3d_spatial_plot(detections: list) -> go.Figure:
    """Construct an interactive 3D Cartesian scatter plot of camera-frame object positions."""
    fig = go.Figure()

    # 1. Camera Optical Frame Origin (0, 0, 0)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode="markers+text",
        marker=dict(size=9, color="#ef4444", symbol="diamond"),
        text=["Camera Origin (0,0,0)"],
        textposition="bottom center",
        name="Camera Optical Origin",
    ))

    # 2. Detected Manipulation Targets
    if detections:
        xs = [d.x for d in detections]
        ys = [d.y for d in detections]
        zs = [d.z for d in detections]
        hover_texts = [
            f"<b>{d.label.upper()}</b><br>Confidence: {d.confidence*100:.1f}%<br>"
            f"X: {d.x:+.3f}m | Y: {d.y:+.3f}m | Z: {d.z:.3f}m<br>"
            f"Distance: {np.linalg.norm(d.xyz):.3f}m<br>Source: {d.depth_source}"
            for d in detections
        ]

        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers+text",
            marker=dict(size=11, color="#10b981", symbol="circle", opacity=0.9),
            text=[f"{d.label.upper()} ({d.z:.2f}m)" for d in detections],
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            name="Detected Targets",
        ))

        # Optical ray connections from camera to targets
        for d in detections:
            fig.add_trace(go.Scatter3d(
                x=[0, d.x], y=[0, d.y], z=[0, d.z],
                mode="lines",
                line=dict(color="rgba(6, 182, 212, 0.5)", width=2, dash="dash"),
                showlegend=False,
                hoverinfo="none",
            ))

    # Dark Obsidian Robotics Aesthetic
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X (m, Right+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            yaxis=dict(title="Y (m, Down+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            zaxis=dict(title="Z (m, Forward Depth+)", backgroundcolor="#081417", gridcolor="#1e3a3a", zerolinecolor="#06b6d4"),
            aspectmode="data",
            camera=dict(
                eye=dict(x=-1.2, y=-1.5, z=0.8),
                up=dict(x=0, y=-1, z=0),  # Invert Y to match robotics camera convention
            ),
        ),
        paper_bgcolor="#061215",
        plot_bgcolor="#061215",
        margin=dict(l=0, r=0, b=0, t=10),
        legend=dict(font=dict(color="#cbd5e1"), orientation="h", yanchor="bottom", y=1.02),
        height=480,
    )
    return fig


# Streamlit Page Setup
st.set_page_config(
    page_title="AegisVision | 3D Robot Perception Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-Contrast Styling (Emerald Green & Vivid Teal Palette)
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
def get_engines():
    """Cache singleton instances of database manager, face engine, and spatial engine."""
    db = DatabaseManager()
    face_eng = FaceEngine()
    spatial_eng = SpatialEngine()
    ros_bridge = SpatialRoboticsBridge()
    coord_filt = SpatialCoordinateFilter()
    return db, face_eng, spatial_eng, ros_bridge, coord_filt


db, face_engine, spatial_engine, ros_bridge, coord_filter = get_engines()

# Sidebar Navigation
st.sidebar.markdown("<h2 style='color:#10b981;'>🤖 AegisVision</h2>", unsafe_allow_html=True)
st.sidebar.caption("3D Robot Perception, Spatial Object Tracking & ROS 2 Bridge")

menu_choice = st.sidebar.radio(
    "Navigation Mode",
    [
        "🤖 3D Robot Perception Studio",
        "📹 Biometric Attendance Stream",
        "👤 Candidate Enrollment & Training",
        "📑 Attendance Audit Ledger",
        "📈 Institutional Analytics",
        "📚 System Architecture & Robotics Specs",
    ],
)

with st.sidebar.expander("🛠️ System Maintenance"):
    if st.button("🗑️ Reset All Databases", help="Clears attendance and candidate registries"):
        db.clear_all_data()
        st.success("Database cleared successfully!")
        st.rerun()

# -------------------------------------------------------------
# MODE 1: 3D ROBOT PERCEPTION STUDIO (PRIMARY FEATURE)
# -------------------------------------------------------------
if menu_choice == "🤖 3D Robot Perception Studio":
    st.markdown("<h1 class='hero-title'>3D Robot Perception & Spatial Tracking</h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>Real-time YOLOv8 object localization, inverse pinhole camera de-projection to metric 3D coordinates (X, Y, Z in meters), temporal coordinate smoothing, and ROS 2 robotics bridge.</p>", unsafe_allow_html=True)

    stream_col, side_col = st.columns([3, 2])

    with side_col:
        st.subheader("⚙️ Perception Controls")
        source_mode = st.radio(
            "Input Channel",
            [
                "Live Webcam Stream",
                "Browser WebRTC Camera (Snapshot)",
                "Synthetic Robotics Simulation",
                "Static Workspace Image Upload",
            ]
        )
        engage_spatial = st.toggle("Engage 3D Perception Pipeline", value=False)
        enable_filtering = st.checkbox("Enable Temporal Coordinate Smoothing (EMA)", value=True)
        conf_slider = st.slider("Detection Confidence Threshold", 0.20, 0.90, 0.40, 0.05)

        target_categories = st.multiselect(
            "Target Robotic Manipulation Classes",
            options=["cup", "bottle", "bowl", "banana", "apple", "orange", "mouse", "keyboard", "cell phone", "book", "scissors", "remote"],
            default=["cup", "bottle", "bowl", "mouse", "apple", "cell phone", "book"],
        )
        spatial_engine.target_classes = target_categories

        st.divider()
        st.markdown("### 📡 ROS 2 Bridge Status")
        if ros_bridge.is_active():
            st.success(f"🟢 Connected to ROS 2 | Topic: `{ros_bridge.topic_poses}`")
        else:
            st.info("ℹ️ Running in Standalone Mode (ROS 2 `rclpy` not detected or inactive)")

    with stream_col:
        video_canvas = st.empty()
        telemetry_zone = st.empty()
        plot_zone = st.empty()

        if engage_spatial:
            fps_counter = FPSCounter()

            if source_mode == "Live Webcam Stream":
                if os.name == "nt":
                    webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                else:
                    webcam = cv2.VideoCapture(0)

                if not webcam.isOpened():
                    webcam = cv2.VideoCapture(0)

                if not webcam.isOpened():
                    telemetry_zone.error("⚠️ Local webcam feed unavailable. Switch to 'Synthetic Robotics Simulation' or 'Browser WebRTC Camera (Snapshot)'.")
                else:
                    stop_btn = st.button("⏹️ Disengage Perception Feed")
                    while engage_spatial and webcam.isOpened() and not stop_btn:
                        ok, live_frame = webcam.read()
                        if not ok:
                            break

                        current_fps = fps_counter.update()
                        detections = spatial_engine.detect_and_localize(
                            live_frame, conf_threshold=conf_slider, filter_manipulable_only=True
                        )

                        # Smooth coordinates
                        smoothed_dets = []
                        for d in detections:
                            if enable_filtering:
                                sx, sy, sz = coord_filter.smooth(d.label, d.xyz)
                            else:
                                sx, sy, sz = d.xyz

                            smoothed_d = SpatialDetection(
                                label=d.label,
                                class_id=d.class_id,
                                confidence=d.confidence,
                                bbox=d.bbox,
                                center_2d=d.center_2d,
                                x=sx,
                                y=sy,
                                z=sz,
                                depth_source=d.depth_source,
                            )
                            smoothed_dets.append(smoothed_d)
                            draw_spatial_bbox(live_frame, smoothed_d.bbox, smoothed_d.label, smoothed_d.confidence, smoothed_d.xyz)

                        draw_header_hud(live_frame, "3D Robot Perception", current_fps)
                        ros_bridge.publish_detections(smoothed_dets)

                        video_canvas.image(cv2.cvtColor(live_frame, cv2.COLOR_BGR2RGB), channels="RGB")
                        time.sleep(0.01)

                    webcam.release()

            elif source_mode == "Synthetic Robotics Simulation":
                telemetry_zone.success("🟢 Executing Synthetic 3D Robotics Workstation Simulation")
                for step_idx in range(40):
                    sim_canvas = generate_synthetic_demo_frame(step=step_idx)
                    rate = fps_counter.update()

                    # Synthetic target coordinates (Bottle & Cup)
                    wobble_x = float(0.01 * np.sin(step_idx * 0.3))
                    sim_dets = [
                        SpatialDetection(
                            label="bottle",
                            class_id=39,
                            confidence=0.92,
                            bbox=(180, 230, 230, 390),
                            center_2d=(205.0, 310.0),
                            x=round(-0.12 + wobble_x, 3),
                            y=+0.075,
                            z=0.68,
                            depth_source="Synthetic Metric Prior",
                        ),
                        SpatialDetection(
                            label="cup",
                            class_id=41,
                            confidence=0.88,
                            bbox=(350, 290, 410, 360),
                            center_2d=(380.0, 325.0),
                            x=+0.052,
                            y=+0.072,
                            z=0.52,
                            depth_source="Synthetic Metric Prior",
                        ),
                    ]

                    for sd in sim_dets:
                        draw_spatial_bbox(sim_canvas, sd.bbox, sd.label, sd.confidence, sd.xyz)

                    draw_header_hud(sim_canvas, "Synthetic Workstation Simulation", rate, mode_name="SIMULATION")
                    ros_bridge.publish_detections(sim_dets)

                    video_canvas.image(cv2.cvtColor(sim_canvas, cv2.COLOR_BGR2RGB), channels="RGB")
                    # Render 3D Plotly point cloud
                    plot_zone.plotly_chart(build_3d_spatial_plot(sim_dets), use_container_width=True)
                    time.sleep(0.05)

            elif source_mode == "Browser WebRTC Camera (Snapshot)":
                cam_snap = st.camera_input("Capture Workspace Scene for 3D Localization")
                if cam_snap is not None:
                    parsed_mat = load_image_from_upload(cam_snap)
                    if parsed_mat is not None:
                        dets = spatial_engine.detect_and_localize(parsed_mat, conf_threshold=conf_slider)
                        for d in dets:
                            draw_spatial_bbox(parsed_mat, d.bbox, d.label, d.confidence, d.xyz)

                        draw_header_hud(parsed_mat, "3D Snapshot Perception", None, mode_name="SNAPSHOT")
                        ros_bridge.publish_detections(dets)
                        video_canvas.image(cv2.cvtColor(parsed_mat, cv2.COLOR_BGR2RGB), channels="RGB")
                        plot_zone.plotly_chart(build_3d_spatial_plot(dets), use_container_width=True)

                        if dets:
                            det_table = pd.DataFrame([
                                {
                                    "Target": d.label.upper(),
                                    "Confidence": f"{d.confidence*100:.1f}%",
                                    "X (Right)": f"{d.x:+.3f}m",
                                    "Y (Down)": f"{d.y:+.3f}m",
                                    "Z (Depth)": f"{d.z:.3f}m",
                                    "Distance": f"{np.linalg.norm(d.xyz):.3f}m",
                                    "Depth Source": d.depth_source,
                                }
                                for d in dets
                            ])
                            st.dataframe(det_table, use_container_width=True)
        else:
            idle_canvas = generate_synthetic_demo_frame(step=0)
            idle_canvas = draw_header_hud(idle_canvas, "Perception Standby", None, mode_name="STANDBY")
            video_canvas.image(cv2.cvtColor(idle_canvas, cv2.COLOR_BGR2RGB), channels="RGB")
            telemetry_zone.info("Toggle 'Engage 3D Perception Pipeline' to initiate real-time spatial object tracking.")

            # Default demo 3D point cloud
            demo_dets = [
                SpatialDetection("bottle", 39, 0.92, (0, 0, 0, 0), (0, 0), -0.12, 0.08, 0.68, "Metric Prior"),
                SpatialDetection("cup", 41, 0.88, (0, 0, 0, 0), (0, 0), 0.05, 0.07, 0.52, "Metric Prior"),
            ]
            plot_zone.plotly_chart(build_3d_spatial_plot(demo_dets), use_container_width=True)

# -------------------------------------------------------------
# MODE 2: BIOMETRIC ATTENDANCE STREAM (LEGACY INTEGRATION)
# -------------------------------------------------------------
elif menu_choice == "📹 Biometric Attendance Stream":
    face_engine.load_model()
    st.markdown("<h1 class='hero-title'>Biometric Attendance Registry</h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>Autonomous facial recognition with anti-proxy multi-person lockout and temporal attendance cooldown.</p>", unsafe_allow_html=True)

    stream_col, control_col = st.columns([3, 1])

    with control_col:
        st.subheader("⚙️ Stream Configuration")
        stream_mode = st.radio("Input Source Channel", [
            "Live Webcam Ingestion",
            "Browser WebRTC Camera (Snapshot)",
            "Synthetic Simulation Channel",
            "Static Image Inspection",
        ])
        activate_feed = st.toggle("Engage Vision Pipeline", value=False)
        anti_proxy_guard = st.toggle("Anti-Proxy Guard (Single Entry)", value=True, help="Rejects attendance marking if more than 1 person appears in the camera frame simultaneously.")
        display_telemetry = st.checkbox("Overlay Telemetry HUD", value=True)
        recognition_cutoff = st.slider("Biometric Match Threshold (%)", 20, 95, 45)

    with stream_col:
        video_canvas = st.empty()
        notification_zone = st.empty()

        if activate_feed:
            fps_calculator = FPSCounter()
            if stream_mode == "Live Webcam Ingestion":
                webcam_capture = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
                if not webcam_capture.isOpened():
                    webcam_capture = cv2.VideoCapture(0)

                if not webcam_capture.isOpened():
                    notification_zone.error("⚠️ Local webcam feed unavailable.")
                    activate_feed = False
                else:
                    interrupt_btn = st.button("⏹️ Disengage Vision Pipeline")
                    while activate_feed and webcam_capture.isOpened() and not interrupt_btn:
                        ok, live_frame = webcam_capture.read()
                        if not ok:
                            break

                        current_fps = fps_calculator.update()
                        face_rectangles = face_engine.detect_faces(live_frame)

                        if face_rectangles:
                            if anti_proxy_guard and len(face_rectangles) > 1:
                                for (fx, fy, fw, fh) in face_rectangles:
                                    draw_styled_bbox(live_frame, (fx, fy, fw, fh), "Proxy Alert (2+ Faces)", (0, 140, 255))
                                notification_zone.warning("⚠️ Anti-Proxy Lockdown: Multiple people detected! Step up one by one.")
                            else:
                                for (fx, fy, fw, fh) in face_rectangles:
                                    localized_roi = live_frame[fy:fy+fh, fx:fx+fw]
                                    candidate_id, match_conf, authenticated = face_engine.predict(localized_roi)

                                    if authenticated and candidate_id and match_conf >= recognition_cutoff:
                                        profile = db.get_user_by_id(candidate_id)
                                        profile_name = profile["name"] if profile else candidate_id
                                        draw_styled_bbox(live_frame, (fx, fy, fw, fh), profile_name, (16, 185, 129), match_conf)
                                        was_logged, audit_msg = db.log_attendance(candidate_id, profile_name, match_conf)
                                        if was_logged:
                                            notification_zone.success(f"✅ {audit_msg}")
                                    else:
                                        label_text = f"Unverified ({match_conf:.1f}%)" if candidate_id else "Unverified Candidate"
                                        draw_styled_bbox(live_frame, (fx, fy, fw, fh), label_text, (0, 0, 240), match_conf)
                        else:
                            cv2.putText(live_frame, "Scanning for candidate face...", (20, live_frame.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (212, 182, 6), 1)

                        if display_telemetry:
                            live_frame = draw_header_hud(live_frame, "Biometric Attendance Stream", current_fps)

                        video_canvas.image(cv2.cvtColor(live_frame, cv2.COLOR_BGR2RGB), channels="RGB")
                        time.sleep(0.01)
                    webcam_capture.release()
            elif stream_mode == "Synthetic Simulation Channel":
                notification_zone.success("🟢 Executing Synthetic Biometric Stream")
                for s_idx in range(30):
                    rate = fps_calculator.update()
                    syn_can = generate_synthetic_demo_frame(step=s_idx)
                    draw_styled_bbox(syn_can, (230, 125, 180, 230), "Rudr Dev Tiwari", (16, 185, 129), 93.8)
                    if display_telemetry:
                        syn_can = draw_header_hud(syn_can, "Synthetic Biometric Stream", rate, mode_name="SIMULATION")
                    video_canvas.image(cv2.cvtColor(syn_can, cv2.COLOR_BGR2RGB), channels="RGB")
                    time.sleep(0.05)
        else:
            idle_canvas = generate_synthetic_demo_frame(step=0)
            idle_canvas = draw_header_hud(idle_canvas, "Standby State", None, mode_name="STANDBY")
            video_canvas.image(cv2.cvtColor(idle_canvas, cv2.COLOR_BGR2RGB), channels="RGB")

# -------------------------------------------------------------
# MODE 3: CANDIDATE ENROLLMENT & MODEL TRAINING
# -------------------------------------------------------------
elif menu_choice == "👤 Candidate Enrollment & Training":
    st.markdown("<h1 class='hero-title'>Student Biometric Enrollment & Training</h1>", unsafe_allow_html=True)
    st.markdown("<p class='hero-subtitle'>Register candidate identity records, ingest normalized face samples, and compile the Local Binary Patterns Histograms (LBPH) classifier.</p>", unsafe_allow_html=True)

    reg_col, train_col = st.columns(2)
    with reg_col:
        st.subheader("1. Profile Registration")
        with st.form("candidate_enroll_form"):
            c_uid = st.text_input("Candidate Identifier (User ID)", placeholder="e.g. STU_101")
            c_name = st.text_input("Candidate Full Name", placeholder="e.g. Rudr Dev Tiwari")
            c_reg = st.text_input("Registration / Roll Number", placeholder="e.g. 24BAI10282")
            c_dept = st.selectbox("Academic Department", [
                "Computer Science & Engineering",
                "Artificial Intelligence & Machine Learning",
                "Information Technology",
                "Electronics & Communication",
            ])
            save_profile_btn = st.form_submit_button("💾 Commit Profile to Database")
            if save_profile_btn:
                if c_uid and c_name:
                    saved = db.add_user(c_uid, c_name, c_reg, c_dept)
                    if saved:
                        st.success(f"Candidate profile committed for {c_name} ({c_uid})!")
                        st.rerun()
                    else:
                        st.error("Failed to commit profile. Verify that User ID and Roll Number are unique.")
                else:
                    st.error("User ID and Name are mandatory.")

        st.subheader("2. Biometric Image Batch Ingestion")
        candidates_list = db.get_all_users()
        candidate_ids = [cand["user_id"] for cand in candidates_list]
        if candidate_ids:
            selected_candidate = st.selectbox("Target Candidate Profile", candidate_ids)
            photo_uploads = st.file_uploader("Upload Training Photographs", type=SUPPORTED_IMAGE_TYPES, accept_multiple_files=True)
            if st.button("📸 Normalize & Ingest Facial Samples") and photo_uploads:
                processed_tally, aggregate_samples = 0, 0
                for uploaded_img in photo_uploads:
                    loaded_mat = load_image_from_upload(uploaded_img)
                    if loaded_mat is not None:
                        boxes = face_engine.detect_faces(loaded_mat)
                        crop = loaded_mat[boxes[0][1]:boxes[0][1]+boxes[0][3], boxes[0][0]:boxes[0][0]+boxes[0][2]] if boxes else loaded_mat
                        aggregate_samples = face_engine.save_face_sample(selected_candidate, crop)
                        processed_tally += 1
                db.update_user_sample_count(selected_candidate, aggregate_samples)
                st.success(f"Ingested {processed_tally} photos! Total samples: {aggregate_samples}")
                st.rerun()

            with st.expander("📷 Or Add Sample Directly From Webcam"):
                cam_sample = st.camera_input("Capture Training Snapshot")
                if cam_sample is not None:
                    loaded_mat = load_image_from_upload(cam_sample)
                    if loaded_mat is not None:
                        boxes = face_engine.detect_faces(loaded_mat)
                        crop = loaded_mat[boxes[0][1]:boxes[0][1]+boxes[0][3], boxes[0][0]:boxes[0][0]+boxes[0][2]] if boxes else loaded_mat
                        tot = face_engine.save_face_sample(selected_candidate, crop)
                        db.update_user_sample_count(selected_candidate, tot)
                        st.success(f"Snapshot added! Total samples: {tot}")
                        st.rerun()
        else:
            st.info("No candidates registered yet.")

    with train_col:
        st.subheader("3. Biometric Classifier Compilation")
        if candidates_list:
            st.dataframe(pd.DataFrame(candidates_list)[["user_id", "name", "roll_no", "department", "sample_count"]])
        if st.button("⚡ Compile LBPH Face Recognizer Model"):
            with st.spinner("Compiling model..."):
                ok, feedback = face_engine.train()
                if ok:
                    st.success(f"🎉 {feedback}")
                    st.balloons()
                else:
                    st.error(feedback)

# -------------------------------------------------------------
# MODE 4: ATTENDANCE AUDIT LEDGER
# -------------------------------------------------------------
elif menu_choice == "📑 Attendance Audit Ledger":
    st.markdown("<h1 class='hero-title'>Biometric Attendance Audit Ledger</h1>", unsafe_allow_html=True)
    logs = db.get_attendance_logs(limit=250)
    df = pd.DataFrame(logs) if logs else pd.DataFrame()
    if not df.empty:
        st.dataframe(df[["id", "user_id", "user_name", "date", "time", "confidence", "status"]], height=400)
        st.download_button("📥 Export Audit Ledger as CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="attendance.csv", mime="text/csv")
    else:
        st.info("No attendance records in database.")

# -------------------------------------------------------------
# MODE 5: INSTITUTIONAL ANALYTICS
# -------------------------------------------------------------
elif menu_choice == "📈 Institutional Analytics":
    st.markdown("<h1 class='hero-title'>Biometric Attendance Analytics</h1>", unsafe_allow_html=True)
    summary = db.get_attendance_stats()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Enrolled Candidates", summary["total_users"])
    k2.metric("Checked-in Today", summary["present_today"])
    k3.metric("Absent Today", summary["absent_today"])
    k4.metric("Aggregate Events", summary["total_logs"])

# -------------------------------------------------------------
# MODE 6: SYSTEM ARCHITECTURE & ROBOTICS SPECS
# -------------------------------------------------------------
elif menu_choice == "📚 System Architecture & Robotics Specs":
    st.markdown("<h1 class='hero-title'>System Architecture & Robotics Specifications</h1>", unsafe_allow_html=True)
    st.markdown("""
    ### 🤖 AegisVision: 3D Robot Perception & Spatial Tracking Suite

    #### 1. Core Perception Architecture
    - **YOLOv8 Real-Time Object Localization**: Ingests optical RGB frames at 30 FPS, predicting bounding box centroids and classification confidence across standard robotic manipulation objects.
    - **Inverse Pinhole Camera De-projection**: Translates 2D image coordinates $(u, v)$ and metric depth $Z$ into 3D Cartesian coordinates $(X, Y, Z)$ in meters relative to the camera optical frame.
      $$X = \\frac{(u - c_x) \\cdot Z}{f_x}, \\quad Y = \\frac{(v - c_y) \\cdot Z}{f_y}, \\quad Z = Z$$
    - **Dual Depth Strategy**: Supports native RGB-D sensor frames (median kernel sampling) with automatic monocular pinhole metric size prior fallback.
    - **Temporal Coordinate Smoothing**: Exponential Moving Average (EMA) with Euclidean association to eliminate sensor jitter and depth noise before trajectory planning.

    #### 2. ROS 2 Robotics Bridge
    - **Topics Broadcasted**:
      - `/detected_objects/poses` (`geometry_msgs/PoseArray`): Metric poses of all detected manipulation targets in the camera optical frame.
      - `/detected_objects/primary_pose` (`geometry_msgs/PoseStamped`): Metric pose of highest-confidence target for robotic pick-and-place inverse kinematics.
    - **Standalone Fallback**: Seamless operation even when running on machines without an active ROS 2 environment.
    """)
