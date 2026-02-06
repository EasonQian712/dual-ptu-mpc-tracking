"""
Integrated System: MPC Control + 3D Reconstruction
Based on dual_ptu_slider_demo1.py with added YOLO, Depth Estimation, and Pointcloud Fusion
"""
import time
import sys
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from ultralytics import YOLO

# Add paths for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent.parent / "System_Final"))  # For common module
sys.path.insert(0, str(script_dir.parent))  # For utils_demo and depth_estimation_model2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    invert_T, project_point, rodrigues_to_R, make_T,
    ArduinoLineBuffer,
)

# =========================
# 0) CONFIG - MPC CONTROL
# =========================

# ---- Arduino / IDs ----
ARDUINO_IP = "192.168.137.30"
ARDUINO_PORT = 5000
PTU_L = 2
PTU_R = 1
STEPPER_L = 2
STEPPER_R = 1

# ---- Cameras ----
CAM_INDEX_L = 2
CAM_INDEX_R = 1
CAM_W, CAM_H = 640, 480
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# ---- Intrinsics ----
intrL = np.load("left_intrinsics.npz")
K_L = intrL["K"].astype(np.float64)
D_L = intrL["dist"].astype(np.float64).reshape(-1)

intrR = np.load("right_intrinsics.npz")
K_R = intrR["K"].astype(np.float64)
D_R = intrR["dist"].astype(np.float64).reshape(-1)

# ---- Reference camera poses in WORLD (= marker31 frame) ----
T_WC_L_REF = np.load("T_WC_L_ref.npy").astype(np.float64)
T_WC_R_REF = np.load("T_WC_R_ref.npy").astype(np.float64)

# ---- Pivot calibration ----
pC_L = np.load("pivot_pC_L.npy").astype(np.float64).reshape(3,)
PW_L = np.load("pivot_PW_L.npy").astype(np.float64).reshape(3,)
pC_R = np.load("pivot_pC_R.npy").astype(np.float64).reshape(3,)
PW_R = np.load("pivot_PW_R.npy").astype(np.float64).reshape(3,)
USE_PIVOT = True

# ---- Human marker ----
HUMAN_MARKER_ID = 7
HUMAN_MARKER_SIZE_M = 0.10

# ---- Depth calibration markers (system_total_reproduce alignment) ----
ALLOWED_MARKERS = [7]
DEPTH_MARKER_SIZE_M = 0.10  # Match system_total_reproduce marker_length

# ---- Servo reference angles ----
PAN_REF_L, TILT_REF_L = 120.0, 0.0
PAN_REF_R, TILT_REF_R = 45.0, 15.0

# Signs from your discovered convention
PAN_SIGN_L,  TILT_SIGN_L  = -1.0, +1.0
PAN_SIGN_R,  TILT_SIGN_R  = -1.0, +1.0

# ---- PTU physical limits ----
PAN_MIN_L, PAN_MAX_L = 0.0, 180.0
PAN_MIN_R, PAN_MAX_R = 0.0, 180.0
TILT_MIN_L, TILT_MAX_L = -45.0, 45.0
TILT_MIN_R, TILT_MAX_R = -30.0, 60.0

# ---- Rotation convention ----
ROT_AXIS_PAN = "y"
ROT_AXIS_TILT = "x"
ROT_ORDER = "pan_then_tilt"
ROT_SIDE  = "right"

# =========================
# 1) SLIDER CALIB
# =========================
TRAVEL_CM = 18.0

axisL_out_world = np.array([0.997709, 0.054911, 0.039527], dtype=np.float64)
axisR_out_world = np.array([-0.997404,  0.064603,  0.0318], dtype=np.float64)

SLIDER_CM_TO_M_L = 0.010499
SLIDER_CM_TO_M_R = 0.008958

OUT_SIGN_L = +1
OUT_SIGN_R = -1

# =========================
# 2) BOOT TO MID
# =========================
BOOT_TO_MID = True
BOOT_TARGET_CM = 9.0
BOOT_STEP_CM = 0.5
BOOT_SETTLE_S = 0.1

S_MIN = -BOOT_TARGET_CM
S_MAX = TRAVEL_CM - BOOT_TARGET_CM

# =========================
# 3) OUTER LOOP (stepper)
# =========================
SLIDER_PERIOD = 0.6
COOLDOWN_S = 0.8
DEADBAND_M = 0.05  # Increased from 0.03 to 0.05m for better stability
STEP_G_M   = 0.005
MAX_CMD_CM = 1.0
POS_LPF_ALPHA = 0.7

# Slider limit safety margin (cm)
# Stop moving if within this margin from the limits
LIMIT_MARGIN_CM = 0.5

# =========================
# 4) INNER LOOP (PTU CONTROL)
# =========================
USE_P_CONTROL = True  # True: P-controller, False: MPC

PTU_PERIOD = 0.25
MAX_STEP_DEG = 2.0
CAND = [-1.0, 0.0, +1.0]

HOLD_DB_ENTER_PX = 25.0
HOLD_DB_EXIT_PX  = 40.0
VEL_ENTER_MPS = 0.08
HOLD_MIN_S = 0.6

# ---- MPC weights ----
W_CENTER = 1.0
W_VIEW = 0.0
W_SMOOTH = 0.05
OUT_PEN = 1e6

# ---- P-controller gains ----
KP_PAN = 0.015   # deg/pixel
KP_TILT = 0.015  # deg/pixel
MAX_PAN_RATE = 3.0   # deg/step
MAX_TILT_RATE = 3.0  # deg/step

# Preferred viewing angles (degrees) for better stereo reconstruction
# Positive = from right side, Negative = from left side
# PREFERRED_ANGLE_L = -30.0  # Left camera prefers to see from left
# PREFERRED_ANGLE_R = +30.0  # Right camera prefers to see from right

EPS = 1e-6

# =========================
# 5) 3D RECONSTRUCTION CONFIG
# =========================
ENABLE_3D_RECON = True
RECON_PERIOD = 1.0  # Point cloud update period (seconds)

# Debug mode: disable all control, only test pointcloud reconstruction
DISABLE_CONTROL = False  # Set to True to freeze PTU/slider, only do 3D recon

# YOLO settings
USE_YOLO_SEG = True
YOLO_MODEL = "yolo11n-seg.pt"
YOLO_CONF = 0.7
YOLO_CLASS = [0]  # person

# Depth model settings
USE_METRIC_DEPTH = False

# Import depth model based on configuration (now common is in sys.path)
if USE_METRIC_DEPTH:
    from depth_estimation_model2_metric_self16 import DepthEstimationModel
else:
    from depth_estimation_model2 import DepthEstimationModel

# Resize for YOLO/depth
USE_LOW_RES = False
W_NEW, H_NEW = (224, 224) if USE_LOW_RES else (448, 448)

# Resize scaling (match system_total_reproduce logic)
W_ORIG, H_ORIG = CAM_W, CAM_H
SCALE_X = W_NEW / W_ORIG
SCALE_Y = H_NEW / H_ORIG

# Depth calibration
CALIBRATE_DEPTH_SCALE = True  # Use ArUco marker for depth scaling
USE_UNIFIED_SCALE = False  # Align with system_total_reproduce (no unified scale)
DEPTH_TRUNC = 3.0  # Maximum depth in meters

# Point cloud settings
VOXEL_SIZE = 0.01  # Increased from 0.01 to reduce over-downsampling
SAVE_POINTCLOUDS = True  # Save .ply files
pcd_save_counter = 0

# =========================
# ROTATION FUNCTIONS
# =========================
def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

def R_axis(axis: str, theta: float):
    axis = axis.lower()
    if axis == "x": return Rx(theta)
    if axis == "y": return Ry(theta)
    raise ValueError(f"Unknown axis: {axis}")

def compose_rotation(R_ref, d_pan, d_tilt):
    R_pan = R_axis(ROT_AXIS_PAN, d_pan)
    R_tilt = R_axis(ROT_AXIS_TILT, d_tilt)
    if ROT_ORDER == "pan_then_tilt":
        A, B = R_pan, R_tilt
    else:
        A, B = R_tilt, R_pan
    if ROT_SIDE == "right":
        return R_ref @ A @ B
    else:
        return A @ B @ R_ref

# =========================
# POSE MODEL (with slider)
# =========================
def T_WC_from_servo_with_slider_zeroed(T_WC_ref, pan_deg, tilt_deg,
                                        pan_sign, tilt_sign, pan_ref_deg, tilt_ref_deg,
                                        slider_cm, axis_world, slider_scale,
                                        p_C=None, P_W0=None):
    """
    Compute T_WC from servo angles and slider position
    slider_cm is relative to MID (0 = boot mid position)
    """
    d_pan = np.deg2rad(float(pan_sign) * (float(pan_deg) - float(pan_ref_deg)))
    d_tilt = np.deg2rad(float(tilt_sign) * (float(tilt_deg) - float(tilt_ref_deg)))
    
    R_ref = T_WC_ref[:3, :3]
    R = compose_rotation(R_ref, d_pan, d_tilt)
    
    if (p_C is not None) and (P_W0 is not None):
        p_C = np.asarray(p_C, dtype=np.float64).reshape(3,)
        P_W0 = np.asarray(P_W0, dtype=np.float64).reshape(3,)
        axis_world = np.asarray(axis_world, dtype=np.float64).reshape(3,)
        
        dist_m = float(slider_cm) * float(slider_scale)
        P_W = P_W0 + dist_m * axis_world
        t = P_W - R @ p_C
    else:
        t = T_WC_ref[:3, 3].copy()
    
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

# =========================
# STEPPER COMMANDS
# =========================
def send_stepper_delta_cm(sock, stepper_id, dist_cm):
    msg = f"2;{stepper_id};{dist_cm:.3f};0\r"
    sock.sendall(msg.encode())

def flush_stepper_reply(lb, sock, timeout_s=0.24):
    """Wait for Arduino stepper replies, ensuring movement completes"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        lines = lb.poll_lines(sock, max_reads=50)
        if not lines:
            time.sleep(0.005)

def boot_to_mid(sock, lb):
    """Move both sliders to BOOT_TARGET_CM (absolute) in small steps"""
    target = float(np.clip(BOOT_TARGET_CM, 0.0, TRAVEL_CM))
    sL_abs = 0.0
    sR_abs = 0.0
    print(f"[BOOT] Move both sliders outward to {target:.2f} cm ...")
    
    while (sL_abs < target - 1e-6) or (sR_abs < target - 1e-6):
        dL = min(BOOT_STEP_CM, target - sL_abs) if sL_abs < target - 1e-6 else 0.0
        dR = min(BOOT_STEP_CM, target - sR_abs) if sR_abs < target - 1e-6 else 0.0
        
        if dL > 1e-6:
            send_stepper_delta_cm(sock, STEPPER_L, OUT_SIGN_L * dL)
        if dR > 1e-6:
            send_stepper_delta_cm(sock, STEPPER_R, OUT_SIGN_R * dR)
        
        flush_stepper_reply(lb, sock, timeout_s=0.12)
        time.sleep(BOOT_SETTLE_S)
        
        sL_abs += dL
        sR_abs += dR
        print(f"[BOOT] s_abs=({sL_abs:.2f},{sR_abs:.2f}) cm")
    
    print("[BOOT] Done.\n")
    return target, target  # abs positions

# =========================
# MPC COST FUNCTION
# =========================
def cost_ptu_one_cam(K, dist, img_w, img_h, T_WC, P_h_W, dpan_cmd, dtilt_cmd, preferred_angle_deg=0.0):
    """Single camera PTU cost for MPC
    
    Args:
        preferred_angle_deg: Preferred horizontal viewing angle in degrees.
                           0 = frontal view (marker on Z-axis)
                           -30 = prefer viewing from left side
                           +30 = prefer viewing from right side
    """
    T_CW = invert_T(T_WC)
    P_c = (T_CW @ np.array([P_h_W[0], P_h_W[1], P_h_W[2], 1.0], dtype=np.float64))[:3]
    
    if (not np.all(np.isfinite(P_c))) or (P_c[2] <= 1e-6):
        return OUT_PEN
    
    uv = project_point(K, dist, P_c)
    if uv is None:
        return OUT_PEN
    u, v = float(uv[0]), float(uv[1])
    if u < 0 or u >= img_w or v < 0 or v >= img_h:
        return OUT_PEN
    
    u0, v0 = img_w * 0.5, img_h * 0.5
    e = np.array([u - u0, v - v0], dtype=np.float64)
    J_center = float(e @ e)
    
    # Frontal view preference (penalize non-frontal viewing)
    vv = P_c / (np.linalg.norm(P_c) + 1e-12)
    J_view = float((1.0 - vv[2]) ** 2)
    
    # ALTERNATIVE: Viewing angle penalty - prefer specific angle (30 degree stereo)
    # vv = P_c / (np.linalg.norm(P_c) + 1e-12)  # Normalized view direction
    # actual_angle_rad = np.arctan2(P_c[0], P_c[2])  # Horizontal angle: atan2(x, z)
    # actual_angle_deg = np.rad2deg(actual_angle_rad)
    # # Penalize deviation from preferred angle
    # angle_error = actual_angle_deg - preferred_angle_deg
    # J_view = float((angle_error) ** 2)
    
    J_smooth = float(dpan_cmd*dpan_cmd + dtilt_cmd*dtilt_cmd)
    return W_CENTER*J_center + W_VIEW*J_view + W_SMOOTH*J_smooth

# =========================
# 3D RECONSTRUCTION FUNCTIONS
# =========================
def undistort_and_resize(frame_bgr, K, D, size_new):
    """Undistort and resize frame, update intrinsics accordingly"""
    h, w = frame_bgr.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
    und = cv2.undistort(frame_bgr, K, D, None, newK)
    
    Wn, Hn = size_new
    sx = Wn / w
    sy = Hn / h
    
    K_rs = newK.copy()
    K_rs[0, 0] *= sx
    K_rs[1, 1] *= sy
    K_rs[0, 2] *= sx
    K_rs[1, 2] *= sy
    
    und = cv2.resize(und, (Wn, Hn), interpolation=cv2.INTER_LINEAR)
    return und, K_rs

def pick_best_person_mask(yolo_results):
    """Return binary mask for best person instance by confidence"""
    if yolo_results is None:
        return None
    if yolo_results.masks is None or yolo_results.boxes is None:
        return None
    if len(yolo_results.boxes) == 0:
        return None
    
    confs = yolo_results.boxes.conf.detach().cpu().numpy()
    best_i = int(np.argmax(confs))
    mask = yolo_results.masks.data[best_i].detach().cpu().numpy().astype(np.uint8) * 255
    return mask

def depth_to_metric(depth_map, use_metric_depth, scale_factor):
    """Convert depth estimator output to metric depth"""
    dm = np.asarray(depth_map, dtype=np.float32)
    if dm.ndim == 3:
        dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not use_metric_depth:
        dm = 1.0 / (dm + EPS)
    dm = dm * float(scale_factor)
    return dm

def pointcloud_from_rgb_depth(rgb_bgr, depth_m, K_rs, mask255=None, depth_trunc=3.0):
    """Create colored pointcloud from RGB and depth"""
    depth_use = depth_m.copy()
    if mask255 is not None:
        m = (mask255 > 0)
        depth_use[~m] = 0.0
    
    depth_use = np.clip(depth_use, 0.0, depth_trunc).astype(np.float32)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    
    o3d_color = o3d.geometry.Image(rgb.astype(np.uint8))
    o3d_depth = o3d.geometry.Image(depth_use.astype(np.float32))
    
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=rgb.shape[1], height=rgb.shape[0],
        fx=float(K_rs[0, 0]), fy=float(K_rs[1, 1]),
        cx=float(K_rs[0, 2]), cy=float(K_rs[1, 2])
    )
    
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d_color, o3d_depth,
        depth_scale=1.0,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)
    
    # Filter invalid points
    # valid depths are positive (points in front of camera)
    pts = np.asarray(pcd.points)
    if pts.size > 0:
        # Keep points with valid coordinates and reasonable depth (Z > 0 after flip)
        valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 1e-4) & (pts[:, 2] < depth_trunc)
        pcd = pcd.select_by_index(np.where(valid)[0])
        print(f"[DEBUG] Filtered {np.sum(valid)} / {len(pts)} points (Z > 0.0001)")
    
    return pcd

def marker_pixel_center(corners, ids, target_id):
    """Get pixel center of specific marker"""
    if ids is None or corners is None:
        return None
    ids_flat = ids.flatten()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            return pts.mean(axis=0).astype(np.float64)
    return None

def get_depth_at_marker(depth_map, corners):
    """Get depth at marker center from depth map and corners"""
    center = np.mean(corners[0], axis=0).astype(int)
    depth_value = depth_map[center[1], center[0]]
    # Ensure scalar value (handle multi-channel depth maps)
    if isinstance(depth_value, np.ndarray):
        depth_value = float(depth_value.flatten()[0])
    else:
        depth_value = float(depth_value)
    return depth_value, center

def scaling_function(midas_depth_map, midas_depth, aruco_depth):
    """
    Piecewise linear depth scaling based on multiple ArUco anchor points.
    This is more accurate than single global scaling when depth is non-linear.
    """
    epsilon = 1e-6
    
    # Validate input
    if len(aruco_depth) == 0:
        print("[WARN] No anchor points provided. Returning original depth map.")
        return midas_depth_map.copy()
    elif len(aruco_depth) == 1:
        scale = aruco_depth[0] / (midas_depth[0] + epsilon)
        print(f"[WARN] One anchor point found. Applying uniform scaling: {scale:.3f}")
        return midas_depth_map * scale
    else:
        midas_depth = np.array(midas_depth)
        aruco_depth = np.array(aruco_depth)

        # Filter: remove NaNs, Infs, and outliers
        mask = (np.isfinite(midas_depth)) & (np.isfinite(aruco_depth)) & (midas_depth > epsilon) & (aruco_depth > 0)
        midas_depth = midas_depth[mask]
        aruco_depth = aruco_depth[mask]

        if len(midas_depth) == 0:
            print("[WARN] All anchor points invalid. Returning original depth map.")
            return midas_depth_map.copy()

        # Sort anchors by MiDaS depth (important for interpolation logic)
        sorted_indices = np.argsort(midas_depth)
        midas_depth = midas_depth[sorted_indices]
        aruco_depth = aruco_depth[sorted_indices]

        # Compute piecewise linear scaling factors
        scaled_map = np.full_like(midas_depth_map, np.nan, dtype=np.float32)
        flat_map = midas_depth_map.flatten()
        valid_pixels = np.isfinite(flat_map)

        for i in range(len(midas_depth) - 1):
            d0, d1 = midas_depth[i], midas_depth[i + 1]
            z0, z1 = aruco_depth[i], aruco_depth[i + 1]

            # Linear scaling function: z = a * d + b
            a = (z1 - z0) / (d1 - d0 + epsilon)
            b = z0 - a * d0

            # Apply to pixels in this depth range
            mask_range = (flat_map >= d0) & (flat_map < d1) & valid_pixels
            scaled_map.flat[mask_range] = a * flat_map[mask_range] + b

        # Handle values outside anchor bounds
        # Below first anchor
        low_mask = (flat_map < midas_depth[0]) & valid_pixels
        scale_low = aruco_depth[0] / (midas_depth[0] + epsilon)
        scaled_map.flat[low_mask] = flat_map[low_mask] * scale_low

        # Above last anchor
        high_mask = (flat_map >= midas_depth[-1]) & valid_pixels
        scale_high = aruco_depth[-1] / (midas_depth[-1] + epsilon)
        scaled_map.flat[high_mask] = flat_map[high_mask] * scale_high

        return scaled_map

def calibrate_depth_with_aruco(depth_raw, frame_rs, corners_rs, ids_rs, K_rs, D_rs, marker_size_m, use_metric_depth):
    """
    Advanced depth calibration using all detected ArUco markers for piecewise linear scaling.
    Returns calibrated depth map.
    """
    if ids_rs is None or len(ids_rs) == 0:
        # No markers, use default scaling
        print("[WARN] No ArUco markers detected in resized frame, using default scale=1.0")
        return depth_to_metric(depth_raw, use_metric_depth, 1.0)
    
    print(f"[DEBUG] Detected {len(ids_rs)} ArUco markers: {ids_rs.flatten().tolist()}")
    
    # Convert raw depth to metric (with scale=1.0 for now)
    depth_metric = depth_to_metric(depth_raw, use_metric_depth, 1.0)
    
    # Collect anchor points from all detected markers
    midas_depths = []
    aruco_depths = []
    
    for i, marker_id in enumerate(ids_rs.flatten()):
        # Get true depth from solvePnP
        rvec, tvec, _ = find_marker_pose(corners_rs, ids_rs, int(marker_id), K_rs, D_rs, marker_size_m)
        if tvec is None:
            print(f"[WARN] Failed to get pose for marker {marker_id}")
            continue
        
        z_true = float(tvec.reshape(3,)[2])
        
        # Get predicted depth at marker center
        z_pred, center = get_depth_at_marker(depth_metric, [corners_rs[i]])
        
        if np.isfinite(z_pred) and z_pred > 1e-6:
            midas_depths.append(z_pred)
            aruco_depths.append(z_true)
            print(f"[DEPTH ANCHOR] Marker {marker_id}: z_true={z_true:.3f}m z_pred={z_pred:.3f}m")
        else:
            print(f"[WARN] Invalid depth for marker {marker_id}: z_pred={z_pred}")
    
    # Apply piecewise linear scaling
    if len(midas_depths) > 0:
        calibrated_depth = scaling_function(depth_metric, midas_depths, aruco_depths)
        print(f"[DEPTH CAL] Applied piecewise scaling with {len(midas_depths)} anchor points")
        return calibrated_depth
    else:
        print("[WARN] No valid ArUco markers for depth calibration, using unscaled depth")
        return depth_metric

def calibrate_depth_with_aruco_system_style(depth_raw, corners_orig, ids_orig, K_orig, D_orig,
                                            marker_size_m, use_metric_depth,
                                            scale_x, scale_y, allowed_markers=None):
    """
    Match system_total_reproduce depth calibration:
    - Detect ArUco on original frame (corners_orig, ids_orig)
    - SolvePnP on original intrinsics
    - Scale corners to resized depth map coordinates (linear scale)
    - Piecewise linear scaling of relative depth map
    """
    if ids_orig is None or len(ids_orig) == 0:
        print("[WARN] No ArUco markers detected in original frame, using unscaled depth")
        return depth_to_metric(depth_raw, use_metric_depth, 1.0)

    # Filter markers by allowlist if provided
    if allowed_markers is not None:
        keep_mask = np.array([int(mid) in allowed_markers for mid in ids_orig.flatten()])
        if not np.any(keep_mask):
            print("[WARN] No allowed ArUco markers detected, using unscaled depth")
            return depth_to_metric(depth_raw, use_metric_depth, 1.0)
        ids_orig = ids_orig[keep_mask]
        corners_orig = [c for c, k in zip(corners_orig, keep_mask) if k]

    depth_metric = depth_to_metric(depth_raw, use_metric_depth, 1.0)

    midas_depths = []
    aruco_depths = []

    for i, marker_id in enumerate(ids_orig.flatten()):
        rvec, tvec, _ = find_marker_pose(corners_orig, ids_orig, int(marker_id),
                                         K_orig, D_orig, marker_size_m)
        if tvec is None:
            print(f"[WARN] Failed to get pose for marker {marker_id}")
            continue
        z_true = float(tvec.reshape(3,)[2])

        # Scale corners to resized depth map coordinates
        corners_rs = corners_orig[i].copy()
        corners_rs[0, :, 0] = corners_rs[0, :, 0] * scale_x
        corners_rs[0, :, 1] = corners_rs[0, :, 1] * scale_y

        z_pred, _ = get_depth_at_marker(depth_metric, [corners_rs])
        if np.isfinite(z_pred) and z_pred > 1e-6:
            midas_depths.append(float(z_pred))
            aruco_depths.append(float(z_true))
            print(f"[DEPTH ANCHOR] Marker {marker_id}: z_true={z_true:.3f}m z_pred={z_pred:.3f}m")
        else:
            print(f"[WARN] Invalid depth for marker {marker_id}: z_pred={z_pred}")

    if len(midas_depths) > 0:
        calibrated = scaling_function(depth_metric, midas_depths, aruco_depths)
        calibrated = np.where(np.isfinite(calibrated), calibrated, 0.0).astype(np.float32)
        print(f"[DEPTH CAL] Applied piecewise scaling with {len(midas_depths)} anchor points")
        return calibrated

    print("[WARN] No valid ArUco markers for depth calibration, using unscaled depth")
    return depth_metric

def calculate_iou(boxA, boxB):
    """Calculate IoU for tracking"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = inter_area / float(boxA_area + boxB_area - inter_area + 1e-6)
    return iou

# =========================
# MAIN FUNCTION
# =========================
def main():
    global pcd_save_counter
    
    # Normalize slider axes
    aL = axisL_out_world / (np.linalg.norm(axisL_out_world) + 1e-12)
    aR = axisR_out_world / (np.linalg.norm(axisR_out_world) + 1e-12)
    
    # Define global rail direction
    g = aL + (-aR)
    if np.linalg.norm(g) < 1e-6:
        g = aL.copy()
    g = g / (np.linalg.norm(g) + 1e-12)
    print("[INFO] g_rail =", np.array_str(g, precision=6))
    
    # Open cameras
    capL = open_camera(CAM_INDEX_L, CAM_W, CAM_H)
    capR = open_camera(CAM_INDEX_R, CAM_W, CAM_H)
    detector = make_aruco_detector(ARUCO_DICT_NAME)
    
    # Arduino
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)
    
    # Check camera frames
    fL0 = read_frame(capL)
    fR0 = read_frame(capR)
    if fL0 is None or fR0 is None:
        raise RuntimeError("Cannot read cameras.")
    hL, wL = fL0.shape[:2]
    hR, wR = fR0.shape[:2]
    print(f"[INFO] Left {wL}x{hL}, Right {wR}x{hR}")
    
    # ========== 3D RECONSTRUCTION SETUP ==========
    if ENABLE_3D_RECON:
        print("[INIT] Loading YOLO model...")
        yolo_model = YOLO(YOLO_MODEL) if USE_YOLO_SEG else None
        
        print("[INIT] Loading depth estimator...")
        depth_estimator = DepthEstimationModel()
        
        print("[INIT] Creating Open3D visualizers...")
        vis_merged = o3d.visualization.Visualizer()
        vis_merged.create_window("Merged Pointcloud (MPC+3D)", width=960, height=720)
        vis_merged.get_render_option().background_color = np.array([0, 0, 0])
        vis_merged.get_render_option().point_size = 2.0
        vis_merged.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2))
        
        pcd_merged = o3d.geometry.PointCloud()
        geom_added = False
        
        # Depth scale factors (used only when CALIBRATE_DEPTH_SCALE=False)
        # When calibration is enabled, piecewise linear scaling is used automatically
        depth_scale_L = 3.75  # Fallback scale if no ArUco markers detected
        depth_scale_R = 3.75  # Set both cameras to same value for consistency
        
        print(f"[INIT] Depth calibration: {'PIECEWISE LINEAR' if CALIBRATE_DEPTH_SCALE else 'FIXED SCALE'}")
        print(f"[INIT] ArUco marker size: {HUMAN_MARKER_SIZE_M}m")
        print("[INIT] 3D reconstruction ready.")
    
    # ========== BOOT TO MID ==========
    if BOOT_TO_MID:
        sL_abs, sR_abs = boot_to_mid(sock, lb)
    else:
        sL_abs, sR_abs = 0.0, 0.0
    
    # Update pivot reference at MID position
    PW_L0 = PW_L + aL * (sL_abs * SLIDER_CM_TO_M_L)
    PW_R0 = PW_R + aR * (sR_abs * SLIDER_CM_TO_M_R)
    
    # Re-zero slider state (MID is 0)
    sL = 0.0
    sR = 0.0
    
    # Wait for Arduino to be ready after slider movement
    print("[INFO] Waiting for Arduino to stabilize...")
    time.sleep(0.5)
    lb.drain(sock)  # Clear any residual messages
    
    # Get initial PTU angles with longer timeout
    print("[INFO] Requesting initial PTU angles...")
    try:
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        # Map PTU IDs to left/right cameras
        if PTU_L == 1:
            panL, tiltL = pan1, tilt1
        else:
            panL, tiltL = pan2, tilt2
        
        if PTU_R == 1:
            panR, tiltR = pan1, tilt1
        else:
            panR, tiltR = pan2, tilt2
    except RuntimeError as e:
        print(f"[WARN] Failed to get initial angles: {e}")
        print("[WARN] Using reference angles as default")
        # Fallback to reference values
        panL, tiltL = PAN_REF_L, TILT_REF_L
        panR, tiltR = PAN_REF_R, TILT_REF_R
    
    print(f"[INIT] PTU angles: L({panL:.1f}, {tiltL:.1f}) R({panR:.1f}, {tiltR:.1f})")
    print(f"[INIT] Sliders at MID: sL={sL:.2f}cm, sR={sR:.2f}cm")
    print("[INIT] Starting main loop...\n")
    
    # State variables
    P_prev = np.zeros(3, dtype=np.float64)
    P_filt = np.zeros(3, dtype=np.float64)
    t_prev = time.time()
    
    last_step = time.time() - 10.0
    last_step_cmd = time.time() - 10.0
    last_ptu = time.time() - 10.0
    last_recon = time.time() - RECON_PERIOD  # Start reconstruction immediately
    last_ang = time.time()  # For angle refresh
    
    # Store last known angles for all PTUs
    pan1, tilt1 = panL if PTU_L == 1 else panR, tiltL if PTU_L == 1 else tiltR
    pan2, tilt2 = panR if PTU_R == 2 else panL, tiltR if PTU_R == 2 else tiltL
    
    hold_center = False
    hold_until = 0.0
    
    # ========== MAIN LOOP ==========
    try:
        while True:
            now = time.time()
            dt = now - t_prev
            
            # Refresh PTU angles periodically
            if now - last_ang >= 0.25:
                last_ang = now
                try:
                    p1, t1, p2, t2 = request_angles(sock, lb, timeout_s=0.25)
                    pan1, tilt1, pan2, tilt2 = p1, t1, p2, t2
                    # Map to left/right based on PTU IDs
                    if PTU_L == 1:
                        panL, tiltL = pan1, tilt1
                    else:
                        panL, tiltL = pan2, tilt2
                    if PTU_R == 2:
                        panR, tiltR = pan2, tilt2
                    else:
                        panR, tiltR = pan1, tilt1
                except Exception:
                    pass  # Keep last known values
            
            # Read frames
            fL = read_frame(capL)
            fR = read_frame(capR)
            if fL is None or fR is None:
                break
            
            # ========== ArUco Detection ==========
            grayL = cv2.cvtColor(fL, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(fR, cv2.COLOR_BGR2GRAY)
            
            cornersL, idsL = detect_markers(grayL, detector)
            cornersR, idsR = detect_markers(grayR, detector)
            
            rvecL, tvecL, markL = find_marker_pose(cornersL, idsL, HUMAN_MARKER_ID, K_L, D_L, HUMAN_MARKER_SIZE_M)
            rvecR, tvecR, markR = find_marker_pose(cornersR, idsR, HUMAN_MARKER_ID, K_R, D_R, HUMAN_MARKER_SIZE_M)
            
            # Draw detected markers
            if idsL is not None:
                fL = cv2.aruco.drawDetectedMarkers(fL, cornersL, idsL)
            if idsR is not None:
                fR = cv2.aruco.drawDetectedMarkers(fR, cornersR, idsR)
            
            # Compute target position in world frame
            P_h_W = None
            if tvecL is not None or tvecR is not None:
                positions = []
                
                if tvecL is not None:
                    T_WC_L = T_WC_from_servo_with_slider_zeroed(
                        T_WC_L_REF, panL, tiltL,
                        PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                        sL, aL, SLIDER_CM_TO_M_L,
                        p_C=pC_L if USE_PIVOT else None,
                        P_W0=PW_L0 if USE_PIVOT else None,
                    )
                    P_c_L = np.array([tvecL[0,0], tvecL[1,0], tvecL[2,0]], dtype=np.float64)
                    P_w_L = (T_WC_L @ np.array([P_c_L[0], P_c_L[1], P_c_L[2], 1.0]))[:3]
                    positions.append(P_w_L)
                
                if tvecR is not None:
                    T_WC_R = T_WC_from_servo_with_slider_zeroed(
                        T_WC_R_REF, panR, tiltR,
                        PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                        sR, aR, SLIDER_CM_TO_M_R,
                        p_C=pC_R if USE_PIVOT else None,
                        P_W0=PW_R0 if USE_PIVOT else None,
                    )
                    P_c_R = np.array([tvecR[0,0], tvecR[1,0], tvecR[2,0]], dtype=np.float64)
                    P_w_R = (T_WC_R @ np.array([P_c_R[0], P_c_R[1], P_c_R[2], 1.0]))[:3]
                    positions.append(P_w_R)
                
                if len(positions) == 2:
                    P_h_W = 0.5 * (positions[0] + positions[1])
                elif len(positions) == 1:
                    P_h_W = positions[0]
            
            # Low-pass filter position
            if P_h_W is not None:
                if np.linalg.norm(P_prev) < 1e-6:
                    P_filt = P_h_W.copy()
                else:
                    P_filt = POS_LPF_ALPHA * P_h_W + (1.0 - POS_LPF_ALPHA) * P_prev
            else:
                P_filt = P_prev.copy()
            
            # Estimate velocity
            if dt > 1e-6 and np.linalg.norm(P_prev) > 1e-6:
                vel = (P_filt - P_prev) / dt
                speed = float(np.linalg.norm(vel))
            else:
                speed = 0.0
            
            # Prediction (simple: use current position)
            P_pred = P_filt.copy()
            
            # Compute current camera positions
            T_WC_L_cur = T_WC_from_servo_with_slider_zeroed(
                T_WC_L_REF, panL, tiltL,
                PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                sL, aL, SLIDER_CM_TO_M_L,
                p_C=pC_L if USE_PIVOT else None,
                P_W0=PW_L0 if USE_PIVOT else None,
            )
            C_L = T_WC_L_cur[:3, 3]
            
            T_WC_R_cur = T_WC_from_servo_with_slider_zeroed(
                T_WC_R_REF, panR, tiltR,
                PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                sR, aR, SLIDER_CM_TO_M_R,
                p_C=pC_R if USE_PIVOT else None,
                P_W0=PW_R0 if USE_PIVOT else None,
            )
            C_R = T_WC_R_cur[:3, 3]
            
            C_mid = 0.5 * (C_L + C_R)
            e_g = float((P_filt - C_mid) @ g)
            
            # ========== OUTER LOOP: Slider Control ==========
            tag = "HOLD"
            dsL = dsR = 0.0
            
            if not DISABLE_CONTROL and (now - last_step) >= SLIDER_PERIOD:
                last_step = now
                
                if (abs(e_g) > DEADBAND_M) and ((now - last_step_cmd) > COOLDOWN_S):
                    last_step_cmd = now
                    dq_m = (STEP_G_M if e_g > 0 else -STEP_G_M)
                    
                    dotL = float(aL @ g)
                    dotR = float(aR @ g)
                    
                    dot_min = 0.12
                    if abs(dotL) < dot_min: dotL = np.sign(dotL) * dot_min if dotL != 0 else dot_min
                    if abs(dotR) < dot_min: dotR = np.sign(dotR) * dot_min if dotR != 0 else dot_min
                    
                    dsL = float(dq_m / (SLIDER_CM_TO_M_L * dotL + EPS))
                    dsR = float(dq_m / (SLIDER_CM_TO_M_R * dotR + EPS))
                    
                    dsL = float(np.clip(dsL, -MAX_CMD_CM, +MAX_CMD_CM))
                    dsR = float(np.clip(dsR, -MAX_CMD_CM, +MAX_CMD_CM))
                    
                    sL_next = float(np.clip(sL + dsL, S_MIN, S_MAX))
                    sR_next = float(np.clip(sR + dsR, S_MIN, S_MAX))
                    dsL_eff = sL_next - sL
                    dsR_eff = sR_next - sR
                    
                    # Check limit proximity before moving
                    # Don't move if at limit and trying to move further out
                    at_limit_L = (sL <= S_MIN + LIMIT_MARGIN_CM and dsL_eff < 0) or \
                                 (sL >= S_MAX - LIMIT_MARGIN_CM and dsL_eff > 0)
                    at_limit_R = (sR <= S_MIN + LIMIT_MARGIN_CM and dsR_eff < 0) or \
                                 (sR >= S_MAX - LIMIT_MARGIN_CM and dsR_eff > 0)
                    
                    if abs(dsL_eff) > 1e-6 and not at_limit_L:
                        send_stepper_delta_cm(sock, STEPPER_L, OUT_SIGN_L * dsL_eff)
                    if abs(dsR_eff) > 1e-6 and not at_limit_R:
                        send_stepper_delta_cm(sock, STEPPER_R, OUT_SIGN_R * dsR_eff)
                    
                    flush_stepper_reply(lb, sock, timeout_s=0.12)
                    
                    sL, sR = sL_next, sR_next
                    tag = "MOVE"
            
            # ========== INNER LOOP: PTU MPC ==========
            if not DISABLE_CONTROL and (now - last_ptu) >= PTU_PERIOD:
                last_ptu = now
                
                # Check if should hold
                uvL = project_point(K_L, D_L, (invert_T(T_WC_L_cur) @ np.array([P_pred[0], P_pred[1], P_pred[2], 1.0]))[:3])
                uvR = project_point(K_R, D_R, (invert_T(T_WC_R_cur) @ np.array([P_pred[0], P_pred[1], P_pred[2], 1.0]))[:3])
                
                e_center = None
                errs = []
                if uvL is not None:
                    errs.append(float(np.linalg.norm(uvL - np.array([wL*0.5, hL*0.5]))))
                if uvR is not None:
                    errs.append(float(np.linalg.norm(uvR - np.array([wR*0.5, hR*0.5]))))
                if errs:
                    e_center = min(errs)
                
                if e_center is not None:
                    if hold_center and (e_center > HOLD_DB_EXIT_PX):
                        hold_center = False
                    if (not hold_center) and (e_center < HOLD_DB_ENTER_PX) and (speed < VEL_ENTER_MPS):
                        hold_center = True
                        hold_until = now + HOLD_MIN_S
                
                if hold_center and (now < hold_until):
                    dpanL = dtiltL = dpanR = dtiltR = 0.0
                else:
                    if USE_P_CONTROL:
                        # ========== P-CONTROLLER ==========
                        # Left camera P-control
                        T_CW_L = invert_T(T_WC_L_cur)
                        P_c_L = (T_CW_L @ np.array([P_pred[0], P_pred[1], P_pred[2], 1.0]))[:3]
                        uv_L = project_point(K_L, D_L, P_c_L)
                        if uv_L is not None:
                            u0_L = wL * 0.5
                            v0_L = hL * 0.5
                            err_u_L = uv_L[0] - u0_L
                            err_v_L = uv_L[1] - v0_L
                            # Simple P-control: error to angle delta
                            dpanL_raw = -KP_PAN * err_u_L
                            dtiltL_raw = KP_TILT * err_v_L
                            # Clamp to max rate
                            dpanL = np.clip(dpanL_raw, -MAX_PAN_RATE, MAX_PAN_RATE)
                            dtiltL = np.clip(dtiltL_raw, -MAX_TILT_RATE, MAX_TILT_RATE)
                            # Check limits
                            pan_n_L = panL + dpanL
                            tilt_n_L = tiltL + dtiltL
                            if not (PAN_MIN_L <= pan_n_L <= PAN_MAX_L):
                                dpanL = 0.0
                            if not (TILT_MIN_L <= tilt_n_L <= TILT_MAX_L):
                                dtiltL = 0.0
                        else:
                            dpanL = dtiltL = 0.0
                        
                        # Right camera P-control
                        T_CW_R = invert_T(T_WC_R_cur)
                        P_c_R = (T_CW_R @ np.array([P_pred[0], P_pred[1], P_pred[2], 1.0]))[:3]
                        uv_R = project_point(K_R, D_R, P_c_R)
                        if uv_R is not None:
                            u0_R = wR * 0.5
                            v0_R = hR * 0.5
                            err_u_R = uv_R[0] - u0_R
                            err_v_R = uv_R[1] - v0_R
                            dpanR_raw = -KP_PAN * err_u_R
                            dtiltR_raw = KP_TILT * err_v_R
                            dpanR = np.clip(dpanR_raw, -MAX_PAN_RATE, MAX_PAN_RATE)
                            dtiltR = np.clip(dtiltR_raw, -MAX_TILT_RATE, MAX_TILT_RATE)
                            pan_n_R = panR + dpanR
                            tilt_n_R = tiltR + dtiltR
                            if not (PAN_MIN_R <= pan_n_R <= PAN_MAX_R):
                                dpanR = 0.0
                            if not (TILT_MIN_R <= tilt_n_R <= TILT_MAX_R):
                                dtiltR = 0.0
                        else:
                            dpanR = dtiltR = 0.0
                    
                    else:
                        # ========== MPC CONTROLLER ==========
                        # MPC search for left camera
                        bestJL = 1e18
                        bestL = (0.0, 0.0)
                        for a in CAND:
                            for b in CAND:
                                dpan = a * MAX_STEP_DEG
                                dtilt = b * MAX_STEP_DEG
                                pan_n = panL + dpan
                                tilt_n = tiltL + dtilt
                                if not (PAN_MIN_L <= pan_n <= PAN_MAX_L and TILT_MIN_L <= tilt_n <= TILT_MAX_L):
                                    continue
                                Tn = T_WC_from_servo_with_slider_zeroed(
                                    T_WC_L_REF, pan_n, tilt_n,
                                    PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                                    sL, aL, SLIDER_CM_TO_M_L,
                                    p_C=(pC_L if USE_PIVOT else None),
                                    P_W0=(PW_L0 if USE_PIVOT else None),
                                )
                                J = cost_ptu_one_cam(K_L, D_L, wL, hL, Tn, P_pred, dpan, dtilt)
                                if J < bestJL:
                                    bestJL = J
                                    bestL = (dpan, dtilt)
                        dpanL, dtiltL = bestL
                        
                        # MPC search for right camera
                        bestJR = 1e18
                        bestR = (0.0, 0.0)
                        for a in CAND:
                            for b in CAND:
                                dpan = a * MAX_STEP_DEG
                                dtilt = b * MAX_STEP_DEG
                                pan_n = panR + dpan
                                tilt_n = tiltR + dtilt
                                if not (PAN_MIN_R <= pan_n <= PAN_MAX_R and TILT_MIN_R <= tilt_n <= TILT_MAX_R):
                                    continue
                                Tn = T_WC_from_servo_with_slider_zeroed(
                                    T_WC_R_REF, pan_n, tilt_n,
                                    PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                                    sR, aR, SLIDER_CM_TO_M_R,
                                    p_C=(pC_R if USE_PIVOT else None),
                                    P_W0=(PW_R0 if USE_PIVOT else None),
                                )
                                J = cost_ptu_one_cam(K_R, D_R, wR, hR, Tn, P_pred, dpan, dtilt)
                                if J < bestJR:
                                    bestJR = J
                                    bestR = (dpan, dtilt)
                        dpanR, dtiltR = bestR
                
                # Send PTU commands
                if abs(dpanL) > 0.01 or abs(dtiltL) > 0.01:
                    send_pan_tilt_delta(sock, lb, PTU_L, float(dpanL), float(dtiltL))
                    panL += dpanL
                    tiltL += dtiltL
                
                if abs(dpanR) > 0.01 or abs(dtiltR) > 0.01:
                    send_pan_tilt_delta(sock, lb, PTU_R, float(dpanR), float(dtiltR))
                    panR += dpanR
                    tiltR += dtiltR
                
                lb.poll_lines(sock, max_reads=2)
            
            # ========== 3D RECONSTRUCTION ==========
            if ENABLE_3D_RECON and (now - last_recon) >= RECON_PERIOD:
                last_recon = now
                print(f"\n[RECON] Starting reconstruction at t={now:.1f}s")
                
                # PnP-first alignment (fallback to model if unavailable)
                pnp_ok = False
                T_WC_L_align = None
                T_WC_R_align = None
                
                if idsL is not None and idsR is not None:
                    common_ids = set(idsL.flatten()).intersection(set(idsR.flatten()))
                    if ALLOWED_MARKERS is not None:
                        common_ids = [mid for mid in common_ids if int(mid) in ALLOWED_MARKERS]
                    if common_ids:
                        marker_id = int(list(common_ids)[0])
                        rvecL_pnp, tvecL_pnp, _ = find_marker_pose(
                            cornersL, idsL, marker_id, K_L, D_L, DEPTH_MARKER_SIZE_M
                        )
                        rvecR_pnp, tvecR_pnp, _ = find_marker_pose(
                            cornersR, idsR, marker_id, K_R, D_R, DEPTH_MARKER_SIZE_M
                        )
                        if tvecL_pnp is not None and tvecR_pnp is not None:
                            T_CM_L = make_T(rodrigues_to_R(rvecL_pnp), tvecL_pnp)
                            T_CM_R = make_T(rodrigues_to_R(rvecR_pnp), tvecR_pnp)
                            T_WC_L_align = invert_T(T_CM_L)  # camera -> marker(world)
                            T_WC_R_align = invert_T(T_CM_R)
                            pnp_ok = True
                
                # ---- Left Camera ----
                # Undistort and resize for YOLO and depth estimation
                frameL_rs, K_L_rs = undistort_and_resize(fL, K_L, D_L, (W_NEW, H_NEW))
                
                maskL = None
                if yolo_model is not None:
                    resL = yolo_model(frameL_rs, classes=YOLO_CLASS, imgsz=W_NEW, conf=YOLO_CONF)[0]
                    maskL = pick_best_person_mask(resL)
                    if maskL is not None:
                        print(f"[RECON L] YOLO detected person")
                
                # Depth estimation with piecewise linear calibration
                depthL_raw = depth_estimator.process_frame(frame=frameL_rs)
                if CALIBRATE_DEPTH_SCALE:
                    # Match system_total_reproduce: use original-frame ArUco + linear corner scaling
                    depthL_m = calibrate_depth_with_aruco_system_style(
                        depthL_raw, cornersL, idsL, K_L, D_L,
                        DEPTH_MARKER_SIZE_M, USE_METRIC_DEPTH,
                        SCALE_X, SCALE_Y, ALLOWED_MARKERS
                    )
                    print(f"[RECON L] Depth range after calibration: [{np.nanmin(depthL_m):.3f}, {np.nanmax(depthL_m):.3f}]m")
                else:
                    depthL_m = depth_to_metric(depthL_raw, USE_METRIC_DEPTH, depth_scale_L)
                    if now - last_recon < 2.0:
                        print(f"[RECON L] Using fixed scale={depth_scale_L:.3f}")
                
                # Generate pointcloud
                pcdL = pointcloud_from_rgb_depth(frameL_rs, depthL_m, K_L_rs, mask255=maskL, depth_trunc=DEPTH_TRUNC)
                print(f"[RECON L] Pointcloud: {len(pcdL.points)} points")
                
                # Check point cloud bounds for debugging
                if len(pcdL.points) > 0:
                    pts_L = np.asarray(pcdL.points)
                    print(f"[RECON L] Before transform - Z range: [{pts_L[:,2].min():.3f}, {pts_L[:,2].max():.3f}]m")
                
                # Transform to world coordinates
                if pnp_ok and T_WC_L_align is not None:
                    pcdL.transform(T_WC_L_align)
                else:
                    pcdL.transform(T_WC_L_cur)
                
                # ---- Right Camera ----
                # Undistort and resize for YOLO and depth estimation
                frameR_rs, K_R_rs = undistort_and_resize(fR, K_R, D_R, (W_NEW, H_NEW))
                
                maskR = None
                if yolo_model is not None:
                    resR = yolo_model(frameR_rs, classes=YOLO_CLASS, imgsz=W_NEW, conf=YOLO_CONF)[0]
                    maskR = pick_best_person_mask(resR)
                    if maskR is not None:
                        print(f"[RECON R] YOLO detected person")
                
                depthR_raw = depth_estimator.process_frame(frame=frameR_rs)
                if CALIBRATE_DEPTH_SCALE:
                    # Match system_total_reproduce: use original-frame ArUco + linear corner scaling
                    depthR_m = calibrate_depth_with_aruco_system_style(
                        depthR_raw, cornersR, idsR, K_R, D_R,
                        DEPTH_MARKER_SIZE_M, USE_METRIC_DEPTH,
                        SCALE_X, SCALE_Y, ALLOWED_MARKERS
                    )
                    print(f"[RECON R] Depth range after calibration: [{np.nanmin(depthR_m):.3f}, {np.nanmax(depthR_m):.3f}]m")
                else:
                    depthR_m = depth_to_metric(depthR_raw, USE_METRIC_DEPTH, depth_scale_R)
                    if now - last_recon < 2.0:
                        print(f"[RECON R] Using fixed scale={depth_scale_R:.3f}")
                
                pcdR = pointcloud_from_rgb_depth(frameR_rs, depthR_m, K_R_rs, mask255=maskR, depth_trunc=DEPTH_TRUNC)
                print(f"[RECON R] Pointcloud: {len(pcdR.points)} points")
                
                # Check point cloud bounds for debugging
                if len(pcdR.points) > 0:
                    pts_R = np.asarray(pcdR.points)
                    print(f"[RECON R] Before transform - Z range: [{pts_R[:,2].min():.3f}, {pts_R[:,2].max():.3f}]m")
                
                if pnp_ok and T_WC_R_align is not None:
                    pcdR.transform(T_WC_R_align)
                else:
                    pcdR.transform(T_WC_R_cur)
                
                # ---- Merge and downsample ----
                pcd_merged_new = pcdL + pcdR
                
                # Debug: check merged point cloud before downsampling
                if len(pcd_merged_new.points) > 0:
                    pts_merged = np.asarray(pcd_merged_new.points)
                    print(f"[RECON] Merged before downsample: {len(pts_merged)} points")
                    print(f"[RECON] Merged X range: [{pts_merged[:,0].min():.3f}, {pts_merged[:,0].max():.3f}]m")
                    print(f"[RECON] Merged Y range: [{pts_merged[:,1].min():.3f}, {pts_merged[:,1].max():.3f}]m")
                    print(f"[RECON] Merged Z range: [{pts_merged[:,2].min():.3f}, {pts_merged[:,2].max():.3f}]m")
                    
                    # Downsample
                    pcd_merged_new = pcd_merged_new.voxel_down_sample(voxel_size=VOXEL_SIZE)
                    print(f"[RECON] Merged: {len(pcd_merged_new.points)} points after downsampling")
                
                # Update visualization
                pcd_merged.points = pcd_merged_new.points
                pcd_merged.colors = pcd_merged_new.colors
                
                if not geom_added:
                    vis_merged.add_geometry(pcd_merged)
                    geom_added = True
                    vis_merged.reset_view_point(True)
                else:
                    vis_merged.update_geometry(pcd_merged)
                
                vis_merged.poll_events()
                vis_merged.update_renderer()
                
                # Save if enabled
                if SAVE_POINTCLOUDS:
                    filename = f"pointcloud_merged_{pcd_save_counter:03d}.ply"
                    o3d.io.write_point_cloud(filename, pcd_merged)
                    print(f"[SAVE] {filename}")
                    pcd_save_counter += 1
            
            # ========== Display ==========
            view = np.hstack([fL, fR])
            
            ctrl_mode = "P-CTRL" if USE_P_CONTROL else "MPC"
            status_text = "[FROZEN]" if DISABLE_CONTROL else f"{tag} [{ctrl_mode}]"
            cv2.putText(view, f"e_g={e_g:+.3f}m  sL={sL:+.2f}cm sR={sR:+.2f}cm  {status_text}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
            cv2.putText(view, f"panL={panL:.1f} tiltL={tiltL:.1f}   panR={panR:.1f} tiltR={tiltR:.1f}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,0), 2)
            if ENABLE_3D_RECON:
                cv2.putText(view, f"3D: {len(pcd_merged.points)} points",
                            (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,255,0), 2)
            if DISABLE_CONTROL:
                cv2.putText(view, "CONTROL DISABLED - 3D RECON ONLY",
                            (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,0,255), 2)
            
            cv2.imshow("MPC Control + 3D Reconstruction", view)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            
            # Update memory
            P_prev = P_filt.copy()
            t_prev = now
    
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
    finally:
        sock.close()
        capL.release()
        capR.release()
        cv2.destroyAllWindows()
        if ENABLE_3D_RECON:
            vis_merged.destroy_window()
        print("[INFO] Shutdown complete.")

if __name__ == "__main__":
    main()
