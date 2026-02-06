"""
Integrated System: 5-Step MPC Control + 3D Reconstruction
Multi-step prediction MPC for PTU, keeping slider outer loop unchanged
"""
import time
import sys
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from ultralytics import YOLO
import itertools

# Add paths for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent.parent / "System_Final"))
sys.path.insert(0, str(script_dir.parent))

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
ARDUINO_IP = "192.168.137.33"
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

# ---- Depth calibration markers ----
ALLOWED_MARKERS = [7]
DEPTH_MARKER_SIZE_M = 0.10

# ---- Servo reference angles ----
PAN_REF_L, TILT_REF_L = 120.0, 0.0
PAN_REF_R, TILT_REF_R = 45.0, 15.0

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
BOOT_SETTLE_S = 0.08

S_MIN = -BOOT_TARGET_CM
S_MAX = TRAVEL_CM - BOOT_TARGET_CM

# =========================
# 3) OUTER LOOP (stepper)
# =========================
SLIDER_PERIOD = 0.6
COOLDOWN_S = 0.8
DEADBAND_M = 0.05
STEP_G_M   = 0.005
MAX_CMD_CM = 1.0
POS_LPF_ALPHA = 0.7

LIMIT_MARGIN_CM = 0.5

# =========================
# 4) INNER LOOP (5-STEP MPC)
# =========================
PTU_PERIOD = 0.25
MAX_STEP_DEG = 2.0
CAND = [-1.0, 0.0, +1.0]  # Action primitives

# Multi-step MPC settings
MPC_HORIZON = 5  # Prediction/control horizon
MPC_MAX_COMBINATIONS = 3**MPC_HORIZON  # 3^5 = 243 per axis

HOLD_DB_ENTER_PX = 25.0
HOLD_DB_EXIT_PX  = 40.0
VEL_ENTER_MPS = 0.08
HOLD_MIN_S = 0.6

# Cost weights
W_CENTER = 1.0
W_VIEW = 0.0
W_SMOOTH = 0.05
W_TERMINAL = 2.0  # Terminal cost weight
OUT_PEN = 1e6

EPS = 1e-6

# =========================
# 5) 3D RECONSTRUCTION CONFIG
# =========================
ENABLE_3D_RECON = True
RECON_PERIOD = 1.0

DISABLE_CONTROL = False

USE_YOLO_SEG = True
YOLO_MODEL = "yolo11n-seg.pt"
YOLO_CONF = 0.7
YOLO_CLASS = [0]

USE_METRIC_DEPTH = False

if USE_METRIC_DEPTH:
    from depth_estimation_model2_metric_self16 import DepthEstimationModel
else:
    from depth_estimation_model2 import DepthEstimationModel

USE_LOW_RES = False
W_NEW, H_NEW = (224, 224) if USE_LOW_RES else (448, 448)

W_ORIG, H_ORIG = CAM_W, CAM_H
SCALE_X = W_NEW / W_ORIG
SCALE_Y = H_NEW / H_ORIG

CALIBRATE_DEPTH_SCALE = True
USE_UNIFIED_SCALE = False
DEPTH_TRUNC = 3.0

VOXEL_SIZE = 0.01
SAVE_POINTCLOUDS = True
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
# POSE MODEL
# =========================
def T_WC_from_servo_with_slider_zeroed(T_WC_ref, pan_deg, tilt_deg,
                                        pan_sign, tilt_sign, pan_ref_deg, tilt_ref_deg,
                                        slider_cm, axis_world, slider_scale,
                                        p_C=None, P_W0=None):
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

def flush_stepper_reply(lb, sock, timeout_s=0.12):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        lines = lb.poll_lines(sock, max_reads=50)
        if not lines:
            time.sleep(0.005)

def boot_to_mid(sock, lb):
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
    return target, target

# =========================
# STAGE COST FUNCTION (single step)
# =========================
def stage_cost_ptu_one_cam(K, dist, img_w, img_h, T_WC, P_h_W, dpan_cmd, dtilt_cmd):
    """Single-step stage cost for MPC"""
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
    
    vv = P_c / (np.linalg.norm(P_c) + 1e-12)
    J_view = float((1.0 - vv[2]) ** 2)
    
    J_smooth = float(dpan_cmd*dpan_cmd + dtilt_cmd*dtilt_cmd)
    return W_CENTER*J_center + W_VIEW*J_view + W_SMOOTH*J_smooth

# =========================
# MULTI-STEP MPC TRAJECTORY EVALUATION
# =========================
def evaluate_ptu_trajectory(
    action_seq_pan, action_seq_tilt,
    pan_init, tilt_init,
    K, dist, img_w, img_h,
    T_WC_ref, pan_sign, tilt_sign, pan_ref, tilt_ref,
    slider_cm, axis_world, slider_scale,
    p_C, P_W0,
    P_target_init, V_target,
    pan_min, pan_max, tilt_min, tilt_max
):
    """
    Evaluate a multi-step trajectory for one PTU
    
    Args:
        action_seq_pan: list of action indices for pan (length N)
        action_seq_tilt: list of action indices for tilt (length N)
        pan_init, tilt_init: initial angles
        P_target_init: initial target position [x, y, z]
        V_target: target velocity [vx, vy, vz]
        
    Returns:
        total_cost: accumulated cost over horizon
    """
    total_cost = 0.0
    pan = pan_init
    tilt = tilt_init
    P_target = P_target_init.copy()
    
    for k in range(len(action_seq_pan)):
        # Action to angle delta
        dpan = CAND[action_seq_pan[k]] * MAX_STEP_DEG
        dtilt = CAND[action_seq_tilt[k]] * MAX_STEP_DEG
        
        # Apply action
        pan_new = pan + dpan
        tilt_new = tilt + dtilt
        
        # Check constraints
        if not (pan_min <= pan_new <= pan_max):
            return OUT_PEN
        if not (tilt_min <= tilt_new <= tilt_max):
            return OUT_PEN
        
        # Compute camera pose
        T_WC = T_WC_from_servo_with_slider_zeroed(
            T_WC_ref, pan_new, tilt_new,
            pan_sign, tilt_sign, pan_ref, tilt_ref,
            slider_cm, axis_world, slider_scale,
            p_C=p_C, P_W0=P_W0
        )
        
        # Stage cost
        cost_k = stage_cost_ptu_one_cam(K, dist, img_w, img_h, T_WC, P_target, dpan, dtilt)
        
        # Terminal cost (higher weight on final step)
        if k == len(action_seq_pan) - 1:
            cost_k *= W_TERMINAL
        
        total_cost += cost_k
        
        # Update for next step
        pan = pan_new
        tilt = tilt_new
        
        # Predict target motion (constant velocity model)
        P_target = P_target + V_target * PTU_PERIOD
    
    return total_cost

# =========================
# 5-STEP MPC SOLVER (Grid Search)
# =========================
def solve_mpc_grid_search(
    pan_init, tilt_init,
    K, dist, img_w, img_h,
    T_WC_ref, pan_sign, tilt_sign, pan_ref, tilt_ref,
    slider_cm, axis_world, slider_scale,
    p_C, P_W0,
    P_target, V_target,
    pan_min, pan_max, tilt_min, tilt_max,
    horizon=MPC_HORIZON
):
    """
    Grid search MPC: enumerate all action sequences, return best first action
    
    Returns:
        best_dpan, best_dtilt: optimal first step actions
    """
    best_cost = float('inf')
    best_first_pan = 0
    best_first_tilt = 0
    
    # Generate all possible action sequences
    # Each action is an index into CAND
    num_actions = len(CAND)
    
    # Enumerate all combinations (3^horizon for each axis)
    for pan_actions in itertools.product(range(num_actions), repeat=horizon):
        for tilt_actions in itertools.product(range(num_actions), repeat=horizon):
            # Evaluate this trajectory
            cost = evaluate_ptu_trajectory(
                pan_actions, tilt_actions,
                pan_init, tilt_init,
                K, dist, img_w, img_h,
                T_WC_ref, pan_sign, tilt_sign, pan_ref, tilt_ref,
                slider_cm, axis_world, slider_scale,
                p_C, P_W0,
                P_target, V_target,
                pan_min, pan_max, tilt_min, tilt_max
            )
            
            if cost < best_cost:
                best_cost = cost
                best_first_pan = pan_actions[0]
                best_first_tilt = tilt_actions[0]
    
    # Convert best first action to angle delta
    dpan = CAND[best_first_pan] * MAX_STEP_DEG
    dtilt = CAND[best_first_tilt] * MAX_STEP_DEG
    
    return dpan, dtilt, best_cost

# =========================
# 3D RECONSTRUCTION FUNCTIONS (unchanged)
# =========================
def undistort_and_resize(frame_bgr, K, D, size_new):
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
    dm = np.asarray(depth_map, dtype=np.float32)
    if dm.ndim == 3:
        dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not use_metric_depth:
        dm = 1.0 / (dm + EPS)
    dm = dm * float(scale_factor)
    return dm

def pointcloud_from_rgb_depth(rgb_bgr, depth_m, K_rs, mask255=None, depth_trunc=3.0):
    depth_use = depth_m.copy()
    if mask255 is not None:
        m = (mask255 > 0)
        depth_use[~m] = 0.0
    
    depth_use = np.clip(depth_use, 0.0, depth_trunc).astype(np.float32)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    
    rgb_o3d = o3d.geometry.Image(rgb)
    depth_o3d = o3d.geometry.Image(depth_use)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d,
        depth_scale=1.0,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False
    )
    
    h, w = depth_use.shape
    fx, fy = K_rs[0, 0], K_rs[1, 1]
    cx, cy = K_rs[0, 2], K_rs[1, 2]
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)
    return pcd

def calibrate_depth_with_aruco_system_style(depth_raw, corners_orig, ids_orig, K, D,
                                              marker_size_m, use_metric_depth,
                                              scale_x, scale_y, allowed_markers=None):
    """Match system_total_reproduce depth calibration"""
    if ids_orig is None or len(ids_orig) == 0:
        return depth_to_metric(depth_raw, use_metric_depth, 1.0)
    
    scales = []
    for i, mid in enumerate(ids_orig.flatten()):
        if allowed_markers and (int(mid) not in allowed_markers):
            continue
        
        rvec, tvec, _ = find_marker_pose(corners_orig, ids_orig, int(mid), K, D, marker_size_m)
        if tvec is None:
            continue
        
        Z_true = float(tvec[2, 0])
        if Z_true < 0.1 or Z_true > 5.0:
            continue
        
        corn_orig = corners_orig[i].reshape(-1, 2)
        corn_rs = corn_orig * np.array([scale_x, scale_y])
        
        u_rs = corn_rs[:, 0]
        v_rs = corn_rs[:, 1]
        
        h_raw, w_raw = depth_raw.shape
        valid_mask = (u_rs >= 0) & (u_rs < w_raw) & (v_rs >= 0) & (v_rs < h_raw)
        if not valid_mask.any():
            continue
        
        u_int = u_rs[valid_mask].astype(int)
        v_int = v_rs[valid_mask].astype(int)
        
        depth_vals = depth_raw[v_int, u_int]
        Z_pred = np.median(depth_vals)
        
        if use_metric_depth:
            scale = Z_true / (Z_pred + 1e-9)
        else:
            scale = Z_true * (Z_pred + 1e-9)
        
        if 0.1 < scale < 10.0:
            scales.append(scale)
    
    final_scale = np.median(scales) if scales else 1.0
    return depth_to_metric(depth_raw, use_metric_depth, final_scale)

# =========================
# MAIN LOOP
# =========================
def main():
    global pcd_save_counter
    
    # Initialize hardware
    print("[INIT] Opening cameras...")
    capL = open_camera(CAM_INDEX_L, CAM_W, CAM_H)
    capR = open_camera(CAM_INDEX_R, CAM_W, CAM_H)
    
    print("[INIT] Connecting to Arduino...")
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    
    # Initialize depth estimator
    print("[INIT] Loading depth estimation model...")
    depth_estimator = DepthEstimationModel(
        model_type="depth_anything_v2_vits",
        model_path="model/depth_anything_v2_vits_openvino_metric_fp16_224.xml" if USE_METRIC_DEPTH 
                   else None,
        device="GPU"
    )
    
    # Initialize YOLO
    yolo_model = None
    if USE_YOLO_SEG:
        print(f"[INIT] Loading YOLO model: {YOLO_MODEL}")
        yolo_model = YOLO(YOLO_MODEL)
    
    # Initialize ArUco detector
    detector_dict = make_aruco_detector(ARUCO_DICT_NAME)
    
    # Initialize Open3D visualizer
    pcd_merged = o3d.geometry.PointCloud()
    geom_added = False
    
    if ENABLE_3D_RECON:
        vis_merged = o3d.visualization.Visualizer()
        vis_merged.create_window("Merged Pointcloud (5-Step MPC)", width=960, height=720)
    
    # Boot to mid
    if BOOT_TO_MID:
        sL_abs, sR_abs = boot_to_mid(sock, lb)
    else:
        sL_abs = sR_abs = 0.0
    
    # Zeroed slider coords
    sL = sR = 0.0
    aL = axisL_out_world
    aR = axisR_out_world
    
    # Pivot points
    pC_L_use = pC_L if USE_PIVOT else None
    pC_R_use = pC_R if USE_PIVOT else None
    PW_L0 = PW_L if USE_PIVOT else None
    PW_R0 = PW_R if USE_PIVOT else None
    
    # Get initial PTU angles
    resp = request_angles(sock, lb)
    panL, tiltL = resp.get(PTU_L, (PAN_REF_L, TILT_REF_L))
    panR, tiltR = resp.get(PTU_R, (PAN_REF_R, TILT_REF_R))
    
    # State tracking
    P_prev = None
    t_prev = time.time()
    V_filt = np.array([0.0, 0.0, 0.0])
    
    last_outer = time.time()
    last_inner = time.time()
    last_recon = 0.0
    
    hold_center = False
    hold_until = 0.0
    
    print("\n[MPC] 5-Step Grid Search MPC Active")
    print(f"[MPC] Horizon: {MPC_HORIZON} steps")
    print(f"[MPC] Search space: {3**MPC_HORIZON} combinations per PTU axis")
    print("[READY] Press 'q' to quit.\n")
    
    try:
        while True:
            now = time.time()
            dt = now - t_prev
            
            # Read frames
            fL = read_frame(capL)
            fR = read_frame(capR)
            if (fL is None) or (fR is None):
                break
            
            hL, wL = fL.shape[:2]
            hR, wR = fR.shape[:2]
            
            # Detect ArUco markers
            cornersL, idsL = detect_markers(fL, detector_dict)
            cornersR, idsR = detect_markers(fR, detector_dict)
            
            # Get current camera poses
            T_WC_L_cur = T_WC_from_servo_with_slider_zeroed(
                T_WC_L_REF, panL, tiltL,
                PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                sL, aL, SLIDER_CM_TO_M_L,
                p_C=pC_L_use, P_W0=PW_L0
            )
            T_WC_R_cur = T_WC_from_servo_with_slider_zeroed(
                T_WC_R_REF, panR, tiltR,
                PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                sR, aR, SLIDER_CM_TO_M_R,
                p_C=pC_R_use, P_W0=PW_R0
            )
            
            # Detect human marker
            P_raw = None
            if idsL is not None:
                rvec, tvec, _ = find_marker_pose(cornersL, idsL, HUMAN_MARKER_ID, K_L, D_L, HUMAN_MARKER_SIZE_M)
                if tvec is not None:
                    P_c = tvec.reshape(3,)
                    P_raw = (T_WC_L_cur @ np.array([P_c[0], P_c[1], P_c[2], 1.0]))[:3]
            
            if (P_raw is None) and (idsR is not None):
                rvec, tvec, _ = find_marker_pose(cornersR, idsR, HUMAN_MARKER_ID, K_R, D_R, HUMAN_MARKER_SIZE_M)
                if tvec is not None:
                    P_c = tvec.reshape(3,)
                    P_raw = (T_WC_R_cur @ np.array([P_c[0], P_c[1], P_c[2], 1.0]))[:3]
            
            # Filter position
            if P_raw is not None:
                if P_prev is None:
                    P_filt = P_raw.copy()
                else:
                    P_filt = POS_LPF_ALPHA * P_raw + (1 - POS_LPF_ALPHA) * P_prev
            else:
                if P_prev is not None:
                    P_filt = P_prev.copy()
                else:
                    P_filt = np.array([0.0, 0.0, 1.0])
            
            # Estimate velocity
            if P_prev is not None and dt > 1e-6:
                V_raw = (P_filt - P_prev) / dt
                V_filt = 0.3 * V_raw + 0.7 * V_filt  # Smooth velocity
            
            # Predict future position
            P_pred = P_filt + V_filt * PTU_PERIOD
            
            # Compute distance error
            e_g = np.linalg.norm(P_filt[:2])
            speed = np.linalg.norm(V_filt)
            
            # ========== OUTER LOOP (SLIDER) ==========
            tag = "IDLE"
            if (not DISABLE_CONTROL) and ((now - last_outer) >= SLIDER_PERIOD):
                last_outer = now
                
                if (now > COOLDOWN_S) and (abs(e_g) > DEADBAND_M):
                    tag = "TRACK"
                    cmd_L = np.clip(-STEP_G_M * e_g / SLIDER_CM_TO_M_L, -MAX_CMD_CM, MAX_CMD_CM)
                    cmd_R = np.clip(+STEP_G_M * e_g / SLIDER_CM_TO_M_R, -MAX_CMD_CM, MAX_CMD_CM)
                    
                    # Limit checks
                    if (sL + cmd_L) < (S_MIN + LIMIT_MARGIN_CM):
                        cmd_L = 0.0
                    if (sL + cmd_L) > (S_MAX - LIMIT_MARGIN_CM):
                        cmd_L = 0.0
                    if (sR + cmd_R) < (S_MIN + LIMIT_MARGIN_CM):
                        cmd_R = 0.0
                    if (sR + cmd_R) > (S_MAX - LIMIT_MARGIN_CM):
                        cmd_R = 0.0
                    
                    if abs(cmd_L) > 1e-6:
                        send_stepper_delta_cm(sock, STEPPER_L, OUT_SIGN_L * cmd_L)
                        sL += cmd_L
                    if abs(cmd_R) > 1e-6:
                        send_stepper_delta_cm(sock, STEPPER_R, OUT_SIGN_R * cmd_R)
                        sR += cmd_R
                    
                    flush_stepper_reply(lb, sock, timeout_s=0.12)
            
            # ========== INNER LOOP (PTU 5-STEP MPC) ==========
            if (not DISABLE_CONTROL) and ((now - last_inner) >= PTU_PERIOD):
                last_inner = now
                
                # Check hold condition
                e_center = None
                if P_raw is not None:
                    errs = []
                    for T_cur, K, D, w, h in [(T_WC_L_cur, K_L, D_L, wL, hL), 
                                                (T_WC_R_cur, K_R, D_R, wR, hR)]:
                        T_CW = invert_T(T_cur)
                        P_c = (T_CW @ np.array([P_filt[0], P_filt[1], P_filt[2], 1.0]))[:3]
                        uv = project_point(K, D, P_c)
                        if uv is not None:
                            err = np.linalg.norm([uv[0] - w*0.5, uv[1] - h*0.5])
                            errs.append(err)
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
                    # ========== 5-STEP MPC FOR LEFT CAMERA ==========
                    dpanL, dtiltL, costL = solve_mpc_grid_search(
                        panL, tiltL,
                        K_L, D_L, wL, hL,
                        T_WC_L_REF, PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                        sL, aL, SLIDER_CM_TO_M_L,
                        pC_L_use, PW_L0,
                        P_pred, V_filt,
                        PAN_MIN_L, PAN_MAX_L, TILT_MIN_L, TILT_MAX_L
                    )
                    
                    # ========== 5-STEP MPC FOR RIGHT CAMERA ==========
                    dpanR, dtiltR, costR = solve_mpc_grid_search(
                        panR, tiltR,
                        K_R, D_R, wR, hR,
                        T_WC_R_REF, PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                        sR, aR, SLIDER_CM_TO_M_R,
                        pC_R_use, PW_R0,
                        P_pred, V_filt,
                        PAN_MIN_R, PAN_MAX_R, TILT_MIN_R, TILT_MAX_R
                    )
                    
                    print(f"[MPC] L_cost={costL:.1f}, R_cost={costR:.1f}")
                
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
                
                # PnP alignment
                pnp_ok = True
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
                            T_WC_L_align = invert_T(T_CM_L)
                            T_WC_R_align = invert_T(T_CM_R)
                            pnp_ok = True
                
                # Left camera
                frameL_rs, K_L_rs = undistort_and_resize(fL, K_L, D_L, (W_NEW, H_NEW))
                
                maskL = None
                if yolo_model is not None:
                    resL = yolo_model(frameL_rs, classes=YOLO_CLASS, imgsz=W_NEW, conf=YOLO_CONF)[0]
                    maskL = pick_best_person_mask(resL)
                
                depthL_raw = depth_estimator.process_frame(frame=frameL_rs)
                if CALIBRATE_DEPTH_SCALE:
                    depthL_m = calibrate_depth_with_aruco_system_style(
                        depthL_raw, cornersL, idsL, K_L, D_L,
                        DEPTH_MARKER_SIZE_M, USE_METRIC_DEPTH,
                        SCALE_X, SCALE_Y, ALLOWED_MARKERS
                    )
                else:
                    depthL_m = depth_to_metric(depthL_raw, USE_METRIC_DEPTH, 1.0)
                
                pcdL = pointcloud_from_rgb_depth(frameL_rs, depthL_m, K_L_rs, mask255=maskL, depth_trunc=DEPTH_TRUNC)
                
                if pnp_ok and T_WC_L_align is not None:
                    pcdL.transform(T_WC_L_align)
                else:
                    pcdL.transform(T_WC_L_cur)
                
                # Right camera
                frameR_rs, K_R_rs = undistort_and_resize(fR, K_R, D_R, (W_NEW, H_NEW))
                
                maskR = None
                if yolo_model is not None:
                    resR = yolo_model(frameR_rs, classes=YOLO_CLASS, imgsz=W_NEW, conf=YOLO_CONF)[0]
                    maskR = pick_best_person_mask(resR)
                
                depthR_raw = depth_estimator.process_frame(frame=frameR_rs)
                if CALIBRATE_DEPTH_SCALE:
                    depthR_m = calibrate_depth_with_aruco_system_style(
                        depthR_raw, cornersR, idsR, K_R, D_R,
                        DEPTH_MARKER_SIZE_M, USE_METRIC_DEPTH,
                        SCALE_X, SCALE_Y, ALLOWED_MARKERS
                    )
                else:
                    depthR_m = depth_to_metric(depthR_raw, USE_METRIC_DEPTH, 1.0)
                
                pcdR = pointcloud_from_rgb_depth(frameR_rs, depthR_m, K_R_rs, mask255=maskR, depth_trunc=DEPTH_TRUNC)
                
                if pnp_ok and T_WC_R_align is not None:
                    pcdR.transform(T_WC_R_align)
                else:
                    pcdR.transform(T_WC_R_cur)
                
                # Merge and downsample
                pcd_merged_new = pcdL + pcdR
                
                if len(pcd_merged_new.points) > 0:
                    pcd_merged_new = pcd_merged_new.voxel_down_sample(voxel_size=VOXEL_SIZE)
                    print(f"[RECON] Merged: {len(pcd_merged_new.points)} points")
                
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
                
                if SAVE_POINTCLOUDS:
                    filename = f"pointcloud_mpc5_{pcd_save_counter:03d}.ply"
                    o3d.io.write_point_cloud(filename, pcd_merged)
                    print(f"[SAVE] {filename}")
                    pcd_save_counter += 1
            
            # ========== Display ==========
            view = np.hstack([fL, fR])
            
            status_text = "[FROZEN]" if DISABLE_CONTROL else f"{tag} [5-MPC]"
            cv2.putText(view, f"e_g={e_g:+.3f}m  sL={sL:+.2f}cm sR={sR:+.2f}cm  {status_text}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
            cv2.putText(view, f"panL={panL:.1f} tiltL={tiltL:.1f}   panR={panR:.1f} tiltR={tiltR:.1f}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,0), 2)
            if ENABLE_3D_RECON:
                cv2.putText(view, f"3D: {len(pcd_merged.points)} points",
                            (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,255,0), 2)
            
            cv2.imshow("5-Step MPC Control + 3D Reconstruction", view)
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
