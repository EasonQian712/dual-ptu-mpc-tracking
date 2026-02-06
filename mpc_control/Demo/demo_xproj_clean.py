# import time
# import numpy as np
# import cv2
# from utils_demo import (
#     open_camera, read_frame,
#     make_aruco_detector, detect_markers, find_marker_pose,
#     connect_to_arduino, request_angles, send_pan_tilt_delta,
#     invert_T, project_point,
#     ArduinoLineBuffer,
# )
# # =========================
# # Config (按你的系统改这里)
# # =========================
# LEFT_CAM_INDEX  = 2
# RIGHT_CAM_INDEX = 1

# # ArUco
# ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"   # 你也可以换成 DICT_ARUCO_ORIGINAL 等
# ARUCO_ID_TARGET = 31           # None=检测到的第一个；或填具体ID如 0/1/2
# MARKER_SIZE_M   = 0.072          # 物理边长(米)，务必真实

# # 参考外参文件（相机在“参考角度 + 参考slider位置”时的 T_WC）
# T_WC_L_REF_FILE = "T_WC_L_REF.npy"
# T_WC_R_REF_FILE = "T_WC_R_REF.npy"

# # 内参文件
# INTR_L_FILE = "left_intrinsics.npz"
# INTR_R_FILE = "right_intrinsics.npz"

# # ===== PTU角度读取（如果你有 utils_demo，就用；没有就走手动模式）=====
# USE_UTILS_DEMO = True
# ARDUINO_IP   = "192.168.137.177"
# ARDUINO_PORT = 5000
# PTU_L_ID = 2
# PTU_R_ID = 1

# # PTU角度参考值 & 符号（一定要与你的机械定义一致）
# PAN_SIGN_L  = -1
# TILT_SIGN_L = +1
# PAN_SIGN_R  = -1
# TILT_SIGN_R = +1

# PAN_REF_L_DEG  = 120.0
# TILT_REF_L_DEG = 0.0
# PAN_REF_R_DEG  = 45.0
# TILT_REF_R_DEG = 15.0

# # 旋转轴定义（按你之前的函数：默认 pan绕y，tilt绕x）
# AXIS_PAN  = "y"
# AXIS_TILT = "x"
# ORDER     = "pan_then_tilt"   # 或 tilt_then_pan
# SIDE_MUL  = "right"          # 推荐 right: R = R_ref @ R_inc

# # pivot（可选）：没有就先关掉。打开后需要你提供 p_C 与 P_W
# USE_PIVOT = False
# # 这两个如果 USE_PIVOT=True 就要填/加载
# PIVOT_pC_L = np.load("pivot_pC_L.npy").astype(np.float64).reshape(3,)
# PIVOT_PW_L = np.load("pivot_PW_L.npy").astype(np.float64).reshape(3,)
# PIVOT_pC_R = np.load("pivot_pC_R.npy").astype(np.float64).reshape(3,)
# PIVOT_PW_R = np.load("pivot_PW_R.npy").astype(np.float64).reshape(3,)


# # =========================
# # Math helpers
# # =========================
# def Rx(th):
#     c, s = np.cos(th), np.sin(th)
#     return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=float)

# def Ry(th):
#     c, s = np.cos(th), np.sin(th)
#     return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=float)

# def Rz(th):
#     c, s = np.cos(th), np.sin(th)
#     return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=float)

# def R_axis(axis, th):
#     if axis == "x": return Rx(th)
#     if axis == "y": return Ry(th)
#     if axis == "z": return Rz(th)
#     raise ValueError(axis)

# def invert_T(T):
#     R = T[:3,:3]
#     t = T[:3,3]
#     Ti = np.eye(4, dtype=float)
#     Ti[:3,:3] = R.T
#     Ti[:3,3]  = -R.T @ t
#     return Ti

# def uv_from_world(K, dist, T_WC, P_W):
#     """project P_W (3,) into image using T_WC (camera->world)."""
#     P_W = np.asarray(P_W, float).reshape(3,1)

#     # world->camera
#     T_CW = invert_T(T_WC)
#     R_CW = T_CW[:3,:3]
#     t_CW = T_CW[:3,3].reshape(3,1)

#     rvec, _ = cv2.Rodrigues(R_CW)
#     imgpts, _ = cv2.projectPoints(P_W.reshape(1,3), rvec, t_CW, K, dist)
#     uv = imgpts.reshape(2,)
#     return uv

# def cross_reproj_err(K, dist, T_WC, P_W, uv_meas):
#     if P_W is None or uv_meas is None:
#         return None
#     uv_pred = uv_from_world(K, dist, T_WC, P_W)
#     return float(np.linalg.norm(uv_pred - uv_meas))


# # =========================
# # Your T_WC update (clean)
# # =========================
# def T_WC_from_servo(
#     T_WC_ref,
#     pan_deg, tilt_deg,
#     pan_sign, tilt_sign,
#     pan_ref_deg, tilt_ref_deg,
#     p_C=None, P_W=None,
#     axis_pan="y", axis_tilt="x",
#     order="pan_then_tilt",
#     side="right"
# ):
#     d_pan  = np.deg2rad(float(pan_sign)  * (float(pan_deg)  - float(pan_ref_deg)))
#     d_tilt = np.deg2rad(float(tilt_sign) * (float(tilt_deg) - float(tilt_ref_deg)))

#     R_ref = T_WC_ref[:3, :3]
#     t_ref = T_WC_ref[:3, 3].copy()

#     R_pan  = R_axis(axis_pan,  d_pan)
#     R_tilt = R_axis(axis_tilt, d_tilt)

#     if order == "pan_then_tilt":
#         R_inc = R_pan @ R_tilt
#     elif order == "tilt_then_pan":
#         R_inc = R_tilt @ R_pan
#     else:
#         raise ValueError(order)

#     if side == "right":
#         R = R_ref @ R_inc
#     elif side == "left":
#         R = R_inc @ R_ref
#     else:
#         raise ValueError(side)

#     if (p_C is not None) and (P_W is not None):
#         p_C = np.asarray(p_C, float).reshape(3,)
#         P_W = np.asarray(P_W, float).reshape(3,)
#         t = P_W - R @ p_C
#     else:
#         t = t_ref

#     T = np.eye(4, dtype=float)
#     T[:3, :3] = R
#     T[:3, 3]  = t
#     return T


# # =========================
# # ArUco pose estimation
# # =========================
# def get_aruco_dict(name):
#     d = getattr(cv2.aruco, name, None)
#     if d is None:
#         raise ValueError(f"Bad ARUCO_DICT_NAME: {name}")
#     return cv2.aruco.getPredefinedDictionary(d)

# def detect_marker(frame, aruco_dict, target_id=None):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     params = cv2.aruco.DetectorParameters()
#     detector = cv2.aruco.ArucoDetector(aruco_dict, params)
#     corners, ids, _ = detector.detectMarkers(gray)

#     if ids is None or len(ids) == 0:
#         return None, None

#     ids = ids.flatten().tolist()
#     if target_id is None:
#         idx = 0
#     else:
#         if target_id not in ids:
#             return None, None
#         idx = ids.index(target_id)

#     c = corners[idx].reshape(4,2)
#     mid = c.mean(axis=0)  # (u,v)
#     return c, mid

# def solve_pnp_marker(K, dist, corners_2d, marker_size_m):
#     """Return rvec,tvec and reproj rms for 4 corners."""
#     s = marker_size_m
#     obj = np.array([
#         [-s/2, -s/2, 0],
#         [ s/2, -s/2, 0],
#         [ s/2,  s/2, 0],
#         [-s/2,  s/2, 0],
#     ], dtype=np.float32)

#     img = corners_2d.astype(np.float32)

#     ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist)  # , flags=cv2.SOLVEPNP_IPPE_SQUARE
#     if not ok:
#         return None, None, None

#     proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
#     proj = proj.reshape(-1,2)
#     rms = float(np.sqrt(np.mean(np.sum((proj - img)**2, axis=1))))
#     return rvec, tvec.reshape(3,), rms


# # =========================
# # main
# # =========================
# def sanity_check_K(K, frame_shape, name):
#     h, w = frame_shape[:2]
#     cx, cy = float(K[0,2]), float(K[1,2])
#     if cx < 0 or cx > w or cy < 0 or cy > h:
#         print(f"[WARN] {name}: K principal point (cx,cy)=({cx:.1f},{cy:.1f}) not inside image (w,h)=({w},{h}).")
#         print("       ==> 90% 是你处理/显示时缩放了图像，但K还是原分辨率；或你加载了不匹配的内参文件。")

# def try_import_utils():
#     if not USE_UTILS_DEMO:
#         return None
#     try:
#         import utils_demo as U
#         return U
#     except Exception as e:
#         print("[WARN] utils_demo import failed -> switch to manual angle mode.")
#         print("       error:", e)
#         return None

# def main():
#     # load intrinsics
#     intrL = np.load(INTR_L_FILE)
#     K_L = intrL["K"].astype(np.float64)
#     D_L = intrL["dist"].astype(np.float64).reshape(-1)

#     intrR = np.load(INTR_R_FILE)
#     K_R = intrR["K"].astype(np.float64)
#     D_R = intrR["dist"].astype(np.float64).reshape(-1)

#     # load reference extrinsics
#     T_WC_L_REF = np.load(T_WC_L_REF_FILE).astype(np.float64)
#     T_WC_R_REF = np.load(T_WC_R_REF_FILE).astype(np.float64)

#     # open cameras
#     capL = open_camera(LEFT_CAM_INDEX, 640, 480)
#     capR = open_camera(RIGHT_CAM_INDEX, 640, 480)
#     if not capL.isOpened() or not capR.isOpened():
#         raise RuntimeError("Cannot open cameras. Check indices.")

#     aruco_dict = get_aruco_dict(ARUCO_DICT_NAME)

#     U = try_import_utils()
#     sock = None
#     linebuf = None
#     if U is not None:
#         sock = U.connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
#         linebuf = U.ArduinoLineBuffer()
#         # 读一下欢迎信息
#         try:
#             hello = linebuf.readline(timeout=1.0)
#             if hello:
#                 print("[BOOT RX]", hello.strip())
#         except Exception:
#             pass

#     print("\n===== RUNNING XPROJ DIAGNOSTIC =====")
#     print("Press ESC to quit.")
#     print("If utils_demo not available, angles will stay at REF (manual mode).")
#     print("====================================\n")

#     while True:
#         okL, frameL = capL.read()
#         okR, frameR = capR.read()
#         if not okL or not okR:
#             print("[WARN] frame grab failed")
#             time.sleep(0.05)
#             continue

#         sanity_check_K(K_L, frameL.shape, "LEFT")
#         sanity_check_K(K_R, frameR.shape, "RIGHT")

#         # angles
#         panL, tiltL = PAN_REF_L_DEG, TILT_REF_L_DEG
#         panR, tiltR = PAN_REF_R_DEG, TILT_REF_R_DEG
#         if U is not None:
#             try:
#                 p1, t1, p2, t2 = U.request_angles(sock, linebuf, timeout_s=1.0)
#                 if PTU_L_ID == 1:
#                     panL, tiltL = p1, t1
#                 else:
#                     panL, tiltL = p2, t2

#                 if PTU_R_ID == 1:
#                     panR, tiltR = p1, t1
#                 else:
#                     panR, tiltR = p2, t2
#             except Exception as e:
#                 print("[WARN] request_angles failed -> hold ref angles. err:", e)

#         # detect markers
#         cL, uvL = detect_marker(frameL, aruco_dict, ARUCO_ID_TARGET)
#         cR, uvR = detect_marker(frameR, aruco_dict, ARUCO_ID_TARGET)

#         # estimate marker pose in each camera and get P_W from each
#         P_W_L = None
#         P_W_R = None
#         rmsL = None
#         rmsR = None

#         # update T_WC
#         if USE_PIVOT:
#             T_WC_L = T_WC_from_servo(T_WC_L_REF, panL, tiltL, PAN_SIGN_L, TILT_SIGN_L,
#                                      PAN_REF_L_DEG, TILT_REF_L_DEG,
#                                      p_C=PIVOT_pC_L, P_W=PIVOT_PW_L,
#                                      axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE_MUL)
#             T_WC_R = T_WC_from_servo(T_WC_R_REF, panR, tiltR, PAN_SIGN_R, TILT_SIGN_R,
#                                      PAN_REF_R_DEG, TILT_REF_R_DEG,
#                                      p_C=PIVOT_pC_R, P_W=PIVOT_PW_R,
#                                      axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE_MUL)
#         else:
#             T_WC_L = T_WC_from_servo(T_WC_L_REF, panL, tiltL, PAN_SIGN_L, TILT_SIGN_L,
#                                      PAN_REF_L_DEG, TILT_REF_L_DEG,
#                                      p_C=None, P_W=None,
#                                      axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE_MUL)
#             T_WC_R = T_WC_from_servo(T_WC_R_REF, panR, tiltR, PAN_SIGN_R, TILT_SIGN_R,
#                                      PAN_REF_R_DEG, TILT_REF_R_DEG,
#                                      p_C=None, P_W=None,
#                                      axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE_MUL)

#         if cL is not None:
#             rvec, tvec, rmsL = solve_pnp_marker(K_L, D_L, cL, MARKER_SIZE_M)
#             if tvec is not None:
#                 # marker center in camera coords ~= tvec
#                 P_W_L = (T_WC_L[:3,:3] @ tvec.reshape(3,1) + T_WC_L[:3,3].reshape(3,1)).reshape(3,)
#         if cR is not None:
#             rvec, tvec, rmsR = solve_pnp_marker(K_R, D_R, cR, MARKER_SIZE_M)
#             if tvec is not None:
#                 P_W_R = (T_WC_R[:3,:3] @ tvec.reshape(3,1) + T_WC_R[:3,3].reshape(3,1)).reshape(3,)

#         # cross reprojection
#         xerr_L2R = cross_reproj_err(K_R, D_R, T_WC_R, P_W_L, uvR) if (P_W_L is not None and uvR is not None) else None
#         xerr_R2L = cross_reproj_err(K_L, D_L, T_WC_L, P_W_R, uvL) if (P_W_R is not None and uvL is not None) else None

#         # baseline
#         dPW = None
#         if (P_W_L is not None) and (P_W_R is not None):
#             dPW = float(np.linalg.norm(P_W_L - P_W_R))

#         # print diagnostics (核心)
#         msg = []
#         msg.append(f"[ANG] L(pan,tilt)=({panL:.1f},{tiltL:.1f})  R=({panR:.1f},{tiltR:.1f})")
#         if uvL is None: msg.append("[VIS] Left: NO marker")
#         else:           msg.append(f"[VIS] Left: uv={uvL[0]:.1f},{uvL[1]:.1f}  pnp_rms={rmsL:.2f}px")
#         if uvR is None: msg.append("[VIS] Right: NO marker")
#         else:           msg.append(f"[VIS] Right: uv={uvR[0]:.1f},{uvR[1]:.1f}  pnp_rms={rmsR:.2f}px")

#         if xerr_L2R is not None or xerr_R2L is not None:
#             msg.append(f"[XPROJ] L->R err={xerr_L2R:.1f}px, R->L err={xerr_R2L:.1f}px")
#         if dPW is not None:
#             msg.append(f"[WORLD] ||P_L - P_R|| = {dPW:.4f} m")

#         print(" | ".join(msg))

#         # simple visualization
#         if uvL is not None:
#             cv2.circle(frameL, (int(uvL[0]), int(uvL[1])), 6, (0,255,0), 2)
#         if uvR is not None:
#             cv2.circle(frameR, (int(uvR[0]), int(uvR[1])), 6, (0,255,0), 2)

#         cv2.imshow("LEFT", frameL)
#         cv2.imshow("RIGHT", frameR)

#         key = cv2.waitKey(1) & 0xFF
#         if key == 27:  # ESC
#             break

#     capL.release()
#     capR.release()
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()











import time
import csv
import numpy as np
import cv2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    ArduinoLineBuffer,
)

# ============================================================
# CONFIG (EDIT THESE)
# ============================================================
CAM_W, CAM_H = 640, 480
CAM_INDEX_L = 2
CAM_INDEX_R = 1

ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"
TARGET_MARKER_ID = 31
MARKER_SIZE_M = 0.072 

INTR_L_FILE = "left_intrinsics.npz"
INTR_R_FILE = "right_intrinsics.npz"

T_WC_L_REF_FILE = "T_WC_L_ref.npy"
T_WC_R_REF_FILE = "T_WC_R_ref.npy"

# Arduino / PTU
USE_ARDUINO = True
ARDUINO_IP = "192.168.137.76"
ARDUINO_PORT = 5000
PTU_L_ID = 2
PTU_R_ID = 1

# reference angles + signs
PAN_REF_L, TILT_REF_L = 120.0, 0.0
PAN_REF_R, TILT_REF_R = 45.0, 15.0

PAN_SIGN_L, TILT_SIGN_L = -1.0, +1.0
PAN_SIGN_R, TILT_SIGN_R = -1.0, +1.0

# rotation convention in your kinematics
AXIS_PAN  = "y"
AXIS_TILT = "x"
ORDER = "pan_then_tilt"   # "tilt_then_pan"
SIDE  = "right"           # "right" means R = R_ref @ R_inc

# Pivot
USE_PIVOT = True
PIVOT_pC_L_FILE = "pivot_pC_L.npy"
PIVOT_pW_L_FILE = "pivot_pW_L.npy"   # fallback to pivot_PW_L.npy if not found
PIVOT_pC_R_FILE = "pivot_pC_R.npy"
PIVOT_pW_R_FILE = "pivot_pW_R.npy"   # fallback to pivot_PW_R.npy if not found

# Logging
LOG_CSV = False
CSV_PATH = "verify_full_metrics_log.csv"

# XPROJ options
DO_XPROJ_L2R = True
DO_XPROJ_R2L = False  # can disable if you want only one direction

# SCAN mode (optional)
SCAN_ENABLE = True          # True -> auto sweep
SCAN_AXIS = "pan"             # "pan" or "tilt"
SCAN_PTU = "left"             # "left" "right" "both"
SCAN_STEP_DEG = 2.0
SCAN_N_STEPS = 20             # total steps, will do +/- around start if SCAN_BIDIR
SCAN_BIDIR = True
SCAN_SETTLE_S = 0.35
SCAN_SAMPLES_PER_STEP = 25    # collect this many frames per step for averaging


# ============================================================
# Math helpers
# ============================================================
def Rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=np.float64)

def Ry(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float64)

def Rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float64)

def R_axis(axis, th):
    a = axis.lower()
    if a == "x": return Rx(th)
    if a == "y": return Ry(th)
    if a == "z": return Rz(th)
    raise ValueError(f"bad axis: {axis}")

def make_T(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3,3] = t.reshape(3,)
    return T

def invert_T(T):
    R = T[:3,:3]
    t = T[:3,3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3,:3] = R.T
    Ti[:3,3] = -R.T @ t
    return Ti

def rot_angle_deg(R):
    # robust angle from rotation matrix
    tr = float(np.trace(R))
    c = (tr - 1.0) * 0.5
    c = float(np.clip(c, -1.0, +1.0))
    return float(np.degrees(np.arccos(c)))

def project_world_points(K, dist, T_WC, Pw_list):
    """
    Project world 3D points into image using camera->world T_WC.
    Returns Nx2 array.
    """
    T_CW = invert_T(T_WC)
    R_CW = T_CW[:3,:3]
    t_CW = T_CW[:3,3].reshape(3,1)
    rvec, _ = cv2.Rodrigues(R_CW)
    Pw = np.asarray(Pw_list, dtype=np.float64).reshape(-1,3)
    imgpts, _ = cv2.projectPoints(Pw, rvec, t_CW, K, dist)
    return imgpts.reshape(-1,2)

def marker_obj_corners(marker_size_m):
    s = float(marker_size_m)
    # marker frame: origin at center, z=0 plane
    return np.array([
        [-s/2, -s/2, 0.0],
        [ s/2, -s/2, 0.0],
        [ s/2, s/2, 0.0],
        [-s/2, s/2, 0.0],
    ], dtype=np.float64)

def T_WC_from_servo(
    T_WC_ref,
    pan_deg, tilt_deg,
    pan_sign, tilt_sign,
    pan_ref_deg, tilt_ref_deg,
    p_C=None, P_W=None,
    axis_pan="y", axis_tilt="x",
    order="pan_then_tilt",
    side="right",
):
    d_pan  = np.deg2rad(float(pan_sign)  * (float(pan_deg)  - float(pan_ref_deg)))
    d_tilt = np.deg2rad(float(tilt_sign) * (float(tilt_deg) - float(tilt_ref_deg)))

    R_ref = T_WC_ref[:3, :3]
    t_ref = T_WC_ref[:3, 3].copy()

    R_pan  = R_axis(axis_pan,  d_pan)
    R_tilt = R_axis(axis_tilt, d_tilt)

    if order == "pan_then_tilt":
        R_inc = R_pan @ R_tilt
    elif order == "tilt_then_pan":
        R_inc = R_tilt @ R_pan
    else:
        raise ValueError(f"bad order: {order}")

    if side == "right":
        R = R_ref @ R_inc
    elif side == "left":
        R = R_inc @ R_ref
    else:
        raise ValueError(f"bad side: {side}")

    if (p_C is not None) and (P_W is not None):
        p_C = np.asarray(p_C, dtype=np.float64).reshape(3,)
        P_W = np.asarray(P_W, dtype=np.float64).reshape(3,)
        t = P_W - R @ p_C
    else:
        t = t_ref

    return make_T(R, t)

def load_pivot_pair(pC_file, pW_file):
    pC = np.load(pC_file).astype(np.float64).reshape(3,)
    try:
        pW = np.load(pW_file).astype(np.float64).reshape(3,)
    except FileNotFoundError:
        # fallback: pivot_PW_*.npy (uppercase)
        alt = pW_file.replace("pivot_pW_", "pivot_PW_")
        pW = np.load(alt).astype(np.float64).reshape(3,)
    return pC, pW


# ============================================================
# Core per-frame measurement
# ============================================================
def estimate_marker_pose_and_corners(detector, frame_bgr, K, dist, marker_id, marker_size_m):
    """
    Returns:
      corners2d: (4,2) float64 (OpenCV ArUco order)
      uv_center: (2,) float64
      T_CM: 4x4 marker->camera
      pnp_rms: float px
      ok: bool
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids = detect_markers(gray, detector)

    if ids is None or corners is None:
        return None, None, None, None, False

    ids_flat = ids.flatten().tolist()
    if int(marker_id) not in ids_flat:
        return None, None, None, None, False

    idx = ids_flat.index(int(marker_id))
    c2d = corners[idx].reshape(4,2).astype(np.float64)
    uv_center = c2d.mean(axis=0).astype(np.float64)

    # Use your utils_demo PnP (should be consistent with your system)
    rvec, tvec, _ = find_marker_pose(corners, ids, int(marker_id), K, dist, float(marker_size_m))
    if rvec is None or tvec is None:
        return c2d, uv_center, None, None, False
    # Compute reprojection RMS for diagnostics
    obj = marker_obj_corners(marker_size_m)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    pnp_rms = float(np.sqrt(np.mean(np.sum((proj - c2d) ** 2, axis=1))))

    R = rodrigues_to_R(rvec.reshape(3,1)).astype(np.float64)
    t = tvec.reshape(3,).astype(np.float64)

    T_CM = make_T(R, t)  # marker->camera
    return c2d, uv_center, T_CM, pnp_rms, True


def xproj_corners(K_to, dist_to, T_WC_to, Pw_corners, corners_meas_2d):
    """
    Pw_corners: (4,3) world corners
    corners_meas_2d: (4,2) measured pixel corners
    return (mean, rms, max) pixel error
    """
    uv_pred = project_world_points(K_to, dist_to, T_WC_to, Pw_corners)
    diff = uv_pred - corners_meas_2d
    per = np.sqrt(np.sum(diff*diff, axis=1))
    mean = float(np.mean(per))
    rms  = float(np.sqrt(np.mean(per*per)))
    mx   = float(np.max(per))
    return mean, rms, mx


# ============================================================
# Main
# ============================================================
def main():
    # load intrinsics
    intrL = np.load(INTR_L_FILE)
    K_L = intrL["K"].astype(np.float64)
    D_L = intrL["dist"].astype(np.float64).reshape(-1)

    intrR = np.load(INTR_R_FILE)
    K_R = intrR["K"].astype(np.float64)
    D_R = intrR["dist"].astype(np.float64).reshape(-1)

    # load reference extrinsics
    T_WC_L_REF = np.load(T_WC_L_REF_FILE).astype(np.float64)
    T_WC_R_REF = np.load(T_WC_R_REF_FILE).astype(np.float64)

    # load pivots if enabled
    pC_L = pW_L = pC_R = pW_R = None
    if USE_PIVOT:
        pC_L, pW_L = load_pivot_pair(PIVOT_pC_L_FILE, PIVOT_pW_L_FILE)
        pC_R, pW_R = load_pivot_pair(PIVOT_pC_R_FILE, PIVOT_pW_R_FILE)
        print("[INFO] Pivot enabled.")
        print("       pC_L =", np.array_str(pC_L, precision=6), " pW_L =", np.array_str(pW_L, precision=6))
        print("       pC_R =", np.array_str(pC_R, precision=6), " pW_R =", np.array_str(pW_R, precision=6))
    else:
        print("[INFO] Pivot disabled.")

    # open cameras
    capL = open_camera(CAM_INDEX_L, CAM_W, CAM_H)
    capR = open_camera(CAM_INDEX_R, CAM_W, CAM_H)
    if not capL.isOpened() or not capR.isOpened():
        raise RuntimeError("Cannot open cameras. Check CAM_INDEX_L/CAM_INDEX_R.")

    detector = make_aruco_detector(ARUCO_DICT_NAME)
    obj_corners_M = marker_obj_corners(MARKER_SIZE_M)

    # Arduino
    sock = None
    lb = None
    if USE_ARDUINO:
        sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
        lb = ArduinoLineBuffer()
        time.sleep(0.05)
        for ln in lb.poll_lines(sock, max_reads=50):
            print("[BOOT RX]", ln)
        lb.drain(sock)

    # CSV
    csv_f = None
    csv_w = None
    if LOG_CSV:
        csv_f = open(CSV_PATH, "w", newline="", encoding="utf-8")
        csv_w = csv.writer(csv_f)
        csv_w.writerow([
            "t",
            "panL","tiltL","panR","tiltR",
            "pnp_rms_L","pnp_rms_R",
            "dPos_WM_m","dRot_WM_deg",
            "dPos_rel_m","dRot_rel_deg",
            "xproj_L2R_mean","xproj_L2R_rms","xproj_L2R_max",
            "xproj_R2L_mean","xproj_R2L_rms","xproj_R2L_max",
        ])

    print("\n===== VERIFY FULL METRICS (Two-Cam Kinematics) =====")
    print("ESC: quit")
    print("====================================================\n")

    # scan plan
    scan_steps = []
    if SCAN_ENABLE:
        n = int(SCAN_N_STEPS)
        base = [i for i in range(n)]
        if SCAN_BIDIR:
            # go 0..n-1 then back
            scan_steps = base + base[::-1]
        else:
            scan_steps = base
        print(f"[SCAN] enabled axis={SCAN_AXIS}, ptu={SCAN_PTU}, step={SCAN_STEP_DEG}deg, steps={len(scan_steps)}")

    scan_idx = 0
    last_scan_cmd = time.time()

    # loop
    try:
        while True:
            # read frames
            frameL = read_frame(capL)
            frameR = read_frame(capR)
            if frameL is None or frameR is None:
                print("[WARN] frame grab failed")
                time.sleep(0.02)
                continue

            # angles
            panL, tiltL = PAN_REF_L, TILT_REF_L
            panR, tiltR = PAN_REF_R, TILT_REF_R
            if USE_ARDUINO:
                try:
                    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.35)
                    if PTU_L_ID == 1:
                        panL, tiltL = pan1, tilt1
                    else:
                        panL, tiltL = pan2, tilt2
                    if PTU_R_ID == 1:
                        panR, tiltR = pan1, tilt1
                    else:
                        panR, tiltR = pan2, tilt2
                except Exception as e:
                    # keep ref angles
                    print("[WARN] request_angles failed -> hold ref angles. err:", e)

            # build T_WC from kinematics
            T_WC_L = T_WC_from_servo(
                T_WC_L_REF, panL, tiltL,
                PAN_SIGN_L, TILT_SIGN_L,
                PAN_REF_L, TILT_REF_L,
                p_C=pC_L if USE_PIVOT else None,
                P_W=pW_L if USE_PIVOT else None,
                axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT,
                order=ORDER, side=SIDE
            )
            T_WC_R = T_WC_from_servo(
                T_WC_R_REF, panR, tiltR,
                PAN_SIGN_R, TILT_SIGN_R,
                PAN_REF_R, TILT_REF_R,
                p_C=pC_R if USE_PIVOT else None,
                P_W=pW_R if USE_PIVOT else None,
                axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT,
                order=ORDER, side=SIDE
            )

            # marker pose in both cams
            c2d_L, uvL, T_CM_L, rmsL, okL = estimate_marker_pose_and_corners(
                detector, frameL, K_L, D_L, TARGET_MARKER_ID, MARKER_SIZE_M
            )
            c2d_R, uvR, T_CM_R, rmsR, okR = estimate_marker_pose_and_corners(
                detector, frameR, K_R, D_R, TARGET_MARKER_ID, MARKER_SIZE_M
            )

            # compute metrics
            dPos_WM = None
            dRot_WM = None
            dPos_rel = None
            dRot_rel = None

            xL2R = (None, None, None)
            xR2L = (None, None, None)

            if okL and okR:
                # world marker pose from each camera:
                # T_WM = T_WC (camera->world) @ T_CM (marker->camera)
                T_WM_L = T_WC_L @ T_CM_L
                T_WM_R = T_WC_R @ T_CM_R

                tL = T_WM_L[:3,3]
                tR = T_WM_R[:3,3]
                dPos_WM = float(np.linalg.norm(tL - tR))

                RWL = T_WM_L[:3,:3]
                RWR = T_WM_R[:3,:3]
                dRot_WM = rot_angle_deg(RWL @ RWR.T)

                # relative pose: cameraR->cameraL
                T_CLC_R_kin = invert_T(T_WC_L) @ T_WC_R  # C_R -> C_L
                T_CLC_R_pnp = T_CM_L @ invert_T(T_CM_R)  # (M->C_L) @ (C_R->M) = C_R -> C_L

                T_delta = invert_T(T_CLC_R_kin) @ T_CLC_R_pnp
                dPos_rel = float(np.linalg.norm(T_delta[:3,3]))
                dRot_rel = rot_angle_deg(T_delta[:3,:3])

                # XPROJ corners
                Pw_corners_from_L = (T_WM_L @ np.hstack([obj_corners_M, np.ones((4,1))]).T).T[:, :3]
                Pw_corners_from_R = (T_WM_R @ np.hstack([obj_corners_M, np.ones((4,1))]).T).T[:, :3]

                if DO_XPROJ_L2R:
                    xL2R = xproj_corners(K_R, D_R, T_WC_R, Pw_corners_from_L, c2d_R)
                if DO_XPROJ_R2L:
                    xR2L = xproj_corners(K_L, D_L, T_WC_L, Pw_corners_from_R, c2d_L)

            # print line
            parts = []
            parts.append(f"[ANG] L=({panL:.1f},{tiltL:.1f}) R=({panR:.1f},{tiltR:.1f})")
            if okL:
                parts.append(f"L: uv=({uvL[0]:.1f},{uvL[1]:.1f}) pnp_rms={rmsL:.2f}px")
            else:
                parts.append("L: NO marker")
            if okR:
                parts.append(f"R: uv=({uvR[0]:.1f},{uvR[1]:.1f}) pnp_rms={rmsR:.2f}px")
            else:
                parts.append("R: NO marker")

            if dPos_WM is not None:
                parts.append(f"[WORLD] dPos_WM={dPos_WM:.4f}m dRot_WM={dRot_WM:.2f}deg")
                parts.append(f"[REL] dPos_rel={dPos_rel:.4f}m dRot_rel={dRot_rel:.2f}deg")

            if okL and okR and (DO_XPROJ_L2R or DO_XPROJ_R2L):
                if DO_XPROJ_L2R:
                    parts.append(f"[XPROJ L->R] mean={xL2R[0]:.1f}px rms={xL2R[1]:.1f}px max={xL2R[2]:.1f}px")
                if DO_XPROJ_R2L:
                    parts.append(f"[XPROJ R->L] mean={xR2L[0]:.1f}px rms={xR2L[1]:.1f}px max={xR2L[2]:.1f}px")

            print(" | ".join(parts))

            # draw
            if okL:
                cv2.polylines(frameL, [c2d_L.astype(np.int32)], True, (0,255,0), 2)
                cv2.circle(frameL, (int(uvL[0]), int(uvL[1])), 5, (0,255,0), 2)
            if okR:
                cv2.polylines(frameR, [c2d_R.astype(np.int32)], True, (0,255,0), 2)
                cv2.circle(frameR, (int(uvR[0]), int(uvR[1])), 5, (0,255,0), 2)

            view = np.hstack([frameL, frameR])
            cv2.imshow("verify_full (L | R)", view)

            # CSV log
            if LOG_CSV and csv_w is not None:
                tnow = time.time()
                csv_w.writerow([
                    f"{tnow:.6f}",
                    f"{panL:.3f}", f"{tiltL:.3f}", f"{panR:.3f}", f"{tiltR:.3f}",
                    f"{(rmsL if rmsL is not None else np.nan):.4f}",
                    f"{(rmsR if rmsR is not None else np.nan):.4f}",
                    f"{(dPos_WM if dPos_WM is not None else np.nan):.6f}",
                    f"{(dRot_WM if dRot_WM is not None else np.nan):.4f}",
                    f"{(dPos_rel if dPos_rel is not None else np.nan):.6f}",
                    f"{(dRot_rel if dRot_rel is not None else np.nan):.4f}",
                    f"{(xL2R[0] if xL2R[0] is not None else np.nan):.4f}",
                    f"{(xL2R[1] if xL2R[1] is not None else np.nan):.4f}",
                    f"{(xL2R[2] if xL2R[2] is not None else np.nan):.4f}",
                    f"{(xR2L[0] if xR2L[0] is not None else np.nan):.4f}",
                    f"{(xR2L[1] if xR2L[1] is not None else np.nan):.4f}",
                    f"{(xR2L[2] if xR2L[2] is not None else np.nan):.4f}",
                ])
                csv_f.flush()

            # SCAN control (optional)
            if SCAN_ENABLE and USE_ARDUINO:
                # send next command after settle
                if (time.time() - last_scan_cmd) > (SCAN_SETTLE_S + 0.02):
                    if scan_idx < len(scan_steps):
                        # decide direction pattern
                        step_id = scan_steps[scan_idx]
                        # if bidir, it repeats; we just always apply +/- per move
                        # simplest: first half positive, second half negative
                        # but more robust: alternate around start? -> keep simple incremental
                        d = SCAN_STEP_DEG
                        if SCAN_BIDIR and scan_idx >= (len(scan_steps)//2):
                            d = -SCAN_STEP_DEG

                        dpanL = dtiltL = dpanR = dtiltR = 0.0
                        if SCAN_AXIS == "pan":
                            if SCAN_PTU in ("left", "both"):
                                dpanL = d
                            if SCAN_PTU in ("right", "both"):
                                dpanR = d
                        else:
                            if SCAN_PTU in ("left", "both"):
                                dtiltL = d
                            if SCAN_PTU in ("right", "both"):
                                dtiltR = d

                        if abs(dpanL) > 1e-9 or abs(dtiltL) > 1e-9:
                            send_pan_tilt_delta(sock, lb, PTU_L_ID, float(dpanL), float(dtiltL), as_int=True)
                        if abs(dpanR) > 1e-9 or abs(dtiltR) > 1e-9:
                            send_pan_tilt_delta(sock, lb, PTU_R_ID, float(dpanR), float(dtiltR), as_int=True)

                        scan_idx += 1
                        last_scan_cmd = time.time()
                        print(f"[SCAN] step {scan_idx}/{len(scan_steps)} cmd: L(dpan,dt)({dpanL:+.1f},{dtiltL:+.1f}) "
                              f"R({dpanR:+.1f},{dtiltR:+.1f})")

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    finally:
        try:
            if sock is not None:
                sock.close()
        except Exception:
            pass
        capL.release()
        capR.release()
        cv2.destroyAllWindows()
        if csv_f is not None:
            csv_f.close()
        print("[INFO] closed.")

if __name__ == "__main__":
    main()
