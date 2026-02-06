# import os
# import time
# import numpy as np
# import cv2

# # =========================
# # CONFIG (edit these)
# # =========================
# CAM_INDEX_L = 2
# CAM_INDEX_R = 1

# ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"
# MARKER_LENGTH_M = 0.075  # <-- your marker size in meters

# INTR_L_NPZ = "left_intrinsics.npz"
# INTR_R_NPZ = "right_intrinsics.npz"

# T_WC_REF_L_NPY = "T_WC_L_ref.npy"  # world->cam at ref angles
# T_WC_REF_R_NPY = "T_WC_R_ref.npy"

# PIVOT_PC_L = "pivot_pC_L.npy"
# PIVOT_PC_R = "pivot_pC_R.npy"
# PIVOT_PW_L = "pivot_pW_L.npy"
# PIVOT_PW_R = "pivot_pW_R.npy"

# # Reference servo angles for the above T_WC_ref
# PAN_REF_L,  TILT_REF_L  = 120.0, 0.0
# PAN_REF_R,  TILT_REF_R  = 45.0,  0.0

# # Signs (initial guess; must match mechanics)
# PAN_SIGN_L,  TILT_SIGN_L  = -1, +1
# PAN_SIGN_R,  TILT_SIGN_R  = -1, +1

# # Kinematics convention
# AXIS_PAN  = "y"
# AXIS_TILT = "x"
# ORDER = "pan_then_tilt"     # "tilt_then_pan"
# SIDE  = "right"             # "right" => R = R_ref @ R_inc ; "left" => R = R_inc @ R_ref

# # Optional: if you have Arduino angles via utils_demo, set True
# USE_UTILS_DEMO = True
# ARDUINO_IP = "192.168.137.228"
# ARDUINO_PORT = 5000
# PTU_L = 2
# PTU_R = 1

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

# def load_vec3(path, name):
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Missing {name}: {path}")
#     v = np.asarray(np.load(path), dtype=float).reshape(-1)
#     if v.size != 3:
#         raise ValueError(f"{name} must be 3 elements, got {v.shape} from {path}")
#     return v.reshape(3,)

# def make_T(R, t):
#     T = np.eye(4, dtype=float)
#     T[:3,:3] = R
#     T[:3, 3] = np.asarray(t, dtype=float).reshape(3,)
#     return T

# def inv_T(T):
#     R = T[:3,:3]
#     t = T[:3, 3]
#     Ti = np.eye(4, dtype=float)
#     Ti[:3,:3] = R.T
#     Ti[:3, 3] = -R.T @ t
#     return Ti

# def rot_err_deg(R1, R2):
#     # angle of R1^T R2
#     R = R1.T @ R2
#     tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
#     ang = np.degrees(np.arccos(tr))
#     return float(ang)

# def aruco_detector(dict_name):
#     aruco = cv2.aruco
#     d = getattr(aruco, dict_name)
#     dictionary = aruco.getPredefinedDictionary(d)
#     params = aruco.DetectorParameters()
#     detector = aruco.ArucoDetector(dictionary, params)
#     return detector

# def detect_one_marker(detector, frame):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     corners, ids, _ = detector.detectMarkers(gray)
#     if ids is None or len(ids) == 0:
#         return None, None
#     # choose first marker
#     c = corners[0].reshape(4,2).astype(np.float64)
#     mid = np.mean(c, axis=0)
#     return c, mid

# def solve_pnp_marker(corners_4x2, K, dist, marker_len):
#     """
#     corners: (4,2) in the same order as cv2.aruco detected (tl,tr,br,bl).
#     Returns T_C_M (marker->camera), reproj_rms_px
#     """
#     # marker object points in marker frame M (z=0)
#     L = float(marker_len)
#     obj = np.array([
#         [-L/2, +L/2, 0],
#         [+L/2, +L/2, 0],
#         [+L/2, -L/2, 0],
#         [-L/2, -L/2, 0],
#     ], dtype=np.float64).reshape(-1,1,3)

#     img = corners_4x2.reshape(-1,1,2).astype(np.float64)

#     ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
#     if not ok:
#         return None, None

#     R, _ = cv2.Rodrigues(rvec)
#     t = tvec.reshape(3,)
#     T_C_M = make_T(R, t)

#     # reprojection rms
#     proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
#     proj = proj.reshape(4,2)
#     err = proj - corners_4x2
#     rms = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
#     return T_C_M, rms

# def project_world_points(K, dist, T_WC, Pw_list):
#     """
#     Pw_list: (N,3) in world. T_WC: world->camera.
#     Returns uv: (N,2)
#     """
#     Pw = np.asarray(Pw_list, dtype=np.float64).reshape(-1,3)
#     R = T_WC[:3,:3]
#     t = T_WC[:3, 3].reshape(3,1)
#     rvec, _ = cv2.Rodrigues(R)
#     tvec = t
#     obj = Pw.reshape(-1,1,3)
#     img, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
#     return img.reshape(-1,2)

# def T_WC_from_servo(T_WC_ref,
#                     pan_deg, tilt_deg,
#                     pan_sign, tilt_sign,
#                     pan_ref_deg, tilt_ref_deg,
#                     p_C=None, P_W=None,
#                     axis_pan="y", axis_tilt="x",
#                     order="pan_then_tilt",
#                     side="right"):
#     def R_axis(axis, th):
#         if axis == "x": return Rx(th)
#         if axis == "y": return Ry(th)
#         if axis == "z": return Rz(th)
#         raise ValueError(f"bad axis: {axis}")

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
#         raise ValueError(f"bad order: {order}")

#     if side == "right":
#         R = R_ref @ R_inc
#     elif side == "left":
#         R = R_inc @ R_ref
#     else:
#         raise ValueError(f"bad side: {side}")

#     if (p_C is not None) and (P_W is not None):
#         p_C = np.asarray(p_C, dtype=float).reshape(3,)
#         P_W = np.asarray(P_W, dtype=float).reshape(3,)
#         t = P_W - R @ p_C
#     else:
#         t = t_ref

#     return make_T(R, t)

# def marker_obj_corners(marker_len):
#     L = float(marker_len)
#     return np.array([
#         [-L/2, +L/2, 0],
#         [+L/2, +L/2, 0],
#         [+L/2, -L/2, 0],
#         [-L/2, -L/2, 0],
#     ], dtype=float)

# # =========================
# # Main
# # =========================
# def main():
#     print("===== VERIFY KINEMATICS TWO-CAM FULL DIAGNOSTIC =====")
#     print("ESC to quit.\n")

#     # intrinsics
#     intrL = np.load(INTR_L_NPZ)
#     K_L = intrL["K"].astype(np.float64)
#     D_L = intrL["dist"].astype(np.float64).reshape(-1)

#     intrR = np.load(INTR_R_NPZ)
#     K_R = intrR["K"].astype(np.float64)
#     D_R = intrR["dist"].astype(np.float64).reshape(-1)

#     # reference extrinsics
#     T_WC_ref_L = np.load(T_WC_REF_L_NPY).astype(float)
#     T_WC_ref_R = np.load(T_WC_REF_R_NPY).astype(float)

#     # pivot
#     pC_L = load_vec3(PIVOT_PC_L, "pivot_pC_L")
#     pC_R = load_vec3(PIVOT_PC_R, "pivot_pC_R")
#     pW_L = load_vec3(PIVOT_PW_L, "pivot_pW_L")
#     pW_R = load_vec3(PIVOT_PW_R, "pivot_pW_R")

#     print("[pivot]")
#     print("  L pC=", pC_L, " pW=", pW_L)
#     print("  R pC=", pC_R, " pW=", pW_R)

#     # camera open
#     capL = cv2.VideoCapture(CAM_INDEX_L, cv2.CAP_DSHOW)
#     capR = cv2.VideoCapture(CAM_INDEX_R, cv2.CAP_DSHOW)
#     if not capL.isOpened() or not capR.isOpened():
#         raise RuntimeError("Failed to open cameras. Check CAM_INDEX_L/R")

#     detector = aruco_detector(ARUCO_DICT_NAME)

#     # optional arduino angles
#     HAS_UTILS = False
#     if USE_UTILS_DEMO:
#         try:
#             import utils_demo as U
#             HAS_UTILS = True
#             sock = U.connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
#             linebuf = U.ArduinoLineBuffer()  # IMPORTANT: no sock arg
#         except Exception as e:
#             print("[WARN] utils_demo/arduino not usable -> fallback to ref angles.", e)
#             HAS_UTILS = False

#     obj_corners_M = marker_obj_corners(MARKER_LENGTH_M)  # (4,3)

#     while True:
#         okL, frameL = capL.read()
#         okR, frameR = capR.read()
#         if not okL or not okR:
#             print("[WARN] read frame failed")
#             continue

#         # angles
#         panL, tiltL = PAN_REF_L, TILT_REF_L
#         panR, tiltR = PAN_REF_R, TILT_REF_R
#         if HAS_UTILS:
#             try:
#                 # adapt to your actual return format if different:
#                 panL, tiltL, panR, tiltR = U.request_angles(sock, linebuf)
#             except Exception as e:
#                 print(f"[WARN] request_angles failed -> hold ref angles. err: {e}")

#         # build kinematics T_WC
#         T_WC_L = T_WC_from_servo(
#             T_WC_ref_L, panL, tiltL, PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
#             p_C=pC_L, P_W=pW_L, axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE
#         )
#         T_WC_R = T_WC_from_servo(
#             T_WC_ref_R, panR, tiltR, PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
#             p_C=pC_R, P_W=pW_R, axis_pan=AXIS_PAN, axis_tilt=AXIS_TILT, order=ORDER, side=SIDE
#         )

#         # detect markers
#         cornersL, uvL = detect_one_marker(detector, frameL)
#         cornersR, uvR = detect_one_marker(detector, frameR)

#         # PnP for each
#         T_C_M_L, rmsL = (None, None)
#         T_C_M_R, rmsR = (None, None)

#         if cornersL is not None:
#             T_C_M_L, rmsL = solve_pnp_marker(cornersL, K_L, D_L, MARKER_LENGTH_M)

#         if cornersR is not None:
#             T_C_M_R, rmsR = solve_pnp_marker(cornersR, K_R, D_R, MARKER_LENGTH_M)

#         # print header
#         msg = f"[ANG] L=({panL:.1f},{tiltL:.1f}) R=({panR:.1f},{tiltR:.1f})"
#         if uvL is None: msg += " | L: NO marker"
#         else:           msg += f" | L: uv=({uvL[0]:.1f},{uvL[1]:.1f}) pnp_rms={rmsL:.2f}px"
#         if uvR is None: msg += " | R: NO marker"
#         else:           msg += f" | R: uv=({uvR[0]:.1f},{uvR[1]:.1f}) pnp_rms={rmsR:.2f}px"

#         # if both have PnP, compute all diagnostics
#         if (T_C_M_L is not None) and (T_C_M_R is not None):
#             # marker in world via each camera using kinematics
#             T_W_M_L = T_WC_L @ T_C_M_L
#             T_W_M_R = T_WC_R @ T_C_M_R

#             t_WM_L = T_W_M_L[:3,3]
#             t_WM_R = T_W_M_R[:3,3]
#             dPos_WM = float(np.linalg.norm(t_WM_L - t_WM_R))
#             dRot_WM = rot_err_deg(T_W_M_L[:3,:3], T_W_M_R[:3,:3])

#             # relative camera pose from PnP (using marker as common target)
#             # T_C_M: marker->camera, so camera->marker is inv(T_C_M)
#             T_M_C_L = inv_T(T_C_M_L)
#             T_M_C_R = inv_T(T_C_M_R)
#             # Right->Left in camera coordinates: T_C_L_C_R = T_C_L_M @ T_M_C_R
#             T_C_L_M = T_C_M_L
#             T_rel_pnp = T_C_L_M @ T_M_C_R  # maps coords in C_R to C_L

#             # relative camera pose from kinematics
#             # T_WC is world->cam, so C->W = inv(T_WC)
#             T_C_L_W = inv_T(T_WC_L)
#             T_rel_kin = T_C_L_W @ T_WC_R  # maps coords in C_R to C_L

#             dPos_rel = float(np.linalg.norm(T_rel_pnp[:3,3] - T_rel_kin[:3,3]))
#             dRot_rel = rot_err_deg(T_rel_pnp[:3,:3], T_rel_kin[:3,:3])

#             # cross reprojection: use LEFT-estimated world marker pose, project to RIGHT
#             # world coords of marker corners from left:
#             Pw_corners = []
#             for pM in obj_corners_M:
#                 pM_h = np.array([pM[0], pM[1], pM[2], 1.0], dtype=float)
#                 pW_h = T_W_M_L @ pM_h
#                 Pw_corners.append(pW_h[:3])
#             Pw_corners = np.asarray(Pw_corners, float)  # (4,3)

#             uv_pred_R = project_world_points(K_R, D_R, T_WC_R, Pw_corners)  # (4,2)
#             # measured corners in R are cornersR (4,2)
#             err = uv_pred_R - cornersR
#             per_corner = np.sqrt(np.sum(err**2, axis=1))
#             xproj_mean = float(np.mean(per_corner))
#             xproj_rms  = float(np.sqrt(np.mean(per_corner**2)))
#             xproj_max  = float(np.max(per_corner))

#             msg += (f" | [WORLD] dPos_WM={dPos_WM:.4f}m dRot_WM={dRot_WM:.2f}deg"
#                     f" | [REL] dPos_rel={dPos_rel:.4f}m dRot_rel={dRot_rel:.2f}deg"
#                     f" | [XPROJ] mean={xproj_mean:.1f}px rms={xproj_rms:.1f}px max={xproj_max:.1f}px")
#         else:
#             msg += " | [DIAG] need BOTH cameras see marker"

#         print(msg)

#         # visualize (optional)
#         cv2.imshow("Left", frameL)
#         cv2.imshow("Right", frameR)
#         k = cv2.waitKey(1) & 0xFF
#         if k == 27:  # ESC
#             break

#     capL.release()
#     capR.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()

import time
import numpy as np
import cv2

from utils_demo import (
    ArduinoLineBuffer, open_camera, read_frame,
    make_aruco_detector, detect_markers,
    connect_to_arduino, request_angles,
    send_pan_tilt_delta,
)

# =======================
# 配置
# =======================
CAM_INDEX = 2          # 改成当前相机
PTU_ID = 2             # 左 or 右 PTU
PAN_STEP_DEG  = 5.0
TILT_STEP_DEG = 5.0
WAIT_S = 0.6

ARDUINO_IP = "192.168.137.135"
ARDUINO_PORT = 5000

# =======================
def get_marker_uv(frame, detector):
    corners, ids = detect_markers(frame, detector)
    if ids is None:
        return None
    c = corners[0].reshape(-1, 2)
    return np.mean(c, axis=0)  # (u, v)

def main():
    cam = open_camera(CAM_INDEX)
    detector = make_aruco_detector("DICT_ARUCO_ORIGINAL")

    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()

    print("\n=== PAN / TILT SIGN CHECK ===")
    print("Keep ArUco fixed and visible.\n")

    time.sleep(1.0)

    # ---------- reference ----------
    frame = read_frame(cam)
    uv0 = get_marker_uv(frame, detector)
    if uv0 is None:
        print("[ERR] No marker at reference.")
        return

    print(f"[REF] uv = {uv0}")

    # =======================
    # PAN +
    # =======================
    print("\n[TEST] pan +Δ")
    send_pan_tilt_delta(sock, lb,PTU_ID, +PAN_STEP_DEG, 0.0)
    time.sleep(WAIT_S)

    frame = read_frame(cam)
    uv1 = get_marker_uv(frame, detector)

    if uv1 is not None:
        du = uv1[0] - uv0[0]
        print(f"    du = {du:.2f} px")
        if du < 0:
            print("    => PAN_SIGN = -1  (pan+ → image left)")
        else:
            print("    => PAN_SIGN = +1  (pan+ → image right)")
    else:
        print("    [WARN] marker lost")

    # 回到原位
    send_pan_tilt_delta(sock, lb, PTU_ID, -PAN_STEP_DEG, 0.0)
    time.sleep(WAIT_S)

    # =======================
    # TILT +
    # =======================
    print("\n[TEST] tilt +Δ")
    send_pan_tilt_delta(sock, lb, PTU_ID, 0.0, +TILT_STEP_DEG)
    time.sleep(WAIT_S)

    frame = read_frame(cam)
    uv2 = get_marker_uv(frame, detector)

    if uv2 is not None:
        dv = uv2[1] - uv0[1]
        print(f"    dv = {dv:.2f} px")
        if dv < 0:
            print("    => TILT_SIGN = -1  (tilt+ → image up)")
        else:
            print("    => TILT_SIGN = +1  (tilt+ → image down)")
    else:
        print("    [WARN] marker lost")

    # 回到原位
    send_pan_tilt_delta(sock, lb,PTU_ID, 0.0, -TILT_STEP_DEG)
    time.sleep(WAIT_S)

    print("\n=== DONE ===")
    cam.release()

if __name__ == "__main__":
    main()
