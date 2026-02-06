import time
import csv
import os
import numpy as np
import cv2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    invert_T, project_point,
    ArduinoLineBuffer,
)

# =========================
# Configuration (edit here)
# =========================

# Arduino
ARDUINO_IP = "192.168.137.151"
ARDUINO_PORT = 5000

# PTU IDs on Arduino side
PTU_L = 2   # left PTU id
PTU_R = 1   # right PTU id

# Cameras
CAM_INDEX_L = 2
CAM_INDEX_R = 1
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# Intrinsics + reference poses
intrL = np.load("left_intrinsics.npz")
K_L = intrL["K"].astype(np.float64)
D_L = intrL["dist"].astype(np.float64).reshape(-1)

intrR = np.load("right_intrinsics.npz")
K_R = intrR["K"].astype(np.float64)
D_R = intrR["dist"].astype(np.float64).reshape(-1)

T_WC_L_REF = np.load("T_WC_L_ref.npy")
T_WC_R_REF = np.load("T_WC_R_ref.npy")

# Pivot calibration results (camera frame)
PIVOT_PC_L = np.load("pivot_pC_L.npy").astype(np.float64).reshape(3,)
PIVOT_PC_R = np.load("pivot_pC_R.npy").astype(np.float64).reshape(3,)

# Marker (must be fixed in the world for this test)
MARKER_ID = 31
MARKER_SIZE_M = 0.075

# Reference angles used in your T_WC_from_servo model
PAN_REF_L = 120.0
TILT_REF_L = 0.0
PAN_REF_R = 45.0
TILT_REF_R = 0.0

PAN_SIGN_L = +1.0
TILT_SIGN_L = +1.0
PAN_SIGN_R = +1.0
TILT_SIGN_R = +1.0

# Sweep settings
SWEEP_PTU_ID = 2         # 1 or 2: which PTU to sweep (on Arduino)
SWEEP_AXIS = "pan"       # "pan" or "tilt"
SWEEP_DEG_LIST = [-15, -10, -5, 0, 5, 10]  #list(range(-20, 21, 5))  # offsets in degrees relative to current pose (or relative to ref; see below)

# Motion behavior
MAX_CMD_STEP_DEG = 3.0     # split large moves into small deltas (deg)
SETTLE_S = 0.55            # wait after each move before capturing (Arduino easeTo ~450ms)
SAMPLES_PER_STEP = 3       # capture N frames and average results to reduce noise
SAMPLE_GAP_S = 0.05

# Output
OUT_CSV = "pose_check_log.csv"


# =========================
# Math helpers
# =========================

def Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=float)

def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=float)

def T_WC_from_servo(T_WC_ref, pan_deg, tilt_deg, pan_sign, tilt_sign,
                    pan_ref_deg, tilt_ref_deg, p_C=None):
    """
    With pivot compensation:
      R = Rz(d_pan) @ Rx(d_tilt) @ R_ref
      t = t_ref + (R_ref - R) @ p_C
    """
    d_pan  = np.deg2rad(pan_sign  * (pan_deg  - pan_ref_deg))
    d_tilt = np.deg2rad(tilt_sign * (tilt_deg - tilt_ref_deg))

    R_ref = T_WC_ref[:3, :3]
    t_ref = T_WC_ref[:3, 3].copy()

    R = Rz(d_pan) @ Rx(d_tilt) @ R_ref

    if p_C is None:
        t = t_ref
    else:
        p_C = np.asarray(p_C, dtype=np.float64).reshape(3,)
        t = t_ref + (R_ref - R) @ p_C

    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def corners_center(corners, ids, target_id):
    """Return detected pixel center (u,v) for target marker id, or None."""
    if ids is None or corners is None:
        return None
    ids_flat = ids.flatten()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            c = pts.mean(axis=0)
            return np.array([float(c[0]), float(c[1])], dtype=np.float64)
    return None

def get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id):
    return (pan1, tilt1) if int(ptu_id) == 1 else (pan2, tilt2)

def set_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id, pan_new, tilt_new):
    if int(ptu_id) == 1:
        return pan_new, tilt_new, pan2, tilt2
    else:
        return pan1, tilt1, pan_new, tilt_new

def move_ptu_to(sock, lb, ptu_id, target_pan, target_tilt):
    """
    Move PTU to target angles using delta commands, chunked by MAX_CMD_STEP_DEG.
    Requires request_angles() to work.
    """
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.6)
    cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    dpan  = float(target_pan - cur_pan)
    dtilt = float(target_tilt - cur_tilt)

    # chunk dpan
    while abs(dpan) > 1e-6:
        step = float(np.clip(dpan, -MAX_CMD_STEP_DEG, MAX_CMD_STEP_DEG))
        send_pan_tilt_delta(sock, lb, ptu_id, step, 0.0)
        time.sleep(SETTLE_S)
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.6)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)
        dpan = float(target_pan - cur_pan)

    # chunk dtilt
    while abs(dtilt) > 1e-6:
        step = float(np.clip(dtilt, -MAX_CMD_STEP_DEG, MAX_CMD_STEP_DEG))
        send_pan_tilt_delta(sock, lb, ptu_id, 0.0, step)
        time.sleep(SETTLE_S)
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.6)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)
        dtilt = float(target_tilt - cur_tilt)

    return request_angles(sock, lb, timeout_s=0.6)  # final angles


def capture_measurement(capL, capR, detector):
    """
    Capture one measurement (one frame each) and return:
      okL/okR, P_W_L/P_W_R (if ok), uv_det_L/uv_det_R (if ok), tvecL/tvecR
    """
    fL = read_frame(capL)
    fR = read_frame(capR)
    if fL is None or fR is None:
        return None

    gL = cv2.cvtColor(fL, cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(fR, cv2.COLOR_BGR2GRAY)

    cL, idL = detect_markers(gL, detector)
    cR, idR = detect_markers(gR, detector)

    uvL_det = corners_center(cL, idL, MARKER_ID)
    uvR_det = corners_center(cR, idR, MARKER_ID)

    rvecL, tvecL, _ = find_marker_pose(cL, idL, MARKER_ID, K_L, D_L, MARKER_SIZE_M)
    rvecR, tvecR, _ = find_marker_pose(cR, idR, MARKER_ID, K_R, D_R, MARKER_SIZE_M)

    okL = (tvecL is not None)
    okR = (tvecR is not None)

    out = {
        "okL": okL, "okR": okR,
        "uvL_det": uvL_det, "uvR_det": uvR_det,
        "tvecL": None if tvecL is None else tvecL.reshape(3,),
        "tvecR": None if tvecR is None else tvecR.reshape(3,),
        "frameL": fL, "frameR": fR,
    }
    return out


def main():
    # Cameras + detector
    capL = open_camera(CAM_INDEX_L, 640, 480)
    capR = open_camera(CAM_INDEX_R, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    # Arduino connect
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    print("[INFO] Connected. Starting sweep...")
    print(f"[INFO] Sweep PTU={SWEEP_PTU_ID}, axis={SWEEP_AXIS}, offsets={SWEEP_DEG_LIST}")

    # Initial angles
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
    print(f"[INFO] Initial angles: p1={pan1:.1f} t1={tilt1:.1f}  p2={pan2:.1f} t2={tilt2:.1f}")

    # Decide baseline "center pose" for sweep (current pose)
    base_pan, base_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, SWEEP_PTU_ID)

    # CSV setup
    header = [
        "ts",
        "target_pan","target_tilt",
        "pan1","tilt1","pan2","tilt2",
        "okL","okR",
        "PWLx","PWLy","PWLz",
        "PWRx","PWRy","PWRz",
        "PWFx","PWFy","PWFz",
        "eLR_m",
        "epxL","epxR",
        "drift_m",
        "uL_det","vL_det","uR_det","vR_det",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        P_W0 = None
        logs = []  # keep for summary

        for off in SWEEP_DEG_LIST:
            # Define target angles for swept PTU
            if SWEEP_AXIS == "pan":
                target_pan  = float(base_pan + off)
                target_tilt = float(base_tilt)
            else:
                target_pan  = float(base_pan)
                target_tilt = float(base_tilt + off)

            print(f"\n[STEP] target_pan={target_pan:.1f}, target_tilt={target_tilt:.1f}")
            pan1, tilt1, pan2, tilt2 = move_ptu_to(sock, lb, SWEEP_PTU_ID, target_pan, target_tilt)
            print(f"[STEP] reached angles: p1={pan1:.1f} t1={tilt1:.1f}  p2={pan2:.1f} t2={tilt2:.1f}")

            # Compute camera poses from current angles
            panL, tiltL = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, PTU_L)
            panR, tiltR = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, PTU_R)

            T_WC_L = T_WC_from_servo(
                T_WC_L_REF, panL, tiltL,
                PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                p_C=PIVOT_PC_L
            )
            T_WC_R = T_WC_from_servo(
                T_WC_R_REF, panR, tiltR,
                PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                p_C=PIVOT_PC_R
            )


            # Capture several samples and average
            PWL_list, PWR_list = [], []
            uvL_list, uvR_list = [], []

            for _ in range(SAMPLES_PER_STEP):
                meas = capture_measurement(capL, capR, detector)
                if meas is None:
                    time.sleep(SAMPLE_GAP_S)
                    continue

                if meas["okL"]:
                    P_h_C_L = meas["tvecL"]
                    P_h_W_L = (T_WC_L @ np.array([P_h_C_L[0], P_h_C_L[1], P_h_C_L[2], 1.0]))[:3]
                    PWL_list.append(P_h_W_L)
                    if meas["uvL_det"] is not None:
                        uvL_list.append(meas["uvL_det"])

                if meas["okR"]:
                    P_h_C_R = meas["tvecR"]
                    P_h_W_R = (T_WC_R @ np.array([P_h_C_R[0], P_h_C_R[1], P_h_C_R[2], 1.0]))[:3]
                    PWR_list.append(P_h_W_R)
                    if meas["uvR_det"] is not None:
                        uvR_list.append(meas["uvR_det"])

                time.sleep(SAMPLE_GAP_S)

            okL = (len(PWL_list) > 0)
            okR = (len(PWR_list) > 0)

            P_W_L = np.mean(PWL_list, axis=0) if okL else None
            P_W_R = np.mean(PWR_list, axis=0) if okR else None
            uvL_det = np.mean(uvL_list, axis=0) if len(uvL_list) else None
            uvR_det = np.mean(uvR_list, axis=0) if len(uvR_list) else None

            # Fused world point
            P_W_F = None
            if okL and okR:
                P_W_F = 0.5 * (P_W_L + P_W_R)
            elif okL:
                P_W_F = P_W_L.copy()
            elif okR:
                P_W_F = P_W_R.copy()

            # Metrics
            eLR = float(np.linalg.norm(P_W_L - P_W_R)) if (okL and okR) else np.nan

            epxL = np.nan
            if okL and (P_W_F is not None) and (uvL_det is not None):
                P_C_back = (invert_T(T_WC_L) @ np.array([P_W_F[0], P_W_F[1], P_W_F[2], 1.0]))[:3]
                uv_hat = project_point(K_L, D_L, P_C_back)
                if uv_hat is not None:
                    epxL = float(np.linalg.norm(np.array(uv_hat) - uvL_det))

            epxR = np.nan
            if okR and (P_W_F is not None) and (uvR_det is not None):
                P_C_back = (invert_T(T_WC_R) @ np.array([P_W_F[0], P_W_F[1], P_W_F[2], 1.0]))[:3]
                uv_hat = project_point(K_R, D_R, P_C_back)
                if uv_hat is not None:
                    epxR = float(np.linalg.norm(np.array(uv_hat) - uvR_det))

            drift = np.nan
            if P_W_F is not None:
                if P_W0 is None:
                    P_W0 = P_W_F.copy()
                drift = float(np.linalg.norm(P_W_F - P_W0))

            # Log
            row = [
                time.time(),
                target_pan, target_tilt,
                pan1, tilt1, pan2, tilt2,
                int(okL), int(okR),
                *(P_W_L.tolist() if P_W_L is not None else [np.nan]*3),
                *(P_W_R.tolist() if P_W_R is not None else [np.nan]*3),
                *(P_W_F.tolist() if P_W_F is not None else [np.nan]*3),
                eLR, epxL, epxR, drift,
                *(uvL_det.tolist() if uvL_det is not None else [np.nan]*2),
                *(uvR_det.tolist() if uvR_det is not None else [np.nan]*2),
            ]
            writer.writerow(row)

            logs.append({"eLR": eLR, "epxL": epxL, "epxR": epxR, "drift": drift})
            print(f"[METRIC] eLR(m)={eLR:.4f}  epxL(px)={epxL:.2f}  epxR(px)={epxR:.2f}  drift(m)={drift:.4f}")

    # Summary
    def stats(arr):
        arr = np.array(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
        }

    eLR_s  = stats([d["eLR"] for d in logs])
    epxL_s = stats([d["epxL"] for d in logs])
    epxR_s = stats([d["epxR"] for d in logs])
    drift_s= stats([d["drift"] for d in logs])

    print("\n================ SUMMARY ================")
    print("[CSV]", os.path.abspath(OUT_CSV))
    print("eLR (m):", eLR_s)
    print("epxL (px):", epxL_s)
    print("epxR (px):", epxR_s)
    print("drift (m):", drift_s)
    print("========================================\n")

    # Cleanup
    sock.close()
    capL.release()
    capR.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
