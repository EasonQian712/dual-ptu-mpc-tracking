# import time
# import cv2
# import numpy as np

# from utils_demo import (
#     open_camera, read_frame,
#     make_aruco_detector, detect_markers, find_marker_pose,
#     rodrigues_to_R, make_T, invert_T, avg_rotation,
#     connect_to_arduino,
#     ArduinoLineBuffer,
# )

# # ===== Config (LEFT) =====
# ARDUINO_IP = "192.168.137.124"   
# ARDUINO_PORT = 5000

# CAM_INDEX = 1
# INTRINSICS_NPZ = "right_intrinsics.npz"
# ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# WORLD_MARKER_ID = 31
# WORLD_MARKER_SIZE_M = 0.075

# STEPPER_ID = 1

# # motion
# MOVE_CM = -4.0
# SETTLE_S = 1.0
# N_SAMPLES = 30

# def send_stepper_delta_cm(sock, stepper_id: int, dist_cm: float):
#     msg = f"2;{int(stepper_id)};{float(dist_cm):.3f};0\r"
#     sock.sendall(msg.encode("ascii"))

# def estimate_Cw_from_world_marker(cap, detector, K, dist):
#     """
#     Robustly estimate camera center in WORLD(marker) frame.
#     For each sample: solvePnP -> (Rcw, tcw), then Cw = -Rcw.T @ tcw
#     Return median Cw with simple MAD outlier rejection.
#     """
#     C_list = []
#     got = 0
#     tries = N_SAMPLES * 10

#     while got < N_SAMPLES and tries > 0:
#         tries -= 1
#         frame = read_frame(cap)
#         if frame is None:
#             continue
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         corners, ids = detect_markers(gray, detector)

#         rvec, tvec, _ = find_marker_pose(corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
#         if rvec is None or tvec is None:
#             continue

#         Rcw = rodrigues_to_R(rvec.reshape(3, 1))
#         tcw = tvec.reshape(3, 1)

#         # camera center in world(marker) frame
#         Cw = (-Rcw.T @ tcw).reshape(3,)
#         if np.all(np.isfinite(Cw)):
#             C_list.append(Cw)
#             got += 1

#     if got < max(8, N_SAMPLES // 2):
#         return None

#     C = np.array(C_list, dtype=np.float64)  # (N,3)

#     # MAD outlier rejection
#     med = np.median(C, axis=0)
#     mad = np.median(np.abs(C - med), axis=0) + 1e-9
#     z = np.max(np.abs((C - med) / mad), axis=1)
#     C_in = C[z < 6.0]  # threshold can be 4~8

#     if C_in.shape[0] < 6:
#         C_in = C

#     return np.median(C_in, axis=0)


# def main():
#     intr = np.load(INTRINSICS_NPZ)
#     K = intr["K"].astype(np.float64)
#     dist = intr["dist"].astype(np.float64).reshape(-1)

#     cap = open_camera(CAM_INDEX, 640, 480)
#     detector = make_aruco_detector(ARUCO_DICT_NAME)

#     sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
#     lb = ArduinoLineBuffer()
#     time.sleep(0.05)

#     for ln in lb.poll_lines(sock, max_reads=50):
#         print("[BOOT RX]", ln)
#     lb.drain(sock)

#     print("\n[INFO] Keep WORLD marker visible. Press Ctrl+C to quit.\n")

#     print("[STEP 0] Estimating camera center Cw at current slider position...")
#     C0 = estimate_Cw_from_world_marker(cap, detector, K, dist)
#     if C0 is None:
#          raise RuntimeError("Cannot estimate Cw0.")
#     print("[OK] C0 =", np.array_str(C0, precision=6))

#     print(f"\n[STEP 1] Move stepper{STEPPER_ID} by {MOVE_CM:+.2f} cm ...")
#     send_stepper_delta_cm(sock, STEPPER_ID, MOVE_CM)
#     time.sleep(SETTLE_S)

#     print("[STEP 2] Estimating camera center Cw after move...")
#     C1 = estimate_Cw_from_world_marker(cap, detector, K, dist)
#     if C1 is None:
#         raise RuntimeError("Cannot estimate Cw1.")
#     print("[OK] C1 =", np.array_str(C1, precision=6))

#     dt = C1 - C0
#     n = np.linalg.norm(dt)
#     axis = dt / (n + 1e-12)
#     print("\n=========== SLIDER WORLD DIRECTION (for THIS command sign) ===========")
#     print("delta_C (m) =", np.array_str(dt, precision=6))
#     print("unit axis   =", np.array_str(axis, precision=6))
#     print(f"Meaning: sending {MOVE_CM:+.2f} cm makes CAMERA CENTER move along this axis in WORLD frame.")
#     print("======================================================================\n")


#     print(f"[STEP 3] Move back by -{MOVE_CM:.2f} cm (return)...")
#     send_stepper_delta_cm(sock, STEPPER_ID, -MOVE_CM)
#     time.sleep(SETTLE_S)

#     sock.close()
#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()


import time
import cv2
import numpy as np

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R,
    connect_to_arduino, ArduinoLineBuffer,
)

# =========================
# CONFIG (EDIT THIS FOR LEFT / RIGHT)
# =========================
ARDUINO_IP = "192.168.137.101"
ARDUINO_PORT = 5000

CAM_INDEX = 2                  # left=2 right=1 (example)
INTRINSICS_NPZ = "right_intrinsics.npz"
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

WORLD_MARKER_ID = 31
WORLD_MARKER_SIZE_M = 0.072

STEPPER_ID = 2                 # left=2 right=1 (example)

# IMPORTANT: outward direction command sign for THIS stepper
# left outward: +1 ; right outward: maybe -1 (as you observed)
OUTWARD_CMD_SIGN = +1.0        # set to -1.0 for right if outward needs negative cmd
TRAVEL_CM = 18.0
STEP_CM = 2.0                  # 1.0 or 2.0 recommended
SETTLE_S = 0.20

N_SAMPLES = 60                 # per position
MAX_TRIES = N_SAMPLES * 12

# =========================
def send_stepper_delta_cm(sock, stepper_id: int, dist_cm: float):
    msg = f"2;{int(stepper_id)};{float(dist_cm):.3f};0\r"
    sock.sendall(msg.encode("ascii"))

def flush_lines(lb, sock, t=0.15):
    deadline = time.time() + t
    while time.time() < deadline:
        _ = lb.poll_lines(sock, max_reads=100)
        time.sleep(0.003)

def estimate_Cw(cap, detector, K, dist):
    """
    Cw in WORLD(marker) frame:
      solvePnP -> Rcw, tcw ; Cw = -Rcw.T @ tcw
    Robust: median + MAD outlier rejection
    """
    C_list = []
    got = 0
    tries = MAX_TRIES

    while got < N_SAMPLES and tries > 0:
        tries -= 1
        frame = read_frame(cap)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)

        rvec, tvec, _ = find_marker_pose(corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
        if rvec is None or tvec is None:
            continue

        Rcw = rodrigues_to_R(rvec.reshape(3, 1))
        tcw = tvec.reshape(3, 1)
        Cw = (-Rcw.T @ tcw).reshape(3,)
        if np.all(np.isfinite(Cw)):
            C_list.append(Cw)
            got += 1

    if got < max(10, N_SAMPLES // 2):
        return None

    C = np.array(C_list, dtype=np.float64)
    med = np.median(C, axis=0)
    mad = np.median(np.abs(C - med), axis=0) + 1e-9
    z = np.max(np.abs((C - med) / mad), axis=1)
    C_in = C[z < 6.0]
    if C_in.shape[0] < 10:
        C_in = C

    return np.median(C_in, axis=0)

def fit_axis_pca(C_points):
    C = np.stack(C_points, axis=0)
    mu = C.mean(axis=0)
    X = C - mu
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    axis = Vt[0].copy()
    axis /= (np.linalg.norm(axis) + 1e-12)

    # residuals: distance to line
    proj = (X @ axis)[:, None] * axis[None, :]
    perp = X - proj
    rms = float(np.sqrt(np.mean(np.sum(perp * perp, axis=1))))
    return axis, rms, mu

def main():
    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)

    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    print("\n[INFO] Keep WORLD marker visible. PTU fixed. Press Ctrl+C to quit.\n")
    print(f"[INFO] Outward command sign = {OUTWARD_CMD_SIGN:+.0f}")
    print(f"[INFO] Scan 0 -> {TRAVEL_CM:.1f} cm with step {STEP_CM:.1f} cm\n")

    s_list = []
    C_list = []

    # assume starting at inner end (s=0)
    s = 0.0
    for k in range(int(TRAVEL_CM / STEP_CM) + 1):
        print(f"[POS] s={s:.2f}cm  estimating Cw ...")
        Cw = estimate_Cw(cap, detector, K, dist)
        if Cw is None:
            raise RuntimeError("Cannot estimate Cw. Make sure world marker is visible and stable.")
        print("      Cw =", np.array_str(Cw, precision=6))
        s_list.append(s)
        C_list.append(Cw)

        # move outward except after last
        if s + STEP_CM <= TRAVEL_CM + 1e-9:
            ds = STEP_CM
            cmd = OUTWARD_CMD_SIGN * ds
            print(f"      move outward by {ds:.2f}cm  (send {cmd:+.2f}cm)")
            send_stepper_delta_cm(sock, STEPPER_ID, cmd)
            flush_lines(lb, sock, 0.15)
            time.sleep(SETTLE_S)
            s += ds

    # Fit axis with PCA
    axis, rms, mu = fit_axis_pca(C_list)

    # Ensure axis points to increasing s (outward)
    if float(axis @ (C_list[-1] - C_list[0])) < 0:
        axis = -axis

    # Estimate cm->m scale along axis
    scales = []
    for i in range(len(C_list) - 1):
        dC = C_list[i+1] - C_list[i]
        ds_cm = s_list[i+1] - s_list[i]
        if abs(ds_cm) < 1e-9:
            continue
        scales.append(float((dC @ axis) / ds_cm))
    scales = np.array(scales, dtype=np.float64)
    scale_med = float(np.median(scales))
    scale_iqr = float(np.percentile(scales, 75) - np.percentile(scales, 25))

    print("\n================== CALIB RESULT ==================")
    print("axis_out_world =", np.array_str(axis, precision=6))
    print(f"line_fit_rms   = {rms*1000:.2f} mm   (smaller is better)")
    print(f"SLIDER_CM_TO_M = {scale_med:.6f}  m/cm   (IQR={scale_iqr:.6f})")
    print("===================================================\n")

    # # Return to inner end (optional)
    # # total travel we did is TRAVEL_CM; move back inward
    # back = -OUTWARD_CMD_SIGN * TRAVEL_CM
    # print(f"[RETURN] move back to inner end (send {back:+.2f}cm)")
    # send_stepper_delta_cm(sock, STEPPER_ID, back)
    # flush_lines(lb, sock, 0.15)

    sock.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
