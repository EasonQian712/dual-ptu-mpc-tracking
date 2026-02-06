import time
import numpy as np
import cv2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    ArduinoLineBuffer,
    rodrigues_to_R, make_T, invert_T, avg_rotation,
)

# =========================================================
# Global Config
# =========================================================
ARDUINO_IP = "192.168.137.231"
ARDUINO_PORT = 5000

ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"
WORLD_MARKER_ID = 31
WORLD_MARKER_SIZE_M = 0.072

# motion & sampling
SETTLE_S = 0.9                  # give servos time to settle (450ms easeTo -> 0.55~0.8)0.65
N_SAMPLES_PER_STEP = 30         # frames used for averaging per step15
MAX_STEP_DEG = 2.0              # chunk large move into small deltas3.0
MIN_OK_SAMPLES = 22           # if None -> auto = max(6, N_SAMPLES_PER_STEP//2)None

# sweep plan
SWEEP_AXIS = "pan"              # "pan" or "tilt"
OFFSETS = [-20, -15, -10, -5, 0, 5]  #list(range(-20, 21, 5))

# choose which side(s) to run
RUN_SIDES = ["L","R"]          # ["L"], ["R"], or ["L","R"]

# =========================================================
# Side-specific Config (edit this carefully!)
# =========================================================
SIDES = {
    "L": dict(
        name="LEFT",
        CAM_INDEX=2,
        INTRINSICS_NPZ="left_intrinsics.npz",
        PTU_ID=2,
        OUT_PIVOT_PC="pivot_pC_L.npy",
        OUT_PIVOT_PW="pivot_PW_L.npy",
    ),
    "R": dict(
        name="RIGHT",
        CAM_INDEX=1,
        INTRINSICS_NPZ="right_intrinsics.npz",
        PTU_ID=1,
        OUT_PIVOT_PC="pivot_pC_R.npy",
        OUT_PIVOT_PW="pivot_PW_R.npy",
    )
}


# =========================================================
# Helpers
# =========================================================
def get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id):
    return (pan1, tilt1) if int(ptu_id) == 1 else (pan2, tilt2)

def move_ptu_to(sock, lb, ptu_id, target_pan, target_tilt):
    """Move PTU to target angles using delta commands chunked by MAX_STEP_DEG."""
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
    cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    # move pan
    while True:
        d = float(target_pan - cur_pan)
        if abs(d) <= 0.5:  # Arduino servo quantization ~ 1deg
            break
        step = float(np.clip(d, -MAX_STEP_DEG, MAX_STEP_DEG))
        send_pan_tilt_delta(sock, lb, ptu_id, step, 0.0)
        time.sleep(SETTLE_S)
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    # move tilt
    while True:
        d = float(target_tilt - cur_tilt)
        if abs(d) <= 0.5:
            break
        step = float(np.clip(d, -MAX_STEP_DEG, MAX_STEP_DEG))
        send_pan_tilt_delta(sock, lb, ptu_id, 0.0, step)
        time.sleep(SETTLE_S)
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    return request_angles(sock, lb, timeout_s=1.0)

def collect_T_WC_samples(cap, detector, K, dist, n_samples, min_ok=None):
    """
    Collect pose samples of WORLD_MARKER_ID and return averaged T_WC (camera->world).
    Uses: rotation average + translation median.
    Return: (T_WC or None, got_count)
    """
    if min_ok is None:
        min_ok = max(6, n_samples // 2)

    Rcw_list, tcw_list = [], []
    got = 0

    for _ in range(n_samples * 6):
        frame = read_frame(cap)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)
        rvec, tvec, _ = find_marker_pose(corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
        if rvec is None or tvec is None:
            continue

        # solvePnP gives: X_cam = Rcw * X_world + tcw  => T_CW
        Rcw = rodrigues_to_R(rvec.reshape(3, 1))
        tcw = tvec.reshape(3,)

        Rcw_list.append(Rcw)
        tcw_list.append(tcw)
        got += 1
        if got >= n_samples:
            break

    if got < min_ok:
        return None, got

    Rcw_avg = avg_rotation(Rcw_list)
    tcw_med = np.median(np.array(tcw_list), axis=0)

    T_CW = make_T(Rcw_avg, tcw_med)   # world->camera
    T_WC = invert_T(T_CW)             # camera->world
    return T_WC, got


def solve_pivot(R_list, t_list):
    """
    Given many camera poses (R_i, t_i) for T_WC, solve:
      P_W = R_i p_C + t_i  for all i
    => [R_i, -I] [p_C; P_W] = -t_i
    """
    N = len(R_list)
    A = np.zeros((3 * N, 6), dtype=np.float64)
    b = np.zeros((3 * N,), dtype=np.float64)

    for i, (R, t) in enumerate(zip(R_list, t_list)):
        A[3*i:3*i+3, 0:3] = R
        A[3*i:3*i+3, 3:6] = -np.eye(3)
        b[3*i:3*i+3] = -t

    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    p_C = x[0:3]
    P_W = x[3:6]

    res = []
    for R, t in zip(R_list, t_list):
        err = (R @ p_C + t) - P_W
        res.append(np.linalg.norm(err))
    res = np.array(res, dtype=np.float64)

    return p_C, P_W, res


def calibrate_one_side(sock, lb, side_cfg):
    name = side_cfg["name"]
    CAM_INDEX = side_cfg["CAM_INDEX"]
    INTRINSICS_NPZ = side_cfg["INTRINSICS_NPZ"]
    PTU_ID = side_cfg["PTU_ID"]
    OUT_PIVOT_PC = side_cfg["OUT_PIVOT_PC"]
    OUT_PIVOT_PW = side_cfg["OUT_PIVOT_PW"]

    print("\n" + "="*60)
    print(f"[INFO] Pivot calib for {name}: CAM_INDEX={CAM_INDEX}, PTU_ID={PTU_ID}")
    print("[INFO] Keep WORLD marker fixed & fully visible in this camera.")
    print("="*60)

    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)

    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    # get base angles (current pose as sweep center)
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.2)
    base_pan, base_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, PTU_ID)
    print(f"[INFO] Base angles for PTU{PTU_ID}: pan={base_pan:.1f}, tilt={base_tilt:.1f}")
    print(f"[INFO] Sweep axis={SWEEP_AXIS}, offsets={OFFSETS}")

    R_meas, t_meas = [], []

    for off in OFFSETS:
        if SWEEP_AXIS == "pan":
            target_pan = float(base_pan + off)
            target_tilt = float(base_tilt)
        else:
            target_pan = float(base_pan)
            target_tilt = float(base_tilt + off)

        print(f"\n[STEP] Move PTU{PTU_ID} to pan={target_pan:.1f}, tilt={target_tilt:.1f}")
        move_ptu_to(sock, lb, PTU_ID, target_pan, target_tilt)

        # settle a bit before sampling
        time.sleep(0.2)

        T_WC, got = collect_T_WC_samples(
            cap, detector, K, dist,
            n_samples=N_SAMPLES_PER_STEP,
            min_ok=MIN_OK_SAMPLES,
        )

        if T_WC is None:
            print(f"[WARN] Not enough samples at this step (got={got}), skip.")
            continue

        R_meas.append(T_WC[:3, :3])
        t_meas.append(T_WC[:3, 3])
        print("[OK] got T_WC, t =", np.array_str(T_WC[:3, 3], precision=4))

    cap.release()

    N = len(R_meas)
    if N < 6:
        raise RuntimeError(f"{name}: Not enough poses: got {N}, need >= 6. "
                           f"Try larger OFFSETS / increase SETTLE_S / improve marker visibility.")

    p_C, P_W, res = solve_pivot(R_meas, t_meas)

    np.save(OUT_PIVOT_PC, p_C)
    np.save(OUT_PIVOT_PW, P_W)

    print("\n=========== PIVOT RESULT ===========")
    print(f"[SIDE] {name}")
    print("p_C (pivot in camera frame) =", np.array_str(p_C, precision=6))
    print("P_W (pivot in world frame)  =", np.array_str(P_W, precision=6))
    print("residual (m): mean=%.4f  p95=%.4f  max=%.4f" %
          (res.mean(), np.percentile(res, 95), res.max()))
    print("saved:", OUT_PIVOT_PC, OUT_PIVOT_PW)
    print("====================================\n")


def main():
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)

    # read boot lines (optional)
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    try:
        for s in RUN_SIDES:
            if s not in SIDES:
                raise ValueError(f"Unknown side '{s}'. Use 'L' or 'R'.")
            calibrate_one_side(sock, lb, SIDES[s])

    finally:
        sock.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
