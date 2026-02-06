import time
import csv
import numpy as np
import cv2

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    ArduinoLineBuffer,
    rodrigues_to_R, make_T, invert_T, avg_rotation,
)

# ============================================================
# CONFIG (edit if needed)
# ============================================================

# --- Arduino / PTU ---
ARDUINO_IP = "192.168.137.228"   # <= 改成你现在的 Arduino IP
ARDUINO_PORT = 5000
PTU_ID_LEFT = 1              # 左 PTU 在 Arduino 端的 ID（你之前一直是 2）

# --- Left camera ---
CAM_INDEX = 1                    # 左相机 index（你之前一直是 2）
INTRINSICS_NPZ = "right_intrinsics.npz"

ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"
WORLD_MARKER_ID = 31
WORLD_MARKER_SIZE_M = 0.075

# --- Motion plan (safe small sweeps) ---
PAN_OFFSETS  = [-15, -10, -5, 0, 5, 10, 15]
TILT_OFFSETS = [-10, -5, 0, 5, 10]
# 组合动作（用于识别“顺序”更稳）
COMBO_LIST = [(-10, -5), (-10, +5), (+10, -5), (+10, +5)]

# --- Motion / sampling ---
SETTLE_S = 0.65              # 等待云台稳定（ServoEasing 450ms，建议 0.6~0.8）
MAX_STEP_DEG = 3.0           # 分段移动，避免一次走太大
N_SAMPLES_PER_POSE = 15      # 每个姿态采样帧数（PnP 抖动 -> 平均）
MIN_OK_SAMPLES = max(6, N_SAMPLES_PER_POSE // 2)

OUT_CSV = "identify_servo_model_right_log.csv"


# ============================================================
# Small math helpers
# ============================================================

def Rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]], dtype=np.float64)

def Ry(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=np.float64)

def Rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float64)

AXIS_R = {"x": Rx, "y": Ry, "z": Rz}

def rot_err_deg(R_pred, R_meas):
    """Geodesic angle between rotations in degrees."""
    R = R_pred.T @ R_meas
    tr = float(np.trace(R))
    c = (tr - 1.0) * 0.5
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))

def get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id):
    return (pan1, tilt1) if int(ptu_id) == 1 else (pan2, tilt2)

def move_ptu_to(sock, lb, ptu_id, target_pan, target_tilt):
    """用 delta 命令分段移动到目标角度（避免一次太大）。"""
    # 读当前角度
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
    cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    # pan
    while True:
        d = float(target_pan - cur_pan)
        if abs(d) <= 0.5:  # Arduino 角度常是 1deg 量化，留余量
            break
        step = float(np.clip(d, -MAX_STEP_DEG, MAX_STEP_DEG))
        send_pan_tilt_delta(sock, lb, ptu_id, step, 0.0)
        time.sleep(SETTLE_S)
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, ptu_id)

    # tilt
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

def measure_T_WC(cap, detector, K, dist):
    """
    用 world marker (31) 做 PnP，返回测得的 T_WC（camera->world）。
    world 坐标系就是 marker 坐标系。
    """
    Rcw_list, tcw_list = [], []
    got = 0

    for _ in range(N_SAMPLES_PER_POSE * 6):
        frame = read_frame(cap)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)

        rvec, tvec, _ = find_marker_pose(corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
        if rvec is None:
            # 画面提示
            cv2.putText(frame, "WORLD MARKER NOT FOUND", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("identify_model_left", frame)
            cv2.waitKey(1)
            continue

        # 画轴方便你确认姿态
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        cv2.drawFrameAxes(frame, K, dist, rvec, tvec, WORLD_MARKER_SIZE_M * 0.5)
        cv2.putText(frame, f"marker {WORLD_MARKER_ID} OK (sampling {got+1}/{N_SAMPLES_PER_POSE})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("identify_model_left", frame)
        cv2.waitKey(1)

        Rcw = rodrigues_to_R(rvec.reshape(3, 1))     # world->camera
        tcw = tvec.reshape(3,)                       # world->camera
        Rcw_list.append(Rcw)
        tcw_list.append(tcw)
        got += 1
        if got >= N_SAMPLES_PER_POSE:
            break

    if got < MIN_OK_SAMPLES:
        return None

    Rcw_avg = avg_rotation(Rcw_list)
    tcw_med = np.median(np.array(tcw_list), axis=0)

    T_CW = make_T(Rcw_avg, tcw_med)
    T_WC = invert_T(T_CW)
    return T_WC


# ============================================================
# Candidate model evaluation
# ============================================================

def predict_R_WC(R_ref, pan0, tilt0, pan, tilt,
                 axis_pan, axis_tilt,
                 order, side, pan_sign, tilt_sign):
    """
    side:
      - "right": R = R_ref @ dR(...)
      - "left" : R = dR(...) @ R_ref
    order:
      - "pan_then_tilt" or "tilt_then_pan"
    """
    dpan  = np.radians(pan_sign  * (pan  - pan0))
    dtilt = np.radians(tilt_sign * (tilt - tilt0))

    Rpan  = AXIS_R[axis_pan](dpan)
    Rtilt = AXIS_R[axis_tilt](dtilt)

    if order == "pan_then_tilt":
        dR = Rpan @ Rtilt
    else:
        dR = Rtilt @ Rpan

    if side == "right":
        return R_ref @ dR
    else:
        return dR @ R_ref


def main():
    # intrinsics
    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)

    # camera + detector
    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    # connect Arduino
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    # 打印一下 boot
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    # read base angles
    pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
    base_pan, base_tilt = get_angles_for_ptu(pan1, tilt1, pan2, tilt2, PTU_ID_LEFT)

    print("============================================================")
    print(f"[INFO] Identify model with LEFT camera: CAM_INDEX={CAM_INDEX}, PTU_ID={PTU_ID_LEFT}")
    print(f"[INFO] WORLD marker id={WORLD_MARKER_ID}, size={WORLD_MARKER_SIZE_M}m")
    print("============================================================")
    print(f"[INFO] Base angles: pan={base_pan:.1f}, tilt={base_tilt:.1f}")
    print(f"[INFO] PAN_OFFSETS={PAN_OFFSETS}")
    print(f"[INFO] TILT_OFFSETS={TILT_OFFSETS}")
    print(f"[INFO] COMBO_LIST={COMBO_LIST}")
    print("[INFO] Keep world marker fully visible. Press 'q' in the image window to abort.\n")

    # dataset: list of dict {pan, tilt, R_WC_meas}
    data = []

    # helper to do one pose
    def do_pose(target_pan, target_tilt, tag):
        nonlocal data
        print(f"\n[POSE] {tag}: move to pan={target_pan:.1f}, tilt={target_tilt:.1f}")
        pan1_, tilt1_, pan2_, tilt2_ = move_ptu_to(sock, lb, PTU_ID_LEFT, target_pan, target_tilt)
        cur_pan, cur_tilt = get_angles_for_ptu(pan1_, tilt1_, pan2_, tilt2_, PTU_ID_LEFT)
        print(f"[POSE] reached pan={cur_pan:.1f}, tilt={cur_tilt:.1f}")

        T_WC = measure_T_WC(cap, detector, K, dist)
        if T_WC is None:
            print("[WARN] Not enough valid PnP samples at this pose -> skip")
            return

        R_WC = T_WC[:3, :3]
        data.append({"pan": float(cur_pan), "tilt": float(cur_tilt), "R_WC": R_WC})
        print("[OK] captured pose; t_WC =", np.array_str(T_WC[:3, 3], precision=4))

    # 0) base pose first
    do_pose(base_pan, base_tilt, "BASE")

    # 1) pan sweep (tilt fixed)
    for off in PAN_OFFSETS:
        do_pose(base_pan + off, base_tilt, f"PAN off={off:+}")

    # 2) tilt sweep (pan fixed)
    for off in TILT_OFFSETS:
        do_pose(base_pan, base_tilt + off, f"TILT off={off:+}")

    # 3) combo poses
    for dp, dt in COMBO_LIST:
        do_pose(base_pan + dp, base_tilt + dt, f"COMBO dp={dp:+}, dt={dt:+}")

    if len(data) < 8:
        raise RuntimeError(f"Too few poses collected ({len(data)}). Make marker easier to see, increase settle, retry.")

    # choose reference as the first pose in data (should be BASE)
    pan0 = data[0]["pan"]
    tilt0 = data[0]["tilt"]
    R_ref = data[0]["R_WC"]

    # write raw log
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "pan_deg", "tilt_deg"])
        for i, d in enumerate(data):
            w.writerow([i, d["pan"], d["tilt"]])

    # evaluate candidates
    results = []
    axes = ["x", "y", "z"]
    orders = ["pan_then_tilt", "tilt_then_pan"]
    sides = ["right", "left"]
    signs = [-1.0, +1.0]

    for axis_pan in axes:
        for axis_tilt in axes:
            for order in orders:
                for side in sides:
                    for pan_sign in signs:
                        for tilt_sign in signs:
                            errs = []
                            for d in data[1:]:  # skip ref itself
                                Rm = d["R_WC"]
                                Rp = predict_R_WC(
                                    R_ref, pan0, tilt0, d["pan"], d["tilt"],
                                    axis_pan, axis_tilt, order, side, pan_sign, tilt_sign
                                )
                                errs.append(rot_err_deg(Rp, Rm))
                            errs = np.array(errs, dtype=np.float64)
                            results.append({
                                "axis_pan": axis_pan,
                                "axis_tilt": axis_tilt,
                                "order": order,
                                "side": side,
                                "pan_sign": pan_sign,
                                "tilt_sign": tilt_sign,
                                "mean": float(np.mean(errs)),
                                "median": float(np.median(errs)),
                                "p95": float(np.percentile(errs, 95)),
                                "max": float(np.max(errs)),
                            })

    results.sort(key=lambda x: (x["mean"], x["p95"]))

    print("\n================ BEST CANDIDATES (rotation error) ================")
    for k in range(min(10, len(results))):
        r = results[k]
        print(f"[{k}] side={r['side']:<5} order={r['order']:<13} "
              f"pan={r['axis_pan']}(sign {r['pan_sign']:+.0f})  "
              f"tilt={r['axis_tilt']}(sign {r['tilt_sign']:+.0f})  "
              f"mean={r['mean']:.3f}deg  p95={r['p95']:.3f}deg  max={r['max']:.3f}deg")
    print("=================================================================\n")

    best = results[0]
    print("=============== RECOMMENDED UPDATE FOR T_WC_from_servo ===============")
    print("Use these settings (left camera / left PTU):")
    print(best)
    print("\nIf best['side']=='right':   R = R_ref @ R_pan @ R_tilt (or swapped by order)")
    print("If best['side']=='left' :   R = R_pan @ R_tilt @ R_ref (or swapped by order)")
    print("Where R_pan = R_axis(best['axis_pan'])(d_pan), d_pan = rad(pan_sign*(pan-pan_ref))")
    print("      R_tilt= R_axis(best['axis_tilt'])(d_tilt), d_tilt=rad(tilt_sign*(tilt-tilt_ref))")
    print("=====================================================================\n")

    sock.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
