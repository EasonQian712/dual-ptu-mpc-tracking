import time
import cv2
import numpy as np

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R, make_T, invert_T,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    project_point,
    ArduinoLineBuffer,
)

# =========================
# Config (LEFT camera + PTU2 + stepper2)
# =========================

# Arduino
ARDUINO_IP = "192.168.137.199"   
ARDUINO_PORT = 5000
PTU_ID = 1                      # LEFT PTU
STEPPER_ID = 1                  # LEFT slider

# Camera
CAM_INDEX = 1                   # LEFT camera index
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# Intrinsics & ref pose
INTRINSICS_NPZ = "right_intrinsics.npz"
T_WC_REF_PATH = "T_WC_R_ref.npy"

# Optional pivot (LEFT)
USE_PIVOT = True
PIVOT_PC_PATH = "pivot_pC_R.npy"
PIVOT_PW_PATH = "pivot_PW_R.npy"

# Human marker
HUMAN_MARKER_ID = 7
HUMAN_MARKER_SIZE_M = 0.10

# ===== Servo reference angles (must match your saved ref pose posture) =====
PAN_REF_DEG = 45.0
TILT_REF_DEG = 0.0

# ===== Rotation model (use your "current rotation" combo) =====
# From your best-candidate print:
# axis_pan='y', axis_tilt='x', order='pan_then_tilt', side='right', pan_sign=-1, tilt_sign=+1
ROT_AXIS_PAN = "y"
ROT_AXIS_TILT = "x"
ROT_ORDER = "pan_then_tilt"     # or "tilt_then_pan"
ROT_SIDE = "right"              # "right" => R = R_ref @ R_pan @ R_tilt
PAN_SIGN = +1.0
TILT_SIGN = +1.0

# ===== Slider geometry in world =====
# T_WC_ref 对应 slider=0（相对位移），slider 每次移动会让整个相机+PTU整体平移
# slider_direction_test测出来再填
SLIDER_AXIS_WORLD = np.array([0.741905,  0.00362,  -0.670495], dtype=np.float64)  # left: [-0.9096388, 0.0007541, -0.4153993]
                                                                                 # right: [0.760558, 0.053558, -0.647058] 
                                                            
SLIDER_CM_TO_M = 0.01498      # left: 0.00259; right: 0.0458/0.01498
SLIDER_REL_CM = 0.0             # 初始位置相对 ref(零点) 的滑台位移（cm，开环累计）
SLIDER_REL_CM_MIN = -10.0       # 安全限制：相对ref最多走 -10cm
SLIDER_REL_CM_MAX = +10.0       # 安全限制：相对ref最多走 +10cm

# ===== Timers =====
ANGLE_PERIOD = 0.25    # read angles
PTU_PERIOD = 0.25      # inner loop
SLIDER_PERIOD = 0.80   # outer loop

# ===== Outer loop: slider dominates =====
SLIDER_STEP_CM = 0.5            # 每次动 0.5cm
SLIDER_DEADBAND_PX = 120        # |u-u0| 超过这个再动 slider
SLIDER_CMD_SIGN = 1.0          # 如果发现方向反了，把它改成 -1

# ===== Inner loop: pan/tilt MPC 微调 =====
MAX_STEP_DEG = 2.0
CAND = [-1.0, 0.0, +1.0]        # 离散候选
HOLD_DEADBAND_PX = 25           # 已经居中到这个范围就不动

# Costs
W_CENTER = 1.0
W_VIEWANGLE = 0.7 # 0.2
W_DIST = 0.0      # 0.05
W_SMOOTH = 0.05   # 0.05
D_STAR = 0.6
OUT_OF_VIEW_PENALTY = 1e6

# =========================
# Rotation helpers
# =========================
def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=np.float64)

def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=np.float64)

def Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float64)

def R_axis(axis: str, theta: float):
    axis = axis.lower()
    if axis == "x":
        return Rx(theta)
    if axis == "y":
        return Ry(theta)
    if axis == "z":
        return Rz(theta)
    raise ValueError(f"Unknown axis: {axis}")

def compose_rotation(R_ref, d_pan, d_tilt):
    """
      side='right' : R = R_ref @ R_pan @ R_tilt (or swapped by order)
      side='left'  : R = R_pan @ R_tilt @ R_ref (or swapped by order)
    """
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
# Slider send helper (Arduino protocol)
# =========================
def send_stepper_delta_cm(sock, stepper_id: int, dist_cm: float):
    """
    Arduino expects: "2;stepperId;distCm;0\r"
    """
    msg = f"2;{int(stepper_id)};{float(dist_cm):.3f};0\r"
    sock.sendall(msg.encode("ascii"))

def flush_stepper_reply(lb, sock, timeout_s=0.15, max_reads_per_poll=50, verbose=False):
    """
    Read and discard lines from Arduino for a short time window.
    Use to eat ACK;STP / ERR lines after sending stepper command,
    so request_angles() won't parse them as ANG.
    """
    deadline = time.time() + timeout_s
    all_lines = []

    while time.time() < deadline:
        lines = lb.poll_lines(sock, max_reads=max_reads_per_poll)
        if not lines:
            time.sleep(0.005)
            continue

        all_lines.extend(lines)
        if verbose:
            for ln in lines:
                print("[FLUSH]", ln)

        # 如果这轮读到东西，稍微再读一次把尾巴吃干净
        #（不给 sleep 也行，但这里避免 busy loop）
        time.sleep(0.002)

    return all_lines

# =========================
# Utility: marker pixel center
# =========================
def marker_pixel_center(corners, ids, target_id):
    if ids is None or corners is None:
        return None
    ids_flat = ids.flatten()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            c = pts.mean(axis=0)
            return np.array([float(c[0]), float(c[1])], dtype=np.float64)
    return None

# =========================
# Pose from servo + slider (+ optional pivot)
# =========================
def T_WC_from_servo(T_WC_ref, pan_deg, tilt_deg, slider_rel_cm,
                    p_C=None, P_W=None):
    """
    pan/tilt -> rotation via your current rotation convention
    slider_rel_cm -> world translation along SLIDER_AXIS_WORLD (cm -> m)

    If pivot provided:
        t = (P_W + slider_shift) - R @ p_C
    else:
        t = t_ref + slider_shift
    """
    d_pan = np.deg2rad(PAN_SIGN * (pan_deg - PAN_REF_DEG))
    d_tilt = np.deg2rad(TILT_SIGN * (tilt_deg - TILT_REF_DEG))

    R_ref = T_WC_ref[:3, :3]
    t_ref = T_WC_ref[:3, 3].copy()

    R = compose_rotation(R_ref, d_pan, d_tilt)

    slider_shift = SLIDER_AXIS_WORLD * (slider_rel_cm * SLIDER_CM_TO_M)  # cm -> m

    if (p_C is not None) and (P_W is not None):
        p_C = np.asarray(p_C, dtype=np.float64).reshape(3,)
        P_W = np.asarray(P_W, dtype=np.float64).reshape(3,)
        t = (P_W + slider_shift) - R @ p_C
    else:
        t = t_ref + slider_shift

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

# =========================
# Cost (one step)
# =========================
def cost_one_step(K, dist, img_w, img_h, T_WC_next, P_h_W_pred, d_pan_cmd, d_tilt_cmd):
    # distance cost
    P_c_W = T_WC_next[:3, 3]
    dist_err = (np.linalg.norm(P_h_W_pred - P_c_W) - D_STAR)
    J_dist = dist_err * dist_err

    # world -> camera
    T_CW_next = invert_T(T_WC_next)
    P_h_C = (T_CW_next @ np.array([P_h_W_pred[0], P_h_W_pred[1], P_h_W_pred[2], 1.0], dtype=np.float64))[:3]

    if P_h_C[2] <= 1e-6 or (not np.all(np.isfinite(P_h_C))):
        return OUT_OF_VIEW_PENALTY, None

    v = P_h_C / (np.linalg.norm(P_h_C) + 1e-12)
    J_view = (1.0 - v[2]) ** 2

    uv = project_point(K, dist, P_h_C)
    if uv is None:
        J_center = OUT_OF_VIEW_PENALTY
    else:
        u, v2 = float(uv[0]), float(uv[1])
        if (u < 0) or (u >= img_w) or (v2 < 0) or (v2 >= img_h):
            J_center = OUT_OF_VIEW_PENALTY
        else:
            u0, v0 = img_w * 0.5, img_h * 0.5
            e = np.array([u - u0, v2 - v0], dtype=np.float64)
            J_center = float(e @ e)

    J_smooth = float(d_pan_cmd * d_pan_cmd + d_tilt_cmd * d_tilt_cmd)

    J = (W_CENTER * J_center +
         W_VIEWANGLE * J_view +
         W_DIST * J_dist +
         W_SMOOTH * J_smooth)
    return J, P_h_C

# =========================
def main():
    global SLIDER_REL_CM

    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)

    T_WC_ref = np.load(T_WC_REF_PATH)

    pC = PW = None
    if USE_PIVOT:
        pC = np.load(PIVOT_PC_PATH).astype(np.float64).reshape(3,)
        PW = np.load(PIVOT_PW_PATH).astype(np.float64).reshape(3,)
        print("[INFO] Pivot enabled.")
        print("       pC =", np.array_str(pC, precision=6))
        print("       PW =", np.array_str(PW, precision=6))
    else:
        print("[INFO] Pivot disabled.")

    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)

    # show boot lines if any
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    print("[INFO] Connected Arduino.")
    print("[INFO] Press 'q' to quit.")

    frame0 = read_frame(cap)
    if frame0 is None:
        raise RuntimeError("Cannot read camera")
    img_h, img_w = frame0.shape[:2]
    u0, v0 = img_w * 0.5, img_h * 0.5
    print(f"[INFO] Frame {img_w}x{img_h}, center=({u0:.1f},{v0:.1f})")

    # angle cache
    pan_cache = 0.0
    tilt_cache = 0.0
    last_ang = 0.0
    last_ptu = 0.0
    last_slider = 0.0

    # human motion estimate
    P_h_W_prev = None
    t_prev = time.time()

    try:
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.0)
        pan_cache = float(pan2) if PTU_ID == 2 else float(pan1)
        tilt_cache = float(tilt2) if PTU_ID == 2 else float(tilt1)
        print(f"[INFO] Initial angles: pan={pan_cache:.1f}, tilt={tilt_cache:.1f}")
        last_ang = time.time()
    except Exception as e:
        print("[WARN] Initial angles read failed:", e)
    
    print("[INFO] Running... Press 'q' to quit." )

    while True:
        now = time.time()

        frame = read_frame(cap)
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)

        # TIMER A: read angles
        if now - last_ang >= ANGLE_PERIOD:
            last_ang = now
            try:
                pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.35)
                pan_cache = float(pan2) if PTU_ID == 2 else float(pan1)
                tilt_cache = float(tilt2) if PTU_ID == 2 else float(tilt1)
            except Exception as e:
                cv2.putText(frame, f"[WARN] ANG fail: {e}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        pan = pan_cache
        tilt = tilt_cache

        # current pose
        T_WC = T_WC_from_servo(T_WC_ref, pan, tilt, SLIDER_REL_CM, p_C=pC if USE_PIVOT else None, P_W=PW if USE_PIVOT else None)

        # detect human marker
        rvec_h, tvec_h, _ = find_marker_pose(corners, ids, HUMAN_MARKER_ID, K, dist, HUMAN_MARKER_SIZE_M)
        uv_det = marker_pixel_center(corners, ids, HUMAN_MARKER_ID)

        if rvec_h is not None and tvec_h is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.drawFrameAxes(frame, K, dist, rvec_h, tvec_h, HUMAN_MARKER_SIZE_M * 0.5)
            
            # visualize center error (use detected pixel center if available)
            if uv_det is not None:
                u_det, v_det = float(uv_det[0]), float(uv_det[1])
                cv2.circle(frame, (int(round(u_det)), int(round(v_det))), 6, (0, 255, 0), -1)
            else:
                u_det, v_det = None, None
            cv2.circle(frame, (int(u0), int(v0)), 6, (0, 0, 255), -1)

            # world point
            P_h_C = tvec_h.reshape(3,)
            P_h_W = (T_WC @ np.array([P_h_C[0], P_h_C[1], P_h_C[2], 1.0], dtype=np.float64))[:3]

            # velocity estimate in world
            dt = max(1e-3, now - t_prev)
            V_h_W = np.zeros(3, dtype=np.float64) if P_h_W_prev is None else (P_h_W - P_h_W_prev) / dt
            P_h_W_pred = P_h_W + V_h_W * PTU_PERIOD



            # -------------------------
            # TIME B: OUTER LOOP slider (dominates)
            if (uv_det is not None) and (now - last_slider >= SLIDER_PERIOD):
                last_slider = now
                err_u = float(u_det - u0)

                if abs(err_u) > SLIDER_DEADBAND_PX:
                    # move slider in coarse steps
                    d_s_cm = SLIDER_CMD_SIGN * (SLIDER_STEP_CM if err_u > 0 else -SLIDER_STEP_CM)

                    # clamp
                    s_next = float(np.clip(SLIDER_REL_CM + d_s_cm, SLIDER_REL_CM_MIN, SLIDER_REL_CM_MAX))
                    d_s_cm = s_next - SLIDER_REL_CM

                    if abs(d_s_cm) > 1e-6:
                        send_stepper_delta_cm(sock, STEPPER_ID, d_s_cm)
                        # slider发完命令→吃掉ACK/ERR行
                        flush_stepper_reply(lb, sock, timeout_s=0.15)


                        SLIDER_REL_CM = s_next
                        cv2.putText(frame, f"[SLIDER] ds={d_s_cm:+.2f}cm  s={SLIDER_REL_CM:+.2f}cm",
                                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

            # -------------------------
            # TIMER C: INNER LOOP PTU MPC (micro-adjust)
            # -------------------------
            if now - last_ptu >= PTU_PERIOD:
                last_ptu = now

                # if already centered -> hold still
                hold = False
                if uv_det is not None:
                    epx = float(np.linalg.norm(np.array([u_det - u0, v_det - v0], dtype=np.float64)))
                    if epx < HOLD_DEADBAND_PX:
                        hold = True

                if hold:
                    d_pan, d_tilt = 0.0, 0.0
                    bestJ = 0.0
                else:
                    bestJ = 1e18
                    best_cmd = (0.0, 0.0)

                    for a in CAND:
                        for b in CAND:
                            d_pan = a * MAX_STEP_DEG
                            d_tilt = b * MAX_STEP_DEG

                            pan_n = pan + d_pan
                            tilt_n = tilt + d_tilt

                            T_WC_next = T_WC_from_servo(
                                T_WC_ref, pan_n, tilt_n, SLIDER_REL_CM,
                                p_C=pC if USE_PIVOT else None,
                                P_W=PW if USE_PIVOT else None
                            )

                            J, _ = cost_one_step(K, dist, img_w, img_h, T_WC_next, P_h_W_pred, d_pan, d_tilt)
                            if J < bestJ:
                                bestJ = J
                                best_cmd = (d_pan, d_tilt)

                    d_pan, d_tilt = best_cmd

                # send PTU command
                send_pan_tilt_delta(sock, lb, PTU_ID, d_pan, d_tilt)

                cv2.putText(frame,
                            f"pan={pan:.1f} tilt={tilt:.1f} cmd=({d_pan:+.1f},{d_tilt:+.1f}) "
                            f"s={SLIDER_REL_CM:+.2f}cm J={bestJ:.1f}",
                            (10, img_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

            # update memory
            P_h_W_prev = P_h_W
            t_prev = now

        else:
            cv2.putText(frame, f"Human marker {HUMAN_MARKER_ID} not found", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("single_cam_slider_outer_mpc", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    sock.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
