import time
import cv2
import numpy as np

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    connect_to_arduino, request_angles, send_pan_tilt_delta,
    invert_T, project_point,
    ArduinoLineBuffer,
)

# =========================
# 0) CONFIG
# =========================

# ---- Arduino / IDs ----
ARDUINO_IP = "192.168.137.116"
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

# ---- Servo reference angles (match how ref captured) ----
PAN_REF_L, TILT_REF_L = 120.0, 0.0
PAN_REF_R, TILT_REF_R = 45.0, 15.0

# Signs from your discovered convention (ONLY for pose model)
PAN_SIGN_L,  TILT_SIGN_L  = -1.0, +1.0
PAN_SIGN_R,  TILT_SIGN_R  = -1.0, +1.0

# ---- PTU physical limits ----
PAN_MIN_L, PAN_MAX_L = 0.0, 180.0
PAN_MIN_R, PAN_MAX_R = 0.0, 180.0
TILT_MIN_L, TILT_MAX_L = -45.0, 45.0
TILT_MIN_R, TILT_MAX_R = -45.0, 45.0

# ---- Rotation convention ----
ROT_AXIS_PAN = "y"
ROT_AXIS_TILT = "x"
ROT_ORDER = "pan_then_tilt"
ROT_SIDE  = "right"

# =========================
# 1) SLIDER CALIB (your latest scan)
# =========================
TRAVEL_CM = 18.0

axisL_out_world = np.array([0.999024, 0.005878, 0.043782], dtype=np.float64)
axisR_out_world = np.array([-0.996952,  0.037126,  0.068623], dtype=np.float64)

SLIDER_CM_TO_M_L = 0.008108
SLIDER_CM_TO_M_R = 0.010471

# Outward command sign: what Arduino sign makes it go OUTWARD
OUT_SIGN_L = +1   # left outward send +cm
OUT_SIGN_R = -1   # right outward send -cm

# =========================
# 2) BOOT TO MID (new)
# =========================
BOOT_TO_MID = True
BOOT_TARGET_CM = 9.0
BOOT_STEP_CM = 0.5
BOOT_SETTLE_S = 0.08

# After boot, we re-zero sL=sR=0 (relative to mid), so allowed range:
S_MIN = -BOOT_TARGET_CM
S_MAX = TRAVEL_CM - BOOT_TARGET_CM

# =========================
# 3) OUTER LOOP (stepper)
# =========================
SLIDER_PERIOD = 0.6
COOLDOWN_S = 0.8
DEADBAND_M = 0.03           # 3cm along rail g
STEP_G_M   = 0.005          # 5mm along g per action
MAX_CMD_CM = 1.0            # per-command clamp
POS_LPF_ALPHA = 0.7

# =========================
# 4) INNER LOOP (PTU discrete MPC)
# =========================
PTU_PERIOD = 0.25
MAX_STEP_DEG = 2.0
CAND = [-1.0, 0.0, +1.0]

HOLD_DB_ENTER_PX = 25.0
HOLD_DB_EXIT_PX  = 40.0
HOLD_MIN_S = 0.6
VEL_ENTER_MPS = 0.08

W_CENTER = 1.0
W_VIEW   = 0.2
W_SMOOTH = 0.05
OUT_PEN  = 1e6

EPS = 1e-9

# =========================
# Helpers: rotation/pose
# =========================
def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=np.float64)

def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float64)

def R_axis(axis: str, theta: float):
    axis = axis.lower()
    if axis == "x": return Rx(theta)
    if axis == "y": return Ry(theta)
    raise ValueError(axis)

def compose_rotation(R_ref, d_pan, d_tilt):
    R_pan  = R_axis(ROT_AXIS_PAN, d_pan)
    R_tilt = R_axis(ROT_AXIS_TILT, d_tilt)

    if ROT_ORDER == "pan_then_tilt":
        A, B = R_pan, R_tilt
    else:
        A, B = R_tilt, R_pan

    if ROT_SIDE == "right":
        return R_ref @ A @ B
    else:
        return A @ B @ R_ref

def T_WC_from_servo_with_slider_zeroed(
    T_WC_ref,
    pan_deg, tilt_deg,
    pan_sign, tilt_sign, pan_ref_deg, tilt_ref_deg,
    s_rel_cm, axis_out_world, cm_to_m,
    p_C=None, P_W0=None
):
    """
    s_rel_cm: slider relative to MID (boot) position
    P_W0: pivot world position at MID (boot) position
    """
    d_pan  = np.deg2rad(float(pan_sign)  * (float(pan_deg)  - float(pan_ref_deg)))
    d_tilt = np.deg2rad(float(tilt_sign) * (float(tilt_deg) - float(tilt_ref_deg)))

    R_ref = T_WC_ref[:3, :3]
    R = compose_rotation(R_ref, d_pan, d_tilt)

    shiftW = axis_out_world * (float(s_rel_cm) * float(cm_to_m))

    if (p_C is not None) and (P_W0 is not None):
        t = (P_W0 + shiftW) - R @ p_C
    else:
        # fallback
        t = T_WC_ref[:3, 3].copy() + shiftW

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3]  = t
    return T

# =========================
# Helpers: IO + parsing
# =========================
def send_stepper_delta_cm(sock, stepper_id: int, dist_cm: float):
    msg = f"2;{int(stepper_id)};{float(dist_cm):.3f};0\r"
    sock.sendall(msg.encode("ascii"))

# clear any pending replies after sending stepper commands
def flush_stepper_reply(lb, sock, timeout_s=0.12):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        lines = lb.poll_lines(sock, max_reads=50)
        if not lines:
            time.sleep(0.005)

# obtain pixel center of given marker ID
def marker_pixel_center(corners, ids, target_id):
    if ids is None or corners is None:
        return None
    ids_flat = ids.flatten()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            return pts.mean(axis=0).astype(np.float64)
    return None

# =========================
# Boot: move both to mid
# =========================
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
    return target, target  # abs positions

# =========================
# Cost for PTU MPC (per camera)
# =========================
def cost_ptu_one_cam(K, dist, img_w, img_h, T_WC, P_h_W, dpan_cmd, dtilt_cmd):
    # world -> camera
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

    # view-angle-ish regularizer (optional)
    vv = P_c / (np.linalg.norm(P_c) + 1e-12)
    J_view = float((1.0 - vv[2]) ** 2)

    J_smooth = float(dpan_cmd*dpan_cmd + dtilt_cmd*dtilt_cmd)
    return W_CENTER*J_center + W_VIEW*J_view + W_SMOOTH*J_smooth

# =========================
def main():
    # normalize axes
    aL = axisL_out_world / (np.linalg.norm(axisL_out_world) + 1e-12)
    aR = axisR_out_world / (np.linalg.norm(axisR_out_world) + 1e-12)

    # define a global rail direction g (stable)
    g = aL + (-aR)
    if np.linalg.norm(g) < 1e-6:
        g = aL.copy()
    g = g / (np.linalg.norm(g) + 1e-12)
    print("[INFO] g_rail =", np.array_str(g, precision=6))

    # open cameras
    capL = open_camera(CAM_INDEX_L, CAM_W, CAM_H)
    capR = open_camera(CAM_INDEX_R, CAM_W, CAM_H)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    # arduino
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    lb.drain(sock)

    # read one frame for size
    fL0 = read_frame(capL)
    fR0 = read_frame(capR)
    if fL0 is None or fR0 is None:
        raise RuntimeError("Cannot read cameras.")
    hL, wL = fL0.shape[:2]
    hR, wR = fR0.shape[:2]
    print(f"[INFO] Left {wL}x{hL}, Right {wR}x{hR}")

    # -------------------------
    # BOOT: move to mid (ABS), then re-zero s_rel=0 and UPDATE pivot reference PW0
    # -------------------------
    if BOOT_TO_MID:
        sL_abs, sR_abs = boot_to_mid(sock, lb)
    else:
        sL_abs, sR_abs = 0.0, 0.0

    # "update reference": pivot at MID (boot) position
    PW_L0 = PW_L + aL * (sL_abs * SLIDER_CM_TO_M_L)
    PW_R0 = PW_R + aR * (sR_abs * SLIDER_CM_TO_M_R)

    # now re-zero slider relative state (MID is 0)
    sL = 0.0
    sR = 0.0
    print(f"[INFO] Slider re-zeroed at MID: sL=sR=0 (range [{S_MIN:+.1f},{S_MAX:+.1f}] cm)")
    print("[INFO] Updated pivot PW_L0 / PW_R0 for boot reference.\n")

    # caches
    pan1=tilt1=pan2=tilt2=0.0
    last_ang = 0.0        # the timestamp of the last angles query
    last_step = 0.0       # the timestamp of the last stepper query
    last_step_cmd = 0.0   # the timestamp of the last stepper command
    last_ptu = 0.0        # the timestamp of the last PTU command

    P_filt = None
    P_prev = None
    t_prev = time.time()

    # hold logic (global)
    hold_center = False
    hold_until = 0.0

    print("[INFO] Running. Press 'q' to quit.")
    while True:
        now = time.time()

        fL = read_frame(capL)
        fR = read_frame(capR)
        if fL is None or fR is None:
            continue

        gL = cv2.cvtColor(fL, cv2.COLOR_BGR2GRAY)
        gR = cv2.cvtColor(fR, cv2.COLOR_BGR2GRAY)
        cL, idL = detect_markers(gL, detector)
        cR, idR = detect_markers(gR, detector)

        uvL = marker_pixel_center(cL, idL, HUMAN_MARKER_ID)
        uvR = marker_pixel_center(cR, idR, HUMAN_MARKER_ID)

        # refresh angles
        if now - last_ang >= 0.25:
            last_ang = now
            try:
                pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.25)
            except Exception:
                pass

        panL, tiltL = (pan1, tilt1) if PTU_L == 1 else (pan2, tilt2)
        panR, tiltR = (pan1, tilt1) if PTU_R == 1 else (pan2, tilt2)

        # current pose with slider relative to MID
        T_WC_L = T_WC_from_servo_with_slider_zeroed(
            T_WC_L_REF, panL, tiltL,
            PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
            sL, aL, SLIDER_CM_TO_M_L,
            p_C=(pC_L if USE_PIVOT else None),
            P_W0=(PW_L0 if USE_PIVOT else None),
        )
        T_WC_R = T_WC_from_servo_with_slider_zeroed(
            T_WC_R_REF, panR, tiltR,
            PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
            sR, aR, SLIDER_CM_TO_M_R,
            p_C=(pC_R if USE_PIVOT else None),
            P_W0=(PW_R0 if USE_PIVOT else None),
        )

        # solvePnP for marker7 (tvec in camera frame)
        rvecL, tvecL, _ = find_marker_pose(cL, idL, HUMAN_MARKER_ID, K_L, D_L, HUMAN_MARKER_SIZE_M)
        rvecR, tvecR, _ = find_marker_pose(cR, idR, HUMAN_MARKER_ID, K_R, D_R, HUMAN_MARKER_SIZE_M)
        okL = (tvecL is not None)
        okR = (tvecR is not None)

        # if neither sees marker -> show and continue
        if (not okL) and (not okR):
            view = np.hstack([fL, fR])
            cv2.putText(view, "marker7 not found (both)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            cv2.imshow("dual_stepper_outer_ptu_inner", view)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            continue

        # fuse world position
        P_cands = []
        if okL:
            P_L_C = tvecL.reshape(3,)
            P_L_W = (T_WC_L @ np.array([P_L_C[0], P_L_C[1], P_L_C[2], 1.0], dtype=np.float64))[:3]
            P_cands.append(P_L_W)
        if okR:
            P_R_C = tvecR.reshape(3,)
            P_R_W = (T_WC_R @ np.array([P_R_C[0], P_R_C[1], P_R_C[2], 1.0], dtype=np.float64))[:3]
            P_cands.append(P_R_W)

        P = np.mean(np.stack(P_cands, axis=0), axis=0)

        # LPF + velocity
        if P_filt is None:
            P_filt = P.copy()
        else:
            P_filt = POS_LPF_ALPHA * P_filt + (1.0 - POS_LPF_ALPHA) * P

        dt = max(1e-3, now - t_prev)
        V = np.zeros(3, dtype=np.float64) if (P_prev is None) else (P_filt - P_prev) / dt
        speed = float(np.linalg.norm(V))
        P_pred = P_filt + V * PTU_PERIOD

        # camera centers + midpoint
        C_L = T_WC_L[:3, 3].copy()
        C_R = T_WC_R[:3, 3].copy()
        C_mid = 0.5 * (C_L + C_R)

        # error along g (=> left/right)
        e_g = float((P_filt - C_mid) @ g)

        # =========================
        # OUTER LOOP: steppers (both move same world direction)
        # =========================
        tag = "HOLD"
        dsL = dsR = 0.0

        if (now - last_step) >= SLIDER_PERIOD:
            last_step = now

            if (abs(e_g) > DEADBAND_M) and ((now - last_step_cmd) > COOLDOWN_S):
                last_step_cmd = now
                dq_m = (STEP_G_M if e_g > 0 else -STEP_G_M)

                dotL = float(aL @ g)
                dotR = float(aR @ g)

                # avoid near-zero projection
                dot_min = 0.12
                if abs(dotL) < dot_min: dotL = np.sign(dotL) * dot_min if dotL != 0 else dot_min
                if abs(dotR) < dot_min: dotR = np.sign(dotR) * dot_min if dotR != 0 else dot_min

                dsL = float(dq_m / (SLIDER_CM_TO_M_L * dotL + EPS))
                dsR = float(dq_m / (SLIDER_CM_TO_M_R * dotR + EPS))

                dsL = float(np.clip(dsL, -MAX_CMD_CM, +MAX_CMD_CM))
                dsR = float(np.clip(dsR, -MAX_CMD_CM, +MAX_CMD_CM))

                # clamp to safe range (MID-zeroed)
                sL_next = float(np.clip(sL + dsL, S_MIN, S_MAX))
                sR_next = float(np.clip(sR + dsR, S_MIN, S_MAX))
                dsL_eff = sL_next - sL
                dsR_eff = sR_next - sR

                if abs(dsL_eff) > 1e-6:
                    send_stepper_delta_cm(sock, STEPPER_L, OUT_SIGN_L * dsL_eff)
                if abs(dsR_eff) > 1e-6:
                    send_stepper_delta_cm(sock, STEPPER_R, OUT_SIGN_R * dsR_eff)

                flush_stepper_reply(lb, sock, timeout_s=0.12)

                sL, sR = sL_next, sR_next
                tag = "MOVE"

        # =========================
        # INNER LOOP: PTU discrete MPC (per camera, 3x3)
        # =========================
        if now - last_ptu >= PTU_PERIOD:
            last_ptu = now

            # hold logic: if one of cameras already centered and target slow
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
                # ---- L ----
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

                # ---- R ----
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

            # send PTU commands
            send_pan_tilt_delta(sock, lb, PTU_L, float(dpanL), float(dtiltL))
            send_pan_tilt_delta(sock, lb, PTU_R, float(dpanR), float(dtiltR))
            lb.poll_lines(sock, max_reads=2)

        # overlay
        view = np.hstack([fL, fR])
        cv2.putText(view, f"e_g={e_g:+.3f}m  sL={sL:+.2f}cm sR={sR:+.2f}cm  {tag}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
        cv2.putText(view, f"panL={panL:.1f} tiltL={tiltL:.1f}   panR={panR:.1f} tiltR={tiltR:.1f}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,0), 2)

        cv2.imshow("dual_stepper_outer_ptu_inner", view)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

        # update memory
        P_prev = P_filt.copy()
        t_prev = now

    sock.close()
    capL.release()
    capR.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()