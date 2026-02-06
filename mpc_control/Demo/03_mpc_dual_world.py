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
# Configuration
# =========================

# Arduino
ARDUINO_IP = "192.168.137.73"
ARDUINO_PORT = 5000
PTU_L = 2   # left PTU id
PTU_R = 1   # right PTU id

# Cameras
CAM_INDEX_L = 2
CAM_INDEX_R = 1
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# intrinsics + ref poses
intrL = np.load("left_intrinsics.npz")
K_L = intrL["K"].astype(np.float64)
D_L = intrL["dist"].astype(np.float64).reshape(-1)

intrR = np.load("right_intrinsics.npz")
K_R = intrR["K"].astype(np.float64)
D_R = intrR["dist"].astype(np.float64).reshape(-1)

# turn the point in camera frame to that in world frame
T_WC_L_REF = np.load("T_WC_L_ref.npy")
T_WC_R_REF = np.load("T_WC_R_ref.npy")

# pivot (per camera)
pC_L = np.load("pivot_pC_L.npy")   # pivot in LEFT camera frame
PW_L = np.load("pivot_PW_L.npy")   # pivot in world frame (from LEFT calib)

pC_R = np.load("pivot_pC_R.npy")   # pivot in RIGHT camera frame
PW_R = np.load("pivot_PW_R.npy")   # pivot in world frame (from RIGHT calib)

# marker (human)
HUMAN_MARKER_ID = 7
HUMAN_MARKER_SIZE_M = 0.1 # side length of the square, the unit is meter

# ref angles（left and right are different, depending on the initial posture）
PAN_REF_L = 120.0
TILT_REF_L = 0.0
PAN_REF_R = 45.0
TILT_REF_R = 0.0

PAN_SIGN_L  = -1.0
TILT_SIGN_L = +1.0
PAN_SIGN_R = -1.0
TILT_SIGN_R = +1.0

# control
CONTROL_PERIOD = 0.25
MAX_STEP_DEG = 2.0
CAND = [-1.0, 0.0, +1.0]

# --- lock / deadband ---
CENTER_ENTER_PX = 25.0   # 进入锁定：误差小于这个
CENTER_EXIT_PX  = 40.0   # 退出锁定：误差大于这个（要比 ENTER 大，形成滞回）
VEL_ENTER_MPS   = 0.08   # 进入锁定还要求目标速度小（避免人还在动时锁住）
HOLD_MIN_S      = 0.6    # 进入锁定后至少保持这么久不动，防抖

# costs
W_CENTER = 1.0     # target object should be in the center of the image as much as possible
W_BASELINE = 0.0   # the angle between the two cameras should be 60° as close as possible
W_DIST = 0.0      # the distance between the camera to the target should be 1.2m as close as possible
W_SMOOTH = 0.05    # the control action should be smooth as much as possible
D_STAR = 0.8
THETA_STAR_DEG = 60.0
OUT_PEN = 1e6      # if the projection point run out of the image, give a big penalty

EXPERIMENT_MODE = 0

# rotation about the z-axis
def Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=float)

# rotation about the x-axis
def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=float)

# rotation about the y-axis
def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=float)

# determine if centered
def marker_pixel_center(corners, ids, target_id):
    if ids is None or corners is None:
        return None
    ids_flat = ids.flatten()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            return pts.mean(axis=0).astype(np.float64)  # (u,v)
    return None

# approximate the current camera pose from the servo angle
def T_WC_from_servo(T_WC_ref, pan_deg, tilt_deg,
                    pan_sign, tilt_sign, pan_ref_deg, tilt_ref_deg,
                    p_C=None, P_W=None,
                    axis_pan="y", axis_tilt="x",
                    order="pan_then_tilt",
                    side="right"):
    """
    Recommended (side='right'):
        R = R_ref @ R_pan @ R_tilt   (or swapped by 'order')
    pivot translation (optional):
        t = P_W - R @ p_C
    """

    def R_axis(axis, th):
        if axis == "x": return Rx(th)
        if axis == "y": return Ry(th)
        if axis == "z": return Rz(th)
        raise ValueError(f"bad axis: {axis}")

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

    # side decides left-multiply vs right-multiply
    if side == "right":
        R = R_ref @ R_inc
    elif side == "left":
        R = R_inc @ R_ref
    else:
        raise ValueError(f"bad side: {side}")

    # translation: pivot if provided, else fallback to t_ref
    if (p_C is not None) and (P_W is not None):
        p_C = np.asarray(p_C, dtype=float).reshape(3,)
        P_W = np.asarray(P_W, dtype=float).reshape(3,)
        t = P_W - R @ p_C
    else:
        t = t_ref

    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T



# tool function to calculate the angle between two vectors
def angle_between(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    c = float(np.clip(a @ b, -1.0, 1.0))
    return float(np.arccos(c))

# Given a world point P_h_W, project it onto pixel at a certain camera pose, and calculate the squared pixel error relative to the image center
def center_cost(K, dist, img_w, img_h, T_WC, P_h_W):
    T_CW = invert_T(T_WC)
    P_c = (T_CW @ np.array([P_h_W[0], P_h_W[1], P_h_W[2], 1.0]))[:3]
    uv = project_point(K, dist, P_c)
    if uv is None:
        return OUT_PEN
    u, v = float(uv[0]), float(uv[1])
    if u < 0 or u >= img_w or v < 0 or v >= img_h:
        return OUT_PEN
    u0, v0 = img_w * 0.5, img_h * 0.5
    e = np.array([u - u0, v - v0])
    return float(e @ e)

def uv_from_world(K, dist, T_WC, P_W):
    """project world point P_W into image given T_WC"""
    T_CW = invert_T(T_WC)
    Pc = (T_CW @ np.array([P_W[0], P_W[1], P_W[2], 1.0], dtype=np.float64))[:3]
    uv = project_point(K, dist, Pc)
    return uv

def cross_reproj_err(K, dist, T_WC, P_W, uv_meas):
    uv_pred = uv_from_world(K, dist, T_WC, P_W)
    if (uv_pred is None) or (uv_meas is None):
        return None
    return float(np.linalg.norm(uv_pred - uv_meas))

def main():
    capL = open_camera(CAM_INDEX_L, 640, 480)
    capR = open_camera(CAM_INDEX_R, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)
    
    # connect Arduino and establish a return packet buffer
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    # lb.drain(sock)
    print("[INFO] Connected Arduino.")
    print("[INFO] Press 'q' to quit.")
    
    # 先等一点点，让 Arduino 有时间发 HELLO（如果它会发）
    time.sleep(0.05)

    # 在 1 秒内反复 poll，把启动时的所有行都打印出来
    t_end = time.time() + 1.0
    while time.time() < t_end:
        lines = lb.poll_lines(sock, max_reads=10)
        for ln in lines:
            print("[BOOT RX]", ln)
        if lines:
            break
        time.sleep(0.02)

    # 然后再 drain 一次，保证后续 request_angles 干净（可选）
    lb.drain(sock)

    for ln in lb.poll_lines(sock, max_reads=50):
        print("[BOOT RX]", ln)
    
    # read a frame and ensure the resolution
    fL0 = read_frame(capL)
    fR0 = read_frame(capR)
    if fL0 is None or fR0 is None:
        raise RuntimeError("Cannot read cameras")
    hL, wL = fL0.shape[:2]
    hR, wR = fR0.shape[:2]

    theta_star = np.deg2rad(THETA_STAR_DEG)

    # ===== Angle cache: update only once during the control cycle =====
    pan1 = tilt1 = pan2 = tilt2 = 0.0
    try:
        pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=1.2)
    except Exception as e:
        print(f"[WARN] Initial angles read failed: {e}")

    P_h_W_prev = None
    hold_center = False
    hold_until = 0.0
    t_prev = time.time()
    last_ctrl = 0.0

    while True:
        now = time.time()

        # 1) read frame + detect marker（do it every frame to ensure smooth visuals）+ calculate center error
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

        eL = None
        eR = None
        if uvL is not None:
            eL = float(np.linalg.norm(uvL - np.array([wL*0.5, hL*0.5])))
        if uvR is not None:
            eR = float(np.linalg.norm(uvR - np.array([wR*0.5, hR*0.5])))

        # 一个总体误差指标：取可见相机中“最小误差”或“平均误差”
        errs = [e for e in [eL, eR] if e is not None]
        e_center = min(errs) if errs else None   # 推荐 min：只要有一个相机已居中就先不乱动


        # 2) Using buffered angles to calculate current pose (the angle does not need to be refreshed every frame)
        panL, tiltL = (pan1, tilt1) if PTU_L == 1 else (pan2, tilt2)
        panR, tiltR = (pan1, tilt1) if PTU_R == 1 else (pan2, tilt2)

        USE_PIVOT = False  # 先关掉，等旋转稳定后再开 True

        T_WC_L = T_WC_from_servo(
               T_WC_L_REF, panL, tiltL,
               PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
               p_C=(pC_L if USE_PIVOT else None),
               P_W=(PW_L if USE_PIVOT else None),
               axis_pan="y", axis_tilt="x",
               order="pan_then_tilt",
               side="right",
        )

        T_WC_R = T_WC_from_servo(
            T_WC_R_REF, panR, tiltR,
            PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
            p_C=(pC_R if USE_PIVOT else None), 
            P_W=(PW_R if USE_PIVOT else None),
            axis_pan="y", axis_tilt="x",
            order="pan_then_tilt",
            side="right",
        )

        # 3) Find the human marker in both cameras (monocular or binocular)
        rvecL, tvecL, _ = find_marker_pose(cL, idL, HUMAN_MARKER_ID, K_L, D_L, HUMAN_MARKER_SIZE_M)
        rvecR, tvecR, _ = find_marker_pose(cR, idR, HUMAN_MARKER_ID, K_R, D_R, HUMAN_MARKER_SIZE_M)

        okL = (tvecL is not None)
        okR = (tvecR is not None)

        if okL:
            cv2.aruco.drawDetectedMarkers(fL, cL, idL)
            cv2.drawFrameAxes(fL, K_L, D_L, rvecL, tvecL, HUMAN_MARKER_SIZE_M * 0.5)
        if okR:
            cv2.aruco.drawDetectedMarkers(fR, cR, idR)
            cv2.drawFrameAxes(fR, K_R, D_R, rvecR, tvecR, HUMAN_MARKER_SIZE_M * 0.5)

        if (not okL) and (not okR):
            cv2.putText(fL, "Human marker not found (both)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            view = np.hstack([fL, fR])
            cv2.imshow("dual_mpc_world", view)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # 4) Transform and merge the points measured by available cameras into the world
        P_candidates = []
        if okL:
            P_h_C_L = tvecL.reshape(3,)
            P_h_W_L = (T_WC_L @ np.array([P_h_C_L[0], P_h_C_L[1], P_h_C_L[2], 1.0]))[:3]
            P_candidates.append(P_h_W_L)
        if okR:
            P_h_C_R = tvecR.reshape(3,)
            P_h_W_R = (T_WC_R @ np.array([P_h_C_R[0], P_h_C_R[1], P_h_C_R[2], 1.0]))[:3]
            P_candidates.append(P_h_W_R)
        
        if okL and okR and (uvL is not None) and (uvR is not None):
            # 左算的世界点投到右图 vs 右的真实uv
            err_LonR = cross_reproj_err(K_R, D_R, T_WC_R, P_h_W_L, uvR)
            # 右算的世界点投到左图 vs 左的真实uv
            err_RonL = cross_reproj_err(K_L, D_L, T_WC_L, P_h_W_R, uvL)

            if (err_LonR is not None) and (err_RonL is not None):
                print(f"[XPROJ] L->R err={err_LonR:.1f}px, R->L err={err_RonL:.1f}px")

        # ---- after you computed P_h_W_L / P_h_W_R (if okL/okR) ----
        # eL/eR: pixel center error (smaller -> more reliable)
        u0L, v0L = wL*0.5, hL*0.5
        u0R, v0R = wR*0.5, hR*0.5

        eL = float(np.linalg.norm(uvL - np.array([u0L, v0L]))) if (uvL is not None) else 1e9
        eR = float(np.linalg.norm(uvR - np.array([u0R, v0R]))) if (uvR is not None) else 1e9

        # reliability weights
        wL_rel = 1.0 / (1e-3 + eL) if okL else 0.0
        wR_rel = 1.0 / (1e-3 + eR) if okR else 0.0

        D_FUSE = 0.06   # 6cm: fuse if within this
        D_HARD = 0.15   # 15cm: definitely do NOT fuse

        if okL and okR:
            dLR = float(np.linalg.norm(P_h_W_L - P_h_W_R))
            print("||P_L - P_R|| = ", dLR)

            if dLR <= D_FUSE and (wL_rel + wR_rel) > 0:
                # weighted fusion
                P_h_W_meas = (wL_rel * P_h_W_L + wR_rel * P_h_W_R) / (wL_rel + wR_rel)
                src = "FUSED"
            else:
                # master selection (more reliable one)
                if wL_rel >= wR_rel:
                    P_h_W_meas = P_h_W_L
                    src = "LEFT_MASTER"
                else:
                    P_h_W_meas = P_h_W_R
                    src = "RIGHT_MASTER"
        else:
            P_h_W_meas = P_h_W_L if okL else P_h_W_R
            src = "SINGLE"

        # low-pass filter on world target (IMPORTANT)
        ALPHA = 0.90
        if P_h_W_prev is None:
            P_h_W_filt = P_h_W_meas.copy()
        else:
            # keep a persistent state outside loop: P_h_W_filt_state
            if 'P_h_W_filt_state' not in globals():
                P_h_W_filt_state = P_h_W_meas.copy()
            P_h_W_filt_state = ALPHA * P_h_W_filt_state + (1.0 - ALPHA) * P_h_W_meas
            P_h_W_filt = P_h_W_filt_state.copy()

        # use filtered point for velocity + prediction
        P_h_W = P_h_W_filt

        P_h_W = np.mean(np.stack(P_candidates, axis=0), axis=0)   # sum/2, simply merge by average

        # velocity estimation + one-step prediction
        dt = max(1e-3, now - t_prev)
        V = np.zeros(3) if P_h_W_prev is None else (P_h_W - P_h_W_prev) / dt
        P_h_W_pred = P_h_W + V * CONTROL_PERIOD

        # 5) Each control cycle: read the angle once, search once and send command once
        if now - last_ctrl >= CONTROL_PERIOD:
            last_ctrl = now

            # only read angles during the control cycle
            try:
                pan1, tilt1, pan2, tilt2 = request_angles(sock, lb, timeout_s=0.3)
            except Exception as e:
                # continue to use former angles
                cv2.putText(fL, f"[WARN] angles read fail: {e}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            panL, tiltL = (pan1, tilt1) if PTU_L == 1 else (pan2, tilt2)
            panR, tiltR = (pan1, tilt1) if PTU_R == 1 else (pan2, tilt2)
            
            # --- update hold logic ---
            # 估一个速度（你已经算了 V）
            speed = float(np.linalg.norm(V))

            if e_center is not None:
                # 退出锁定：误差变大
                if hold_center and (e_center > CENTER_EXIT_PX):
                    hold_center = False
                # 进入锁定：误差足够小 + 目标速度足够小
                if (not hold_center) and (e_center < CENTER_ENTER_PX) and (speed < VEL_ENTER_MPS):
                    hold_center = True
                    hold_until = now + HOLD_MIN_S

            # 锁定期内强制保持
            if hold_center and (now < hold_until):
                dpanL = dtiltL = dpanR = dtiltR = 0.0
                # 直接发 0（或者干脆不发命令更好）
                # send_pan_tilt_delta(sock, lb, PTU_L, 0.0, 0.0)
                # send_pan_tilt_delta(sock, lb, PTU_R, 0.0, 0.0)
                # 这里推荐：不发命令，只显示状态
                cv2.putText(fL, f"[HOLD] e={e_center:.1f}px v={speed:.2f}m/s", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                # 跳过 MPC 搜索和发送
                view = np.hstack([fL, fR])
                cv2.imshow("dual_mpc_world", view)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            bestJ = 1e18
            best = (0.0, 0.0, 0.0, 0.0)

            for aL in CAND:
                for bL in CAND:
                    for aR in CAND:
                        for bR in CAND:
                            dpanL = aL * MAX_STEP_DEG
                            dtiltL = bL * MAX_STEP_DEG
                            dpanR = aR * MAX_STEP_DEG
                            dtiltR = bR * MAX_STEP_DEG

                            TnL = T_WC_from_servo(
                                T_WC_L_REF, panL + dpanL, tiltL + dtiltL,
                                PAN_SIGN_L, TILT_SIGN_L, PAN_REF_L, TILT_REF_L,
                                p_C=(pC_L if USE_PIVOT else None), 
                                P_W=(PW_L if USE_PIVOT else None),
                                axis_pan="y", axis_tilt="x",
                                order="pan_then_tilt",
                                side="right",
                            )

                            TnR = T_WC_from_servo(
                                T_WC_R_REF, panR + dpanR, tiltR + dtiltR,
                                PAN_SIGN_R, TILT_SIGN_R, PAN_REF_R, TILT_REF_R,
                                p_C=(pC_R if USE_PIVOT else None), 
                                P_W=(PW_R if USE_PIVOT else None),
                                axis_pan="y", axis_tilt="x",
                                order="pan_then_tilt",
                                side="right",
                            )

                            # center cost
                            Jc = 0.0
                            if src == "FUSED":
                                if okL: Jc += center_cost(K_L, D_L, wL, hL, TnL, P_h_W_pred)
                                if okR: Jc += center_cost(K_R, D_R, wR, hR, TnR, P_h_W_pred)
                            elif src == "LEFT_MASTER":
                                if okL: Jc += center_cost(K_L, D_L, wL, hL, TnL, P_h_W_pred)
                                # optional: tiny follower weight
                                # if okR: Jc += 0.1 * center_cost(...)
                            elif src == "RIGHT_MASTER":
                                if okR: Jc += center_cost(K_R, D_R, wR, hR, TnR, P_h_W_pred)
                            else: # SINGLE
                                if okL: Jc += center_cost(K_L, D_L, wL, hL, TnL, P_h_W_pred)
                                if okR: Jc += center_cost(K_R, D_R, wR, hR, TnR, P_h_W_pred)
 
                            # baseline cost
                            Jb = 0.0
                            if okL and okR:
                                PcL = TnL[:3, 3]
                                PcR = TnR[:3, 3]
                                vL = P_h_W_pred - PcL
                                vR = P_h_W_pred - PcR
                                theta = angle_between(vL, vR)
                                Jb = (theta - theta_star) ** 2

                            # distance cost
                            PcL = TnL[:3, 3]
                            PcR = TnR[:3, 3]
                            vL = P_h_W_pred - PcL
                            vR = P_h_W_pred - PcR
                            Jd = (np.linalg.norm(vL) - D_STAR) ** 2 + (np.linalg.norm(vR) - D_STAR) ** 2

                            Js = dpanL*dpanL + dtiltL*dtiltL + dpanR*dpanR + dtiltR*dtiltR

                            J = W_CENTER*Jc + W_BASELINE*Jb + W_DIST*Jd + W_SMOOTH*Js

                            if J < bestJ:
                                bestJ = J
                                best = (dpanL, dtiltL, dpanR, dtiltR)

            dpanL, dtiltL, dpanR, dtiltR = best

            # Send two commands, just send them, don't read the return packets in the "send" function
            if EXPERIMENT_MODE == 1:
                send_pan_tilt_delta(sock, lb, PTU_L, 0.0, 0.0)
                send_pan_tilt_delta(sock, lb, PTU_R, 0.0, 0.0)
            elif EXPERIMENT_MODE == 2:
                send_pan_tilt_delta(sock, lb, PTU_L, dpanL, dtiltL)
                send_pan_tilt_delta(sock, lb, PTU_R, 0.0, 0.0)
            elif EXPERIMENT_MODE == 3:
                send_pan_tilt_delta(sock, lb, PTU_L, 0.0, 0.0)
                send_pan_tilt_delta(sock, lb, PTU_R, dpanR, dtiltR)
            else:
                send_pan_tilt_delta(sock, lb, PTU_L, dpanL, dtiltL)
                send_pan_tilt_delta(sock, lb, PTU_R, dpanR, dtiltR)


            # Optional: Eat a small amount at a time and repackage it to avoid piling up and contaminating the next batch.
            lb.poll_lines(sock, max_reads=2)

            txt = f"L({panL:.1f},{tiltL:.1f})->({dpanL:+.2f},{dtiltL:+.2f})  R({panR:.1f},{tiltR:.1f})->({dpanR:+.2f},{dtiltR:+.2f})  J={bestJ:.1f}"
            cv2.putText(fL, txt, (10, hL - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 2)

        # 6) update trajectory cache
        P_h_W_prev = P_h_W
        t_prev = now

        view = np.hstack([fL, fR])
        cv2.imshow("dual_mpc_world", view)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    sock.close()
    capL.release()
    capR.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
