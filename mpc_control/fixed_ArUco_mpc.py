import cv2
import numpy as np
import socket
import time
import logging

# =========================
# 配置区
# =========================

MODE = "single"        # "calib_left" / "calib_right" / "single" / "dual"

# --- Arduino / PTU ---
ARDUINO_IP   = "192.168.137.143"   # 改成你现在 Arduino 的 IP
ARDUINO_PORT = 5000
PTU_RIGHT_ID  = 1                  # 右 PTU 的 ID
PTU_LEFT_ID = 2                  # 左 PTU 的 ID

# --- 摄像头索引 ---
CAM_RIGHT_INDEX = 1
CAM_LEFT_INDEX  = 2

# --- 标定文件路径 ---
INTR_LEFT_FILE   = "left_intrinsics.npz"     # 里边需要有 K, dist
INTR_RIGHT_FILE  = "right_intrinsics.npz"
WORLD_LEFT_FILE  = "left_world_ref.npz"      # 世界系标定结果
WORLD_RIGHT_FILE = "right_world_ref.npz"

# --- ArUco 世界系配置 ---
MARKER_SIZE = 0.075   # m，桌面那张“世界系” ArUco 的边长

# --- MPC 配置 ---
DELTA_PAN_DEG  = 2.0
DELTA_TILT_DEG = 2.0
LAMBDA_U       = 0.1    # 控制增量的正则
CONTROL_PERIOD = 0.3    # s，每步控制周期

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)

# =========================
# 变换矩阵工具
# =========================

def T_translate(tx, ty, tz):
    T = np.eye(4)
    T[0, 3] = tx
    T[1, 3] = ty
    T[2, 3] = tz
    return T

def T_rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[1,1], T[1,2] = c, -s
    T[2,1], T[2,2] = s, c
    return T

def T_rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[0,0], T[0,1] = c, -s
    T[1,0], T[1,1] = s, c
    return T

# =========================
# Arduino TCP 工具
# =========================

def connect_to_arduino(ip, port):
    logging.info(f"Connecting to Arduino at {ip}:{port} ...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((ip, port))
    logging.info("Connected.")
    return s

def send_command(sock, cmd):
    msg = cmd + "\r"
    sock.sendall(msg.encode())
    data = sock.recv(1024).decode().strip()
    return data

def request_angles(sock):
    """
    期望 Arduino 返回: pan1;tilt1;pan2;tilt2
    """
    reply = send_command(sock, "send angles")
    parts = reply.split(";")
    if len(parts) != 4:
        raise RuntimeError(f"Unexpected angles reply: {reply}")
    return tuple(map(float, parts))

def send_pan_tilt_delta(sock, ptu_id, d_pan_deg, d_tilt_deg):
    cmd = f"1;{ptu_id};{d_pan_deg:.2f};{d_tilt_deg:.2f}"
    reply = send_command(sock, cmd)
    logging.debug(f"send_pan_tilt_delta: cmd={cmd}, reply={reply}")
    return reply

# =========================
# ArUco 检测 & 世界系标定
# =========================

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

def detect_aruco_corners(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None, None
    return corners[0][0], ids[0][0]   # 取第一个 marker

def solve_T_WC_from_corners(corners, K, dist, marker_size):
    """
    corners: (4,2) 图像点，顺序与 ArUco 保持一致
    K: 3x3 内参
    dist: 畸变 (这里仅用在 solvePnP)
    返回: T_WC_ref (4x4)，世界->相机
    """
    # 世界系设在 ArUco 中心，边长 marker_size
    half = marker_size / 2.0
    # 对应顺序：(-x,+y), (+x,+y), (+x,-y), (-x,-y)
    objp = np.array([
        [-half,  half, 0.0],
        [ half,  half, 0.0],
        [ half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)
    imgp = corners.astype(np.float32)

    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist)
    if not ok:
        raise RuntimeError("solvePnP failed.")
    R, _ = cv2.Rodrigues(rvec)
    T_WC = np.eye(4, dtype=float)
    T_WC[:3, :3] = R
    T_WC[:3, 3]  = tvec.reshape(3)
    return T_WC

def calibrate_world_ref(camera_index, intr_file, world_out_file,
                        sock, ptu_id):
    """
    步骤：
    1. 读取当前 PTU 的 pan_ref, tilt_ref 作为参考角度
    2. 打开相机，检测桌面 ArUco
    3. 按 'c' 抓一帧做 solvePnP, 得到 T_WC_ref
    4. 保存 {T_WC_ref, pan_ref_deg, tilt_ref_deg}
    """
    # 1. 读当前 PTU 角度，作为参考
    pan1, tilt1, pan2, tilt2 = request_angles(sock)
    if ptu_id == PTU_LEFT_ID:
        pan_ref, tilt_ref = pan1, tilt1
    else:
        pan_ref, tilt_ref = pan2, tilt2
    logging.info(f"Reference angles for PTU {ptu_id}: pan={pan_ref}, tilt={tilt_ref}")

    # 2. 打开相机 & 内参
    data = np.load(intr_file)
    K = data["K"]
    dist = data.get("dist", np.zeros(5))

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    logging.info("Show live view. Put world ArUco in view. Press 'c' to capture, 'q' to quit.")

    T_WC_ref = None

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        corners, _ = detect_aruco_corners(frame)
        if corners is not None:
            # 画框
            cv2.polylines(frame, [corners.astype(int)], True, (0,255,0), 2)

        cv2.imshow("world_calib", frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c') and corners is not None:
            T_WC_ref = solve_T_WC_from_corners(corners, K, dist, MARKER_SIZE)
            logging.info("Got T_WC_ref:\n%s", T_WC_ref)
            np.savez(world_out_file,
                     T_WC_ref=T_WC_ref,
                     pan_ref_deg=float(pan_ref),
                     tilt_ref_deg=float(tilt_ref))
            logging.info(f"Saved world ref to {world_out_file}")
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# 简化 kinematic 模型
# =========================

def make_cam_model_from_file(world_ref_file):
    data = np.load(world_ref_file)
    T_WC_ref = data["T_WC_ref"]
    pan_ref  = float(data["pan_ref_deg"])
    tilt_ref = float(data["tilt_ref_deg"])

    def T_WC(servo_pan_deg, servo_tilt_deg):
        """
        简化模型：
        - 在参考姿态下，相机局部坐标轴记为 C_ref
        - pan = 绕 C_ref 的 z 轴旋转
        - tilt = 在 pan 之后绕 C_ref 的 x 轴旋转
        """
        d_pan  = np.deg2rad(servo_pan_deg  - pan_ref)
        d_tilt = np.deg2rad(servo_tilt_deg - tilt_ref)
        R_pan  = T_rot_z(d_pan)
        R_tilt = T_rot_x(d_tilt)
        T_rel  = R_pan @ R_tilt   # C_ref -> C_current
        return T_WC_ref @ T_rel   # W -> C_current

    return T_WC

# =========================
# 世界点投影到像素
# =========================

def project_point_W_to_uv(T_WC, p_W_h, K):
    """
    p_W_h: 4x1 齐次坐标 [X,Y,Z,1]^T
    返回: (u,v) 或 None （如果点在相机后面）
    """
    p_C = T_WC @ p_W_h   # 4x1
    x, y, z, _ = p_C.flatten()
    if z <= 0:
        return None
    u = K[0,0]*x/z + K[0,2]
    v = K[1,1]*y/z + K[1,2]
    return np.array([u, v], dtype=float)

# =========================
# 单相机简化 MPC
# =========================

def run_single_cam_demo():
    # --- 连接 Arduino & 读初始角度 ---
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    pan1, tilt1, pan2, tilt2 = request_angles(sock)
    servo_pan = pan2
    servo_tilt = tilt2
    logging.info(f"Initial PTU1 angles: pan={servo_pan}, tilt={servo_tilt}")

    # --- 摄像头 & 内参 & 世界模型 ---
    cap = cv2.VideoCapture(CAM_LEFT_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAM_LEFT_INDEX}")

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot grab frame from left camera.")
    h, w = frame.shape[:2]
    u_c, v_c = w/2.0, h/2.0
    logging.info(f"Left frame size = {w}x{h}, center=({u_c:.1f},{v_c:.1f})")

    intr = np.load(INTR_LEFT_FILE)
    K = intr["K"]
    # dist = intr.get("dist", np.zeros(5))  # 预测时先忽略畸变

    T_WC_func = make_cam_model_from_file(WORLD_LEFT_FILE)

    # 世界目标点：就用世界原点（ArUco 中心）
    p_W = np.array([0.0, 0.0, 0.0, 1.0])

    last_time = time.time()
    logging.info("=== Single-camera simplified MPC started. Press 'q' to quit. ===")

    while True:
        now = time.time()
        if now - last_time < CONTROL_PERIOD:
            # 仅刷新画面
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imshow("single_mpc_view", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        last_time = now

        ret, frame = cap.read()
        if not ret:
            logging.warning("Cannot grab frame.")
            continue

        # 当前预测（为了显示）
        T_WC_cur = T_WC_func(servo_pan, servo_tilt)
        uv_pred  = project_point_W_to_uv(T_WC_cur, p_W, K)
        if uv_pred is not None:
            cv2.circle(frame, (int(uv_pred[0]), int(uv_pred[1])),
                       5, (0,255,0), -1)

        # 图像中心
        cv2.circle(frame, (int(u_c), int(v_c)), 5, (0,0,255), -1)

        # --- MPC: 枚举 Δpan, Δtilt ∈ {-Δ,0,+Δ} ---
        cand = [-DELTA_PAN_DEG, 0.0, DELTA_PAN_DEG]
        best_J = None
        best_dp, best_dt = 0.0, 0.0

        for dp in cand:
            for dt in cand:
                pan_new  = servo_pan  + dp
                tilt_new = servo_tilt + dt

                T_WC_new = T_WC_func(pan_new, tilt_new)
                uv_new   = project_point_W_to_uv(T_WC_new, p_W, K)
                if uv_new is None:
                    J = 1e9
                else:
                    e = uv_new - np.array([u_c, v_c])
                    J_track = e @ e
                    J_u = LAMBDA_U * (dp*dp + dt*dt)
                    J = J_track + J_u
                if (best_J is None) or (J < best_J):
                    best_J = J
                    best_dp, best_dt = dp, dt

        logging.info(f"pan={servo_pan:.2f}, tilt={servo_tilt:.2f}, "
                     f"cmd Δpan={best_dp:.2f}, Δtilt={best_dt:.2f}, J={best_J:.1f}")

        # 发送命令 & 更新本地状态
        send_pan_tilt_delta(sock, PTU_LEFT_ID, best_dp, best_dt)
        servo_pan  += best_dp
        servo_tilt += best_dt

        # 画指令信息
        cv2.putText(frame,
                    f"pan={servo_pan:.1f}, tilt={servo_tilt:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,255,255), 2)
        cv2.putText(frame,
                    f"dpan={best_dp:.1f}, dtilt={best_dt:.1f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,255,0), 2)

        cv2.imshow("single_mpc_view", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    sock.close()
    cap.release()
    cv2.destroyAllWindows()
    logging.info("Single-camera MPC demo finished.")

# =========================
# 双相机协同 MPC demo
# =========================

def run_dual_cam_demo():
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    pan1, tilt1, pan2, tilt2 = request_angles(sock)
    servo1_pan, servo1_tilt = pan1, tilt1
    servo2_pan, servo2_tilt = pan2, tilt2
    logging.info(f"Initial: PTU1 pan={servo1_pan}, tilt={servo1_tilt}; "
                 f"PTU2 pan={servo2_pan}, tilt={servo2_tilt}")

    capL = cv2.VideoCapture(CAM_LEFT_INDEX, cv2.CAP_DSHOW)
    capR = cv2.VideoCapture(CAM_RIGHT_INDEX, cv2.CAP_DSHOW)
    if not capL.isOpened() or not capR.isOpened():
        raise RuntimeError("Cannot open both cameras.")

    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not (retL and retR):
        raise RuntimeError("Cannot grab initial frames.")
    hL, wL = frameL.shape[:2]
    hR, wR = frameR.shape[:2]
    u_cL, v_cL = wL/2.0, hL/2.0
    u_cR, v_cR = wR/2.0, hR/2.0
    logging.info(f"Left size={wL}x{hL}, Right size={wR}x{hR}")

    intrL = np.load(INTR_LEFT_FILE)
    intrR = np.load(INTR_RIGHT_FILE)
    K_L = intrL["K"]
    K_R = intrR["K"]

    T_WC1 = make_cam_model_from_file(WORLD_LEFT_FILE)
    T_WC2 = make_cam_model_from_file(WORLD_RIGHT_FILE)

    p_W = np.array([0.0, 0.0, 0.0, 1.0])  # 世界原点

    last_time = time.time()
    logging.info("=== Dual-camera cooperative MPC started. Press 'q' to quit. ===")

    while True:
        now = time.time()
        if now - last_time < CONTROL_PERIOD:
            # 刷新显示
            retL, frameL = capL.read()
            retR, frameR = capR.read()
            if not (retL and retR):
                continue
            both = np.hstack([frameL, frameR])
            cv2.imshow("dual_view", both)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        last_time = now

        retL, frameL = capL.read()
        retR, frameR = capR.read()
        if not (retL and retR):
            logging.warning("Cannot grab frames.")
            continue

        # 当前预测点仅用于显示
        T1_cur = T_WC1(servo1_pan, servo1_tilt)
        T2_cur = T_WC2(servo2_pan, servo2_tilt)
        uv1 = project_point_W_to_uv(T1_cur, p_W, K_L)
        uv2 = project_point_W_to_uv(T2_cur, p_W, K_R)

        if uv1 is not None:
            cv2.circle(frameL, (int(uv1[0]), int(uv1[1])), 5, (0,255,0), -1)
        if uv2 is not None:
            cv2.circle(frameR, (int(uv2[0]), int(uv2[1])), 5, (0,255,0), -1)
        cv2.circle(frameL, (int(u_cL), int(v_cL)), 5, (0,0,255), -1)
        cv2.circle(frameR, (int(u_cR), int(v_cR)), 5, (0,0,255), -1)

        # --- 枚举两个 PTU 的 Δpan, Δtilt ---
        cand = [-DELTA_PAN_DEG, 0.0, DELTA_PAN_DEG]

        best_J = None
        best_dp1 = best_dt1 = 0.0
        best_dp2 = best_dt2 = 0.0

        for dp1 in cand:
            for dt1 in cand:
                pan1_new  = servo1_pan  + dp1
                tilt1_new = servo1_tilt + dt1
                T1_new    = T_WC1(pan1_new, tilt1_new)
                uv1_new   = project_point_W_to_uv(T1_new, p_W, K_L)
                if uv1_new is None:
                    continue
                e1 = uv1_new - np.array([u_cL, v_cL])

                for dp2 in cand:
                    for dt2 in cand:
                        pan2_new  = servo2_pan  + dp2
                        tilt2_new = servo2_tilt + dt2
                        T2_new    = T_WC2(pan2_new, tilt2_new)
                        uv2_new   = project_point_W_to_uv(T2_new, p_W, K_R)
                        if uv2_new is None:
                            continue
                        e2 = uv2_new - np.array([u_cR, v_cR])

                        J_track = e1 @ e1 + e2 @ e2
                        J_u = LAMBDA_U * (dp1*dp1 + dt1*dt1 + dp2*dp2 + dt2*dt2)
                        J = J_track + J_u

                        if (best_J is None) or (J < best_J):
                            best_J = J
                            best_dp1, best_dt1 = dp1, dt1
                            best_dp2, best_dt2 = dp2, dt2

        logging.info(
            f"[Dual] PTU1 pan={servo1_pan:.1f}, tilt={servo1_tilt:.1f}, "
            f"cmd Δ=({best_dp1:.1f},{best_dt1:.1f}); "
            f"PTU2 pan={servo2_pan:.1f}, tilt={servo2_tilt:.1f}, "
            f"cmd Δ=({best_dp2:.1f},{best_dt2:.1f}); J={best_J:.1f}"
        )

        send_pan_tilt_delta(sock, PTU_LEFT_ID,  best_dp1, best_dt1)
        send_pan_tilt_delta(sock, PTU_RIGHT_ID, best_dp2, best_dt2)
        servo1_pan  += best_dp1
        servo1_tilt += best_dt1
        servo2_pan  += best_dp2
        servo2_tilt += best_dt2

        # 显示
        cv2.putText(frameL,
                    f"P1: pan={servo1_pan:.1f}, tilt={servo1_tilt:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,255,255), 2)
        cv2.putText(frameR,
                    f"P2: pan={servo2_pan:.1f}, tilt={servo2_tilt:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,255,255), 2)

        both = np.hstack([frameL, frameR])
        cv2.imshow("dual_view", both)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    sock.close()
    capL.release()
    capR.release()
    cv2.destroyAllWindows()
    logging.info("Dual-camera MPC demo finished.")

# =========================
# main
# =========================

def main():
    if MODE == "calib_left":
        sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
        calibrate_world_ref(CAM_LEFT_INDEX, INTR_LEFT_FILE,
                            WORLD_LEFT_FILE, sock, PTU_LEFT_ID)
        sock.close()
    elif MODE == "calib_right":
        sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
        calibrate_world_ref(CAM_RIGHT_INDEX, INTR_RIGHT_FILE,
                            WORLD_RIGHT_FILE, sock, PTU_RIGHT_ID)
        sock.close()
    elif MODE == "single":
        run_single_cam_demo()
    elif MODE == "dual":
        run_dual_cam_demo()
    else:
        logging.error(f"Unknown MODE={MODE}")

if __name__ == "__main__":
    main()
