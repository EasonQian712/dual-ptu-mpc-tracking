import cv2
import numpy as np
import socket
import time
import logging

# ==========================
# 配置区域
# ==========================

# Arduino TCP 配置
ARDUINO_IP = "192.168.137.181"   
ARDUINO_PORT = 5000

# 选择哪一个 PTU：1 = 黑色系统，2 = 红色系统
PTU_ID = 2

# 摄像头索引
CAM_INDEX = 2

# ArUco 字典
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

# 校准用的小旋转（度）
DELTA_PAN_TEST  = 3.0
DELTA_TILT_TEST = 3.0

# 控制约束（最大每步指令，度）
MAX_CMD_DEG = 2.0

# 正则化权重 λ
LAMBDA_REG = 0.1

# 图像中心容差：如果误差很小，就不动
PIXEL_TOL = 3.0

# 控制频率（秒）
CONTROL_PERIOD = 0.35


# ==========================
# 日志系统简单配置
# ==========================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ==========================
# Arduino TCP 工具函数
# ==========================

def connect_to_arduino(ip, port):
    logging.info(f"Connecting to Arduino at {ip}:{port} ...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((ip, port))
    logging.info("Connected.")
    return s

def send_command(sock, cmd):
    """
    发送一条命令, Arduino 端用 readStringUntil('\\r')，所以结尾要加 '\\r'
    返回去掉换行的回复字符串
    """
    msg = cmd + "\r"
    sock.sendall(msg.encode())
    data = sock.recv(1024).decode().strip()
    return data

def request_angles(sock):
    """
    向 Arduino 请求当前四个舵机角度："send angles"
    返回 pan1, tilt1, pan2, tilt2 (float)
    """
    reply = send_command(sock, "send angles")
    # 期望格式: "pan1;tilt1;pan2;tilt2"
    parts = reply.split(";")
    if len(parts) != 4:
        raise RuntimeError(f"Unexpected angles reply: {reply}")
    pan1, tilt1, pan2, tilt2 = map(float, parts)
    return pan1, tilt1, pan2, tilt2

def send_pan_tilt_delta(sock, ptu_id, d_pan_deg, d_tilt_deg):
    """
    发送增量命令给某个 PTU:
    Arduino 解析格式是: value1;value2;value3;value4
    - value1 = 1 表示 PTU
    - value2 = 1/2 表示哪一个 PTU
    - value3 = delta_pan(度)
    - value4 = delta_tilt(度)
    """
    cmd = f"1;{ptu_id};{d_pan_deg:.2f};{d_tilt_deg:.2f}"
    reply = send_command(sock, cmd)
    logging.debug(f"send_pan_tilt_delta: cmd={cmd}, reply={reply}")
    return reply


# ==========================
# 视觉检测工具函数
# ==========================

def detect_marker_center(frame):
    """
    返回 (u, v) 或 None
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    # 这里简单取第一个marker
    c = corners[0][0]  # shape (4,2)
    u = c[:, 0].mean()
    v = c[:, 1].mean()
    return (u, v)

def wait_for_marker_center(cap, max_tries=200):
    """
    持续读帧直到检测到 ArUco, 返回 frame, (u,v)
    """
    for _ in range(max_tries):
        ret, frame = cap.read()
        if not ret:
            continue
        center = detect_marker_center(frame)
        if center is not None:
            return frame, center
        cv2.imshow("calib_view", frame)
        cv2.waitKey(1)
    raise RuntimeError("Marker not found within max_tries during wait_for_marker_center")


# ==========================
# Jacobian 标定：J (pixel/deg)
# ==========================

def calibrate_jacobian(cap, sock, ptu_id, u_c, v_c):
    """
    自动在线标定 2x2 Jacobian:
    e_{k+1} ≈ e_k + J * [Δpan; Δtilt]

    当前策略：
    - 用户确认后再锁定 e0;
    - 标定 pan 列 + tilt 列，并打印日志；
    - 如果 pan 列几乎为 0, 则在日志里标记: pan 列不可用，后续控制退回 P 控制。
    """
    logging.info("=== 开始 Jacobian 标定，请把 ArUco 放在视野中间附近 ===")
    logging.info("调整好位置后：按 'c' 开始标定，按 'q' 取消。")

    # ---------- 0. 等用户按键确认，再锁定 e0 ----------
    center = None
    e0 = None
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        center = detect_marker_center(frame)
        if center is not None:
            u0, v0 = center
            e0 = np.array([u0 - u_c, v0 - v_c], dtype=float)
            # 可视化当前误差
            cv2.circle(frame, (int(u0), int(v0)), 5, (0, 255, 0), -1)
            cv2.circle(frame, (int(u_c), int(v_c)), 5, (0, 0, 255), -1)
            cv2.line(frame, (int(u0), int(v0)), (int(u_c), int(v_c)), (255, 0, 0), 1)
            cv2.putText(frame, f"e0=({e0[0]:.1f},{e0[1]:.1f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, "Press 'c' to start calib", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        else:
            cv2.putText(frame, "No marker, adjust and wait...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        cv2.imshow("calib_view", frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('c') and center is not None:
            break
        if key == ord('q'):
            raise RuntimeError("用户取消 Jacobian 标定")

    logging.info(f"锁定初始像素误差 e0 = {e0}")

    # ---------- 1. 标定 pan 对像素的影响（J 的第一列） ----------
    logging.info("标定 pan 方向灵敏度...")
    send_pan_tilt_delta(sock, ptu_id, DELTA_PAN_TEST, 0.0)
    time.sleep(0.4)  # 给舵机一点时间

    _, (u1, v1) = wait_for_marker_center(cap)
    e1 = np.array([u1 - u_c, v1 - v_c], dtype=float)
    de_pan = e1 - e0
    col_pan = de_pan / DELTA_PAN_TEST  # pixel/deg

    logging.info(f"Δe_pan = {de_pan}, J_col_pan = {col_pan}")

    # 把云台转回去
    send_pan_tilt_delta(sock, ptu_id, -DELTA_PAN_TEST, 0.0)
    time.sleep(0.4)

    # 重新确认回到 e0 附近（其实不必完全一样）
    _, (u0b, v0b) = wait_for_marker_center(cap)
    e0b = np.array([u0b - u_c, v0b - v_c], dtype=float)
    logging.info(f"回到 e0b = {e0b}")

    # ---------- 2. 标定 tilt 对像素的影响（J 的第二列） ----------
    logging.info("标定 tilt 方向灵敏度...")
    send_pan_tilt_delta(sock, ptu_id, 0.0, DELTA_TILT_TEST)
    time.sleep(0.4)

    _, (u2, v2) = wait_for_marker_center(cap)
    e2 = np.array([u2 - u_c, v2 - v_c], dtype=float)
    de_tilt = e2 - e0b
    col_tilt = de_tilt / DELTA_TILT_TEST  # pixel/deg

    logging.info(f"Δe_tilt = {de_tilt}, J_col_tilt = {col_tilt}")

    # 再转回去
    send_pan_tilt_delta(sock, ptu_id, 0.0, -DELTA_TILT_TEST)
    time.sleep(0.4)

    # ---------- 3. 构造 J，并标记 pan 列是否可用 ----------
    J = np.column_stack([col_pan, col_tilt])  # shape (2,2)

    # pan 列过小 -> 视为不可用
    if np.linalg.norm(col_pan) < 1e-2:
        logging.warning("pan 方向灵敏度几乎为 0, 可能是接近机械限位或控制不到该轴。")
        logging.warning("后续控制中将对 pan 使用 P 控制，不依赖 J 的第一列。")
    else:
        logging.info("pan 列看起来是有效的，可以用于 MPC.")

    logging.info(f"标定完成的 J (pixel/deg):\n{J}")
    return J


# ==========================
# 一步 MPC 求最优 Δpan, Δtilt
# ==========================

def compute_optimal_delta(J, e, lambda_reg, max_cmd_deg):
    """
    解 argmin_{Δθ} || e + J Δθ ||^2 + λ ||Δθ||^2
    Δθ = [Δpan; Δtilt] (deg)
    """
    # J: 2x2, e: 2x1
    JTJ = J.T @ J
    A = JTJ + lambda_reg * np.eye(2)
    b = J.T @ e
    # Δθ* = -(A^{-1} b)
    try:
        delta = -np.linalg.solve(A, b)  # shape (2,)
    except np.linalg.LinAlgError:
        logging.warning("矩阵奇异，使用伪逆")
        delta = -np.linalg.pinv(A) @ b

    # 限幅
    delta = np.clip(delta, -max_cmd_deg, max_cmd_deg)
    d_pan, d_tilt = float(delta[0]), float(delta[1])
    return d_pan, d_tilt


# ==========================
# 主循环
# ==========================

def main():
    # 1. 打开摄像头
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAM_INDEX}")

    # 先读取一帧，确定图像中心
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read frame from camera")
    h, w = frame.shape[:2]
    u_c, v_c = w / 2.0, h / 2.0
    logging.info(f"Frame size = {w}x{h}, 图像中心 = ({u_c:.1f}, {v_c:.1f})")

    # 2. 连接 Arduino
    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)

    # 3. 标定 Jacobian
    J = calibrate_jacobian(cap, sock, PTU_ID, u_c, v_c)

    logging.info("=== 进入 MPC 控制循环：按 q 退出 ===")

    last_time = time.time()

    while True:
        # 控制频率控制
        now = time.time()
        if now - last_time < CONTROL_PERIOD:
            # 仍然可以读帧显示，但暂不发控制
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imshow("pixel_mpc_view", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        last_time = now

        # 4. 读一帧，检测 ArUco 中心
        ret, frame = cap.read()
        if not ret:
            logging.warning("Cannot read frame, skip")
            continue

        center = detect_marker_center(frame)
        if center is None:
            logging.warning("Marker not found, skip control step")
            cv2.imshow("pixel_mpc_view", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        u, v = center
        e = np.array([u - u_c, v - v_c], dtype=float)

        # 画图辅助可视化
        cv2.circle(frame, (int(u), int(v)), 5, (0, 255, 0), -1)
        cv2.circle(frame, (int(u_c), int(v_c)), 5, (0, 0, 255), -1)
        cv2.line(frame, (int(u), int(v)), (int(u_c), int(v_c)), (255, 0, 0), 1)
        cv2.putText(frame, f"e=({e[0]:.1f},{e[1]:.1f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # 5. 如果已经很接近中心，就不动
        if np.linalg.norm(e) < PIXEL_TOL:
            logging.info(f"误差 {e} 在容差内，不发送控制")
            cv2.imshow("pixel_mpc_view", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # 6. 计算 pan / tilt 控制量
        # --- pan：优先用 J，如果 J 的 pan 列退化则用 P 控制 ---
        col_pan = J[:, 0]
        if np.linalg.norm(col_pan) < 1e-2:
            # J 的 pan 列不可信，用简单 P 控制水平误差
            ex = e[0]
            K_PAN = -0.03  # 每 1 像素误差 -> 0.03 度，符号后面可以按效果调
            d_pan = K_PAN * ex
            d_pan = float(np.clip(d_pan, -MAX_CMD_DEG, MAX_CMD_DEG))
            pan_mode = "P"
        else:
            # J 的 pan 列有效，用一步 MPC 计算
            d_pan, _ = compute_optimal_delta(J, e, LAMBDA_REG, MAX_CMD_DEG)
            pan_mode = "MPC"

        # --- tilt：先直接用 P 控制，让你确认方向和效果 ---
        col_tilt = J[:, 1]
        if np.linalg.norm(col_tilt) < 1e-2:
            ev = e[1]  # v - v_c
            K_TILT = -0.03   # 先假设：ev>0 时希望向上抬头
            d_tilt = K_TILT * ev
            d_tilt = float(np.clip(d_tilt, -MAX_CMD_DEG, MAX_CMD_DEG))
            tilt_mode = "P"
        else:
            _ , d_tilt =  compute_optimal_delta(J, e, LAMBDA_REG, MAX_CMD_DEG)
            tilt_mode = "MPC"

        logging.info(f"e={e}, pan_mode={pan_mode}, tilt_mode={tilt_mode}, cmd Δpan={d_pan:.2f}°, Δtilt={d_tilt:.2f}°")



        # 7. 发送给 Arduino
        send_pan_tilt_delta(sock, PTU_ID, d_pan, d_tilt)

        # 8. 显示
        cv2.putText(frame, f"d_pan={d_pan:.2f}, d_tilt={d_tilt:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.imshow("pixel_mpc_view", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 退出清理
    sock.close()
    cap.release()
    cv2.destroyAllWindows()
    logging.info("退出 pixel-space MPC 控制.")


if __name__ == "__main__":
    main()
