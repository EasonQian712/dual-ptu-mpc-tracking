import time
import socket
import numpy as np
import cv2
import re


# =========================
# OpenCV ArUco helpers
# =========================

def get_aruco_dict(dict_name: str):
    """
    dict_name examples:
      - "DICT_4X4_50"
      - "DICT_ARUCO_ORIGINAL"
    """
    if not hasattr(cv2.aruco, dict_name):
        raise ValueError(f"Unknown ArUco dictionary name: {dict_name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))


def make_aruco_detector(dict_name: str):
    aruco_dict = get_aruco_dict(dict_name)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector
    # fallback for older OpenCV
    return (aruco_dict, params)


def detect_markers(gray, detector):
    """
    returns (corners, ids)
    - corners: list of (1,4,2)
    - ids: (N,1) or None
    """
    if isinstance(detector, tuple):
        aruco_dict, params = detector
        corners, ids, _rej = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
        return corners, ids
    else:
        corners, ids, _rej = detector.detectMarkers(gray)
        return corners, ids


def _solve_pnp_square(corners_4x2, marker_size_m, K, dist):
    """
    corners_4x2: (4,2) 按 ArUco 顺序: TL, TR, BR, BL
    返回 rvec, tvec 使得: X_cam = R * X_marker + t
    """
    s = float(marker_size_m)
    obj_pts = np.array([
        [-s/2, -s/2, 0.0],   # TL
        [ s/2, -s/2, 0.0],   # TR
        [ s/2,  s/2, 0.0],   # BR
        [-s/2,  s/2, 0.0],   # BL
    ], dtype=np.float32)

    img_pts = corners_4x2.astype(np.float32)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
    if not ok:
        return None, None
    return rvec, tvec


def find_marker_pose(corners, ids, target_id, K, dist, marker_size_m):
    """
    从 detectMarkers 的输出中，找到 target_id 对应 marker 的 rvec,tvec。
    返回: rvec, tvec, corners_4x2
    """
    if ids is None or len(ids) == 0:
        return None, None, None

    ids_flat = ids.flatten().tolist()
    for i, mid in enumerate(ids_flat):
        if int(mid) == int(target_id):
            c = corners[i].reshape(4, 2)  # (4,2)
            rvec, tvec = _solve_pnp_square(c, marker_size_m, K, dist)
            return rvec, tvec, c

    return None, None, None



# =========================
# SE(3) helpers
# =========================

def rodrigues_to_R(rvec):
    R, _ = cv2.Rodrigues(rvec)
    return R


def make_T(R, t):
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = np.array(t).reshape(3,)
    return T


def invert_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=float)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def avg_rotation(R_list):
    """
    Average rotation matrices by summing and projecting back to SO(3) with SVD.
    """
    Rm = np.zeros((3, 3), dtype=float)
    for R in R_list:
        Rm += R
    Rm /= max(len(R_list), 1)
    U, _, Vt = np.linalg.svd(Rm)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


# =========================
# Camera helpers
# =========================

def open_camera(index, width=640, height=480):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return cap


def read_frame(cap, max_tries=5):
    for _ in range(max_tries):
        ret, frame = cap.read()
        if ret and frame is not None:
            return frame
    return None


# =========================
# Arduino TCP helpers (robust)
# =========================

# ANGLE_RE = re.compile(
#     r'^-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?$'
# )

# class ArduinoLineBuffer:
#     def __init__(self):
#         self.buf = ""

#     def poll_lines(self, sock, max_reads=3):
#         """尽量非阻塞地读一点数据，返回完整行列表。"""
#         lines = []
#         for _ in range(max_reads):
#             try:
#                 data = sock.recv(4096)
#                 if not data:
#                     break
#                 self.buf += data.decode("utf-8", errors="ignore")
#             except socket.timeout:
#                 break
#             except OSError:
#                 break

#         # 统一换行
#         self.buf = self.buf.replace("\r", "\n")
#         parts = self.buf.split("\n")
#         self.buf = parts[-1]  # 最后一段可能是不完整行
#         for ln in parts[:-1]:
#             ln = ln.strip()
#             if ln:
#                 lines.append(ln)
#         return lines

#     def drain(self, sock, max_rounds=5):
#         """把当前能读到的行都吃掉（丢弃）。"""
#         for _ in range(max_rounds):
#             got = self.poll_lines(sock, max_reads=5)
#             if not got:
#                 break

# def connect_to_arduino(ip, port):
#     sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#     sock.settimeout(3.0) 
#     sock.connect((ip, port))
#     sock.settimeout(0.02)   # 关键：小超时，避免卡住主循环
#     return sock

# def send_only(sock, cmd: str):
#     sock.sendall((cmd + "\r").encode("utf-8"))

# def request_angles(sock, lb: ArduinoLineBuffer, timeout_s=1.0): # 0.25
#     """
#     只发送一次 'send angles'，然后在缓冲里等到出现一行 4float;4float;4float;4float
#     """
#     send_only(sock, "send angles")
#     end = time.time() + timeout_s
#     while time.time() < end:
#         for ln in lb.poll_lines(sock):
#             if ANGLE_RE.match(ln):
#                 pan1, tilt1, pan2, tilt2 = map(float, ln.split(";"))
#                 return pan1, tilt1, pan2, tilt2
#         time.sleep(0.001)
#     raise RuntimeError("Angles timeout / no valid angles line")

# def send_pan_tilt_delta(sock, lb: ArduinoLineBuffer, ptu_id, d_pan_deg, d_tilt_deg):
#     """
#     发运动命令后不等待特定回复，但要 poll/drain 一下，避免 'movement performed' 堆积。
#     """
#     cmd = f"1;{int(ptu_id)};{float(d_pan_deg):.2f};{float(d_tilt_deg):.2f}"
#     send_only(sock, cmd)
#     # 轻量吃掉回包，别让它堆着污染下一次 angles
#     lb.poll_lines(sock, max_reads=2)

# For example, 90.00;0.00;65.00;0.00
# must be 4 numbers, seperated by ';' to select the angle information from the Arduino
# 旧协议 angles 行：pan1;tilt1;pan2;tilt2
ANGLE_RE_OLD = re.compile(
    r'^-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?;-?\d+(?:\.\d+)?$'
)

class ArduinoLineBuffer:
    def __init__(self):
        self.buf = ""

    def poll_lines(self, sock, max_reads=3):
        """Non-blocking: read a bit and return complete lines."""
        lines = []
        for _ in range(max_reads):
            try:
                data = sock.recv(4096)
                if not data:
                    break
                self.buf += data.decode("utf-8", errors="ignore")
            except socket.timeout:
                break
            except OSError:
                break

        # Normalize line breaks
        self.buf = self.buf.replace("\r", "\n")
        parts = self.buf.split("\n")
        self.buf = parts[-1]  # last chunk may be incomplete

        for ln in parts[:-1]:
            ln = ln.strip()
            if ln:
                lines.append(ln)
        return lines

    def drain(self, sock, max_rounds=10):
        """Discard all readable lines at the moment."""
        for _ in range(max_rounds):
            got = self.poll_lines(sock, max_reads=10)
            if not got:
                break


def connect_to_arduino(ip, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(3.0)
    sock.connect((ip, port))
    # Key: small timeout so main loop won't stall
    sock.settimeout(0.02)
    return sock


def send_only(sock, cmd: str):
    sock.sendall((cmd + "\r").encode("utf-8"))


def _parse_angles_line(ln: str):
    """
    Returns (pan1, tilt1, pan2, tilt2) if line is an angles line; else None.
    Compatible with:
      - New:  ANG;pan1;tilt1;pan2;tilt2
      - Old:  pan1;tilt1;pan2;tilt2
    """
    if ln.startswith("ANG;"):
        parts = ln.split(";")
        if len(parts) == 5:
            try:
                return tuple(map(float, parts[1:]))
            except ValueError:
                return None
        return None

    if ANGLE_RE_OLD.match(ln):
        try:
            return tuple(map(float, ln.split(";")))
        except ValueError:
            return None

    return None


# def request_angles(sock, lb: ArduinoLineBuffer, timeout_s=1.0, prefer_new=True, verbose=False):
#     """
#     Send one request, then wait for a valid angles line.
#     prefer_new=True: send 'ANG?' first (Arduino v3); otherwise send 'send angles' (old).
#     """
#     send_only(sock, "ANG?" if prefer_new else "send angles")

#     end = time.time() + timeout_s
#     while time.time() < end:
#         for ln in lb.poll_lines(sock, max_reads=5):
#             parsed = _parse_angles_line(ln)
#             if parsed is not None:
#                 pan1, tilt1, pan2, tilt2 = parsed
#                 return pan1, tilt1, pan2, tilt2

#             # Ignore other lines (HELLO/ACK/ERR/logs)
#             if verbose:
#                 print("[RX]", ln)

#         time.sleep(0.001)

#     raise RuntimeError("Angles timeout / no valid angles line")

def request_angles(sock, lb: ArduinoLineBuffer, timeout_s=1.0):
    send_only(sock, "ANG?")   # 改这里：用新协议

    end = time.time() + timeout_s
    while time.time() < end:
        for ln in lb.poll_lines(sock, max_reads=5):
            if ln.startswith("ANG;"):
                parts = ln.split(";")
                if len(parts) == 5:
                    pan1, tilt1, pan2, tilt2 = map(float, parts[1:])
                    return pan1, tilt1, pan2, tilt2
            # 兼容旧格式
            if ANGLE_RE_OLD.match(ln):
                pan1, tilt1, pan2, tilt2 = map(float, ln.split(";"))
                return pan1, tilt1, pan2, tilt2

        time.sleep(0.001)

    raise RuntimeError("Angles timeout / no valid angles line")



def send_pan_tilt_delta(sock, lb: ArduinoLineBuffer, ptu_id, d_pan_deg, d_tilt_deg, as_int=True):
    """
    Send motion command without waiting for a specific reply.
    as_int=True: send integer deltas (recommended for your Arduino parser).
    """
    if as_int:
        dp = int(round(float(d_pan_deg)))
        dt = int(round(float(d_tilt_deg)))
        cmd = f"1;{int(ptu_id)};{dp};{dt}"
    else:
        cmd = f"1;{int(ptu_id)};{float(d_pan_deg):.2f};{float(d_tilt_deg):.2f}"

    print(f"[ARDUINO TX] {cmd}")
    send_only(sock, cmd)
    lb.poll_lines(sock, max_reads=1)  # light drain (optional)


# =========================
# Projection helpers
# =========================

def project_point(K, dist, P_C):
    # """
    # P_c: (3,) in camera coordinates.
    # Return (u,v) or None if behind camera.
    # OpenCV camera convention: z forward.
    # """
    # P_c = np.asarray(P_c, dtype=float).reshape(3,)
    # if P_c[2] <= 1e-6:
    #     return None
    # uv, _ = cv2.projectPoints(P_c.reshape(1, 1, 3),
    #                           rvec=np.zeros((3, 1)),
    #                           tvec=np.zeros((3, 1)),
    #                           cameraMatrix=K,
    #                           distCoeffs=dist)
    # u, v = uv.ravel()
    # return float(u), float(v)
    """
    P_C: (3,) in camera frame
    return: (u, v) as python floats, or None
    """
    P_C = np.asarray(P_C, dtype=np.float64).reshape(3,)
    if not np.all(np.isfinite(P_C)):
        return None

    obj = P_C.reshape(1, 1, 3)  # (1,1,3) required by projectPoints
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    imgpts, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    u, v = imgpts.reshape(-1, 2)[0]

    u = float(u)
    v = float(v)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return u, v
