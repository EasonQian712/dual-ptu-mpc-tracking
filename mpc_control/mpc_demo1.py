import cv2
import numpy as np
import time
import socket
import logging

# ---------- 配置 ----------
WORLD_ID    = 0      # 桌面世界 ArUco ID
WORLD_SIZE  = 0.12   # 世界 ArUco 边长 (m)
HUMAN_ID    = 1      # 人体 ArUco ID
HUMAN_SIZE  = 0.08   # 人体 ArUco 边长 (m)

PAN_L_REF  = 90.0
TILT_L_REF =  0.0
S_L_REF    =  0.0
SLIDER_L_SCALE = 0.005  # m per slider unit

Ts = 0.4       # 控制周期 (s)
H  = 5         # 预测步长

d_star   = 1.5  # 理想人机距离 (m)
theta_star = np.deg2rad(30)  # 理想双目夹角

w_dist     = 1.0
w_baseline = 0.5
w_center   = 0.2
R_u        = np.diag([0.1, 0.1, 0.1])  # 只控制左相机 pan/tilt/slider 的例子

CAND_PAN  = [-2.0, 0.0, 2.0]
CAND_TILT = [-2.0, 0.0, 2.0]
CAND_S    = [0.0]  # 先不动 slider

logging.basicConfig(level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S")

# ---------- 基本 SE(3) 工具 ----------

def T_translate(tx, ty, tz):
    T = np.eye(4); T[0,3]=tx; T[1,3]=ty; T[2,3]=tz; return T

def T_rot_x(th):
    c,s = np.cos(th), np.sin(th)
    T = np.eye(4)
    T[1,1]=c; T[1,2]=-s
    T[2,1]=s; T[2,2]=c
    return T

def T_rot_z(th):
    c,s = np.cos(th), np.sin(th)
    T = np.eye(4)
    T[0,0]=c; T[0,1]=-s
    T[1,0]=s; T[1,1]=c
    return T

def pose_from_aruco(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3,:3] = R
    T[:3, 3] = tvec.reshape(3)
    return T

# ---------- 简化几何链：左相机 ----------

T_WC_L_ref = np.load("T_WC_L_ref.npy")  # Step 1 预先标定得到

def T_WC_L_from_state(s_L, pan_L_deg, tilt_L_deg):
    d_s    = (s_L   - S_L_REF   ) * SLIDER_L_SCALE
    d_pan  = np.deg2rad(pan_L_deg  - PAN_L_REF)
    d_tilt = np.deg2rad(tilt_L_deg - TILT_L_REF)
    T_slider = T_translate(d_s, 0, 0)
    R_pan    = T_rot_z(d_pan)
    R_tilt   = T_rot_x(d_tilt)
    T_rel    = T_slider @ R_pan @ R_tilt
    return T_WC_L_ref @ T_rel

# ---------- 当前人位置 ----------

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

def detect_marker_pose(frame, K, dist, target_id, marker_size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    idx = np.where(ids == target_id)[0]
    if len(idx) == 0:
        return None
    idx = idx[0]
    c = corners[idx]
    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
        c, marker_size, K, dist
    )
    return rvec[0], tvec[0], c

def human_pos_world_from_left(frame_L, K_L, dist_L, T_WC_L):
    pose = detect_marker_pose(frame_L, K_L, dist_L, HUMAN_ID, HUMAN_SIZE)
    if pose is None:
        return None
    rvec_h, tvec_h, corners = pose
    T_CLh = pose_from_aruco(rvec_h, tvec_h)      # human in camera L
    P_ch  = np.array([T_CLh[0,3], T_CLh[1,3], T_CLh[2,3], 1.0])
    P_wh  = T_WC_L @ P_ch
    return P_wh[:3]

# ---------- 投影到像素 ----------

def project_point(K, P_c):
    x, y, z = P_c
    if z <= 0:
        return None
    uv = K @ np.array([x/z, y/z, 1.0])
    return uv[0], uv[1]

# ---------- cost 计算 (单相机示例) ----------

def rollout_cost_single(x0, u0, H, P_h_W, V_h_W, K_L, dist_L, img_center, T_WC_ref):
    """只对左相机：状态 x = [s_L, pan_L, tilt_L]"""
    s, pan, tilt = x0
    u_s, u_pan, u_tilt = u0
    u_vec = np.array([u_s, u_pan, u_tilt])

    J_dist = 0.0
    J_center = 0.0
    J_smooth = u_vec.T @ R_u @ u_vec   # 简单地把整个 horizon 用同一 u

    u0_pix, v0_pix = img_center

    for i in range(H+1):
        # 预测状态
        s_i    = s    + i * u_s
        pan_i  = pan  + i * u_pan
        tilt_i = tilt + i * u_tilt

        T_WC_L = T_WC_L_from_state(s_i, pan_i, tilt_i)
        P_cL   = T_WC_L[:3, 3]

        # 预测人位置
        P_h_i = P_h_W + i * Ts * V_h_W

        # 1) 距离 cost
        dist = np.linalg.norm(P_h_i - P_cL)
        J_dist += (dist - d_star)**2 * w_dist

        # 2) 图像中心 cost
        T_CW_L = np.linalg.inv(T_WC_L)
        P_h_C = T_CW_L @ np.hstack([P_h_i, 1.0])
        P_h_C = P_h_C[:3]

        uv = project_point(K_L, P_h_C)
        if uv is None:
            J_center += 1e6  # 人在相机后面，大惩罚
        else:
            u, v = uv
            e = np.array([u - u0_pix, v - u0_pix])
            J_center += w_center * (e @ e)

    return J_dist + J_center + J_smooth

# ---------- 控制循环里选最优 u0 ----------

def choose_best_u(xk, P_h_W, V_h_W, K_L, dist_L, img_center):
    best_J = None
    best_u = np.zeros(3)
    for ds in CAND_S:
        for dp in CAND_PAN:
            for dt in CAND_TILT:
                u = np.array([ds, dp, dt])
                J = rollout_cost_single(xk, u, H, P_h_W, V_h_W,
                                        K_L, dist_L, img_center, T_WC_L_ref)
                if best_J is None or J < best_J:
                    best_J = J
                    best_u = u
    return best_u
