import casadi as ca
import numpy as np
import csv
import time
from datetime import datetime
import logging

# ==============================
# 0. 文本日志 logger（调试用）
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# ==============================
# 1. 数据日志（CSV）工具类
# ==============================
class DataLogger:
    """
    简单的 CSV 数据记录器：
    - 初始化时创建文件并写入表头
    - 每次 log() 写入一行数据
    """

    def __init__(self, filename, fieldnames):
        self.filename = filename
        self.fieldnames = fieldnames
        # 打开文件并写入表头
        self._file = open(self.filename, mode="w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        self._writer.writeheader()
        self._file.flush()

    def log(self, **kwargs):
        """
        传入的 key 必须是 fieldnames 的子集。
        自动加上时间戳字段 time_iso。
        """
        row = {key: kwargs.get(key, "") for key in self.fieldnames}
        row["time_iso"] = datetime.now().isoformat()
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


# ==============================
# 2. 一些数学工具：旋转 & 投影
# ==============================

def rot_x(theta):
    c = ca.cos(theta)
    s = ca.sin(theta)
    return ca.vertcat(
        ca.hcat([1, 0, 0]),
        ca.hcat([0, c, -s]),
        ca.hcat([0, s, c]),
    )


def rot_y(theta):
    c = ca.cos(theta)
    s = ca.sin(theta)
    return ca.vertcat(
        ca.hcat([c, 0, s]),
        ca.hcat([0, 1, 0]),
        ca.hcat([-s, 0, c]),
    )


def project_point_to_image(p_C, K):
    """
    p_C: 3x1, 点在相机坐标系下的坐标
    K:   3x3, 相机内参矩阵
    返回: (u, v)
    """
    # 避免除零
    z = p_C[2]
    # 这里不处理 z <= 0 的情况，真实系统时要加保护
    uvw = ca.mtimes(K, p_C)
    u = uvw[0] / uvw[2]
    v = uvw[1] / uvw[2]
    return u, v


# ==============================
# 3. 构建 MPC 问题
# ==============================

def build_mpc_model(N=10, Ts=0.1):
    """
    构建单相机 + PTU 的 MPC:
    - 状态 x = [pan, tilt]
    - 控制 u = [Δpan, Δtilt]
    - 动态: x_{k+1} = x_k + u_k
    - 目标: 让目标在图像中居中 + 控制平滑
    """

    # 相机内参（示例值，请替换成你自己的）
    fx = 600.0
    fy = 600.0
    cx = 320.0
    cy = 240.0
    K = ca.DM([[fx, 0, cx],
               [0, fy, cy],
               [0,  0,  1]])

    # 状态/控制维度
    nx = 2  # pan, tilt
    nu = 2  # Δpan, Δtilt

    opti = ca.Opti()

    # 决策变量：整条预测轨迹上的状态和控制
    X = opti.variable(nx, N + 1)   # X[:, k]
    U = opti.variable(nu, N)       # U[:, k]

    # 参数：初始状态 x0, 目标点在世界系中的位置 p_h^W
    x0_param = opti.parameter(nx)
    p_target_W = opti.parameter(3)  # [X, Y, Z]

    # 代价函数
    J = 0

    # 权重（可以后续调参）
    Qc = ca.diag(ca.DM([1.0, 1.0]))   # 居中误差权重
    R = ca.diag(ca.DM([0.01, 0.01]))  # 控制输入权重

    # 约束：pan/tilt 角度范围 & 每步增量范围
    pan_min, pan_max = -ca.pi/2, ca.pi/2   # -90° ~ 90°
    tilt_min, tilt_max = -ca.pi/4, ca.pi/4 # -45° ~ 45°
    dpan_max = 5 * ca.pi / 180.0          # 每步最多转 5°
    dtilt_max = 5 * ca.pi / 180.0

    # 初始条件约束
    opti.subject_to(X[:, 0] == x0_param)

    # 构建预测滚动
    for k in range(N):
        xk = X[:, k]
        uk = U[:, k]

        pan = xk[0]
        tilt = xk[1]

        # 简化假设：相机光心在世界原点，默认朝 z 轴正方向
        # R_cam_world: world -> camera 旋转
        R_yaw = rot_y(pan)
        R_pitch = rot_x(tilt)
        R_cam_world = ca.mtimes(R_pitch, R_yaw)  # 注意顺序，可能需要根据实际 PTU 调整

        # 目标点在相机坐标系下
        p_h_W = p_target_W  # 3x1 SX
        p_h_C = ca.mtimes(R_cam_world, p_h_W)

        # 投影到像素
        u_pix, v_pix = project_point_to_image(p_h_C, K)

        # 图像中心误差
        e_c = ca.vertcat(u_pix - cx, v_pix - cy)

        # 单步 cost
        J_center = ca.mtimes([e_c.T, Qc, e_c])
        J_smooth = ca.mtimes([uk.T, R, uk])

        J += J_center + J_smooth

        # 状态更新
        xk_next = xk + uk  # 这里 Δpan, Δtilt 已经是一个周期内的增量
        opti.subject_to(X[:, k + 1] == xk_next)

        # 角度约束
        opti.subject_to(pan_min <= X[0, k] <= pan_max)
        opti.subject_to(tilt_min <= X[1, k] <= tilt_max)

        # 控制增量约束
        opti.subject_to(-dpan_max <= U[0, k] <= dpan_max)
        opti.subject_to(-dtilt_max <= U[1, k] <= dtilt_max)

    # 终端状态也约束在范围内
    opti.subject_to(pan_min <= X[0, N] <= pan_max)
    opti.subject_to(tilt_min <= X[1, N] <= tilt_max)

    # 设置目标函数
    opti.minimize(J)

    # 求解器配置
    opts = {
        "print_time": False,
        "ipopt": {
            "print_level": 0,
            "max_iter": 100,
        },
    }
    opti.solver("ipopt", opts)

    # 把相关对象打包返回，方便外部调用
    mpc = {
        "opti": opti,
        "X": X,
        "U": U,
        "x0_param": x0_param,
        "p_target_W": p_target_W,
        "K": K,
        "cx": cx,
        "cy": cy,
        "N": N,
    }
    return mpc


# ==============================
# 4. 一个简单的仿真主循环
# ==============================

def run_phase4_demo():
    """
    Phase 4 Demo:
    - 只用 PTU(pan, tilt)控制，让一个静止目标居中
    - 不连相机/Arduino, 先在仿真里看 pan/tilt 轨迹和像素误差变化
    """

    # 构建 MPC
    N = 10
    Ts = 0.1
    mpc = build_mpc_model(N=N, Ts=Ts)
    opti = mpc["opti"]
    X = mpc["X"]
    U = mpc["U"]
    x0_param = mpc["x0_param"]
    p_target_W = mpc["p_target_W"]
    K = mpc["K"]
    cx = float(mpc["cx"])
    cy = float(mpc["cy"])

    # 目标点位置（世界系下）：例如人在相机前方偏左、略低
    p_h_W_val = np.array([0.2, -0.1, 2.0])  # [X, Y, Z] meters

    # 初始关节状态（pan, tilt）
    x_curr = np.array([0.0, 0.0])  # rad

    # 创建数据 logger
    fieldnames = [
        "time_iso",
        "step",
        "pan",
        "tilt",
        "dpan_cmd",
        "dtilt_cmd",
        "u_pix",
        "v_pix",
        "center_error_norm",
    ]
    logger = DataLogger("phase4_demo_log.csv", fieldnames)

    # 运行若干控制步
    n_steps = 50

    for step in range(n_steps):
        logging.info(f"=== Control step {step} ===")

        # 设置参数
        opti.set_value(x0_param, x_curr)
        opti.set_value(p_target_W, p_h_W_val)

        # 可选：给上一解作为初始值，帮助收敛
        # 这里简单一点，不做 warm start，也可以：
        # opti.set_initial(X, np.tile(x_curr.reshape(-1,1), (1, N+1)))
        # opti.set_initial(U, np.zeros((2, N)))

        # 求解
        try:
            sol = opti.solve()
        except RuntimeError as e:
            logging.error(f"MPC solver failed at step {step}: {e}")
            break

        # 取当前步控制输入 u_k
        U_val = sol.value(U)  # shape (2, N)
        u_cmd = U_val[:, 0]   # 第一个控制量
        dpan_cmd = float(u_cmd[0])
        dtilt_cmd = float(u_cmd[1])

        # 用 u_k 更新状态（模拟电机一步到位）
        x_next = x_curr + u_cmd
        pan = float(x_next[0])
        tilt = float(x_next[1])

        # 计算当前步的像素误差，用于日志和调试
        # 注意：这里用的是更新后的姿态 x_next
        pan_sym = ca.DM(pan)
        tilt_sym = ca.DM(tilt)
        R_yaw = rot_y(pan_sym)
        R_pitch = rot_x(tilt_sym)
        R_cam_world = R_pitch @ R_yaw
        p_h_C = R_cam_world @ ca.DM(p_h_W_val)
        u_pix, v_pix = project_point_to_image(p_h_C, K)
        u_pix = float(u_pix)
        v_pix = float(v_pix)
        center_error = np.array([u_pix - cx, v_pix - cy])
        center_error_norm = float(np.linalg.norm(center_error))

        logging.info(
            f"pan={np.degrees(pan):5.2f} deg, "
            f"tilt={np.degrees(tilt):5.2f} deg, "
            f"u={u_pix:6.1f}, v={v_pix:6.1f}, "
            f"|e_center|={center_error_norm:6.2f}"
        )

        # 记录到 CSV
        logger.log(
            step=step,
            pan=pan,
            tilt=tilt,
            dpan_cmd=dpan_cmd,
            dtilt_cmd=dtilt_cmd,
            u_pix=u_pix,
            v_pix=v_pix,
            center_error_norm=center_error_norm,
        )

        # 状态推进
        x_curr = x_next.copy()

        # 模拟真实时间间隔（可选）
        time.sleep(Ts)

    logger.close()
    logging.info("Phase 4 demo finished. Log saved to phase4_demo_log.csv")


if __name__ == "__main__":
    run_phase4_demo()
