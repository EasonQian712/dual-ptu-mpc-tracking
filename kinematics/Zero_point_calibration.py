import socket
import time
import yaml
import numpy as np
import cv2


# =========================
# 配置区（自己改）
# =========================
ARDUINO_IP = "192.168.137.71"
PORT = 5000

# 左右相机的 VideoCapture index（示例）
CAM_INDEX_LEFT  = 2
CAM_INDEX_RIGHT = 1

# 图像尺寸（用来算中心）
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
CX = FRAME_WIDTH  / 2.0
CY = FRAME_HEIGHT / 2.0

# 像素误差容忍阈值
CENTER_TOL_PX = 5

# 把像素误差换成角度指令的比例（度/像素）——经验值，后面可以调
DEG_PER_PX_X = 0.05
DEG_PER_PX_Y = 0.05

# 单次迭代的最大角度步长（防止一下子拧太多）
MAX_STEP_DEG = 5.0

# ArUco 字典（如果你用棋盘，就改成 findChessboardCorners）
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)

# 新 API: 需要先创建 DetectorParameters 和 ArucoDetector
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)


# =========================
# Arduino 通信工具
# =========================
class ArduinoPTUClient:
    def __init__(self, ip, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"[INFO] Connecting to Arduino at {ip}:{port} ...")
        self.sock.connect((ip, port))
        print("[INFO] Connected.")

    def send_command(self, cmd: str) -> str:
        """
        cmd 不要带 '\r'，函数会自动加；返回 Arduino 回应的字符串（去掉换行）
        """
        msg = cmd + "\r"
        self.sock.sendall(msg.encode("ascii"))
        data = self.sock.recv(1024).decode("ascii").strip()
        return data

    def request_angles(self):
        """
        向 Arduino 发送 "send angles"，返回四个角度 (pan1, tilt1, pan2, tilt2) [deg]
        """
        reply = self.send_command("send angles")
        parts = reply.split(";")
        if len(parts) != 4:
            raise RuntimeError(f"Unexpected angles reply: {reply}")
        pan1, tilt1, pan2, tilt2 = map(float, parts)
        return pan1, tilt1, pan2, tilt2

    def send_pan_tilt_delta(self, ptu_id: int, d_pan_deg: float, d_tilt_deg: float):
        """
        发送增量 pan/tilt 命令
        格式对应你 Arduino 代码：
          value1=1 (PTU), value2=1 or 2 (选择哪一个 PTU), value3=dp, value4=dt
        """
        cmd = f"1;{ptu_id};{d_pan_deg:.3f};{d_tilt_deg:.3f}"
        reply = self.send_command(cmd)
        # 一般会回 'movement performed'，这里只打印一下
        print(f"[ARDUINO] {reply}")


# =========================
# 检测 ArUco 中心
# =========================
def detect_marker_center(frame):
    """
    输入 BGR 图像，检测第一个 ArUco，返回 (u,v) 像素坐标；如果没检测到返回 None。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = ARUCO_DETECTOR.detectMarkers(gray)
    if ids is None or len(corners) == 0:
        return None

    # 取第一个 marker 的四个角点求平均
    pts = corners[0].reshape(-1, 2)
    u = float(pts[:, 0].mean())
    v = float(pts[:, 1].mean())
    return (u, v)


# =========================
# 单侧云台零点校准类
# =========================
class PTUZeroCalibrator:
    def __init__(self, ptu_id: int, cam_index: int, arduino: ArduinoPTUClient):
        """
        ptu_id: 1 或 2, 对应 Arduino 中的 PTU1 / PTU2
        cam_index: OpenCV VideoCapture index
        """
        self.ptu_id = ptu_id
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.arduino = arduino

    def grab_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to grab frame from camera.")
        return frame

    def auto_center(self, max_iters=40):
        """
        用简单比例控制自动居中：
          - 检测 marker 中心
          - 计算像素误差
          - 生成一个小的 pan/tilt 增量命令发给 Arduino
        返回：居中时的最后一帧图像和中心像素坐标
        """
        for i in range(max_iters):
            frame = self.grab_frame()
            center = detect_marker_center(frame)
            if center is None:
                print("[WARN] Marker not found, please adjust target and press any key...")
                cv2.imshow("calib", frame)
                cv2.waitKey(0)
                continue

            u, v = center
            ex = u - CX
            ey = v - CY

            print(f"[ITER {i}] center=({u:.1f},{v:.1f}), error=({ex:.1f},{ey:.1f})")

            # 是否已经足够居中
            if abs(ex) < CENTER_TOL_PX and abs(ey) < CENTER_TOL_PX:
                print("[INFO] Centered within tolerance.")
                cv2.imshow("calib", frame)
                cv2.waitKey(500)
                return frame, (u, v)

            # 简单 P 控制: 像素误差 -> 角度命令
            d_pan  = - DEG_PER_PX_X * ex   # 横向误差用 pan 纠
            d_tilt = - DEG_PER_PX_Y * ey   # 纵向误差用 tilt 纠 （注意 y 轴向下）

            # 步长限幅
            d_pan  = float(np.clip(d_pan,  -MAX_STEP_DEG, MAX_STEP_DEG))
            d_tilt = float(np.clip(d_tilt, -MAX_STEP_DEG, MAX_STEP_DEG))

            print(f"   -> cmd d_pan={d_pan:.2f} deg, d_tilt={d_tilt:.2f} deg")
            self.arduino.send_pan_tilt_delta(self.ptu_id, d_pan, d_tilt)

            # 给舵机一点时间转到位
            time.sleep(0.4)

        raise RuntimeError("auto_center did not converge within max_iters")

    def measure_zero_angles(self):
        """
        自动居中后，从 Arduino 读取当前四个舵机角，返回当前这台 PTU 的 (pan_zero, tilt_zero)
        """
        pan1, tilt1, pan2, tilt2 = self.arduino.request_angles()
        if self.ptu_id == 1:
            pan_zero, tilt_zero = pan1, tilt1
        else:
            pan_zero, tilt_zero = pan2, tilt2

        print(f"[INFO] PTU{self.ptu_id} zero angles: pan={pan_zero:.2f} deg, tilt={tilt_zero:.2f} deg")
        return pan_zero, tilt_zero

    def measure_sign(self, pan_zero_deg, tilt_zero_deg, delta_test=5.0):
        """
        在零点附近，给 pan/tilt 分别 +delta_test，观察画面里 marker 的移动方向，确定 sign。
        返回: (pan_sign, tilt_sign)
        """
        # 先抓中心基准
        frame0 = self.grab_frame()
        c0 = detect_marker_center(frame0)
        if c0 is None:
            raise RuntimeError("Marker not found for sign test (initial).")
        u0, v0 = c0

        # ---------- pan ----------
        # 发一个正的测试命令
        print(f"[SIGN] Testing pan positive direction (+{delta_test} deg)")
        self.arduino.send_pan_tilt_delta(self.ptu_id, delta_test, 0.0)
        time.sleep(0.4)
        frame1 = self.grab_frame()
        c1 = detect_marker_center(frame1)
        if c1 is None:
            raise RuntimeError("Marker not found for sign test (pan).")
        u1, v1 = c1

        # 测完再把 pan 拉回去，避免偏离太多
        self.arduino.send_pan_tilt_delta(self.ptu_id, -delta_test, 0.0)
        time.sleep(0.4)

        du = u1 - u0
        print(f"   pan +{delta_test} deg -> marker Δu={du:.1f} px")

        # 定义: 物理 pan>0 = 相机向左转（画面里 marker 向右移）
        if du > 0:
            pan_sign = -1.0   # servo 增大 -> marker 向右 -> 相机向左 -> 物理 pan>0，对应 servo 差值为负
        else:
            pan_sign = +1.0
        print(f"   => pan_sign = {pan_sign:+.0f}")

        # ---------- tilt ----------
        print(f"[SIGN] Testing tilt positive direction (+{delta_test} deg)")
        self.arduino.send_pan_tilt_delta(self.ptu_id, 0.0, delta_test)
        time.sleep(0.4)
        frame2 = self.grab_frame()
        c2 = detect_marker_center(frame2)
        if c2 is None:
            raise RuntimeError("Marker not found for sign test (tilt).")
        u2, v2 = c2

        # 拉回
        self.arduino.send_pan_tilt_delta(self.ptu_id, 0.0, -delta_test)
        time.sleep(0.4)

        dv = v2 - v0
        print(f"   tilt +{delta_test} deg -> marker Δv={dv:.1f} px")

        # 定义: 物理 tilt>0 = 相机抬头（画面里 marker 向下走）
        if dv > 0:
            tilt_sign = -1.0
        else:
            tilt_sign = +1.0
        print(f"   => tilt_sign = {tilt_sign:+.0f}")

        return pan_sign, tilt_sign

    def release(self):
        self.cap.release()


# =========================
# 主流程：左右各做一次
# =========================
def run_zero_calibration():
    arduino = ArduinoPTUClient(ARDUINO_IP, PORT)

    results = {}

    for name, ptu_id, cam_index in [
        ("right", 2, CAM_INDEX_RIGHT),
        ("left",  1, CAM_INDEX_LEFT),
        # ("right", 2, CAM_INDEX_RIGHT),
    ]:
        print("\n" + "=" * 60)
        print(f"=== Calibrating {name.upper()} PTU (ID={ptu_id}) ===")
        print("请先把对应的 slider 挪到你希望定义为 s=0 的位置，")
        print("并把人/ArUco/棋盘格站在世界系正前方的参考位置。")
        input("准备好后按回车开始自动居中...")

        calib = PTUZeroCalibrator(ptu_id, cam_index, arduino)

        # 1. 自动居中
        _, center = calib.auto_center()

        # 2. 读取当前舵机角度，作为零点
        pan_zero, tilt_zero = calib.measure_zero_angles()

        # 3. 检测正负号
        pan_sign, tilt_sign = calib.measure_sign(pan_zero, tilt_zero)

        # 4. 存到结果字典
        results[name] = {
            "pan_zero_deg":  float(pan_zero),
            "tilt_zero_deg": float(tilt_zero),
            "pan_sign":      float(pan_sign),
            "tilt_sign":     float(tilt_sign),
        }

        calib.release()

    # 保存到 YAML
    save_path = "ptu_zero_config.yaml"
    with open(save_path, "w") as f:
        yaml.dump(results, f)
    print("\n[RESULT] Zero point calibration finished.")
    print(f"[RESULT] Saved to {save_path}")
    print(results)


if __name__ == "__main__":
    run_zero_calibration()
