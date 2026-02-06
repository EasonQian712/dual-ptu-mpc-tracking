import time
import cv2
import numpy as np

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers,
    connect_to_arduino,
    ArduinoLineBuffer,
)

# =========================
# Config
# =========================
ARDUINO_IP   = "192.168.137.49"
ARDUINO_PORT = 5000

# IDs: 你之前约定：左 stepper2，右 stepper1
STEPPER_L_ID = 2
STEPPER_R_ID = 1

# Cameras: 你之前常用：左=2 右=1（按你实际改）
CAM_INDEX_L = 2
CAM_INDEX_R = 1

ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"
HUMAN_MARKER_ID = 7

# 统一软件坐标：sL,sR 表示“从内侧端起，往各自外侧端走了多少 cm”
S_MIN = 0.0
S_MAX = 18.0
S_TARGET = 9.0          # 舒适位置：中间
INNER_GUARD = 0.4       # 靠近内侧 <0.4cm 时严禁再向内
OUTER_GUARD = 0.4       # 靠近外侧 >17.6cm 时严禁再向外
BOOT_OUT_CM = 2.0       # 启动先强制往外走到 2cm，脱离内侧端

# 路线1：左右对称开合 => 用一个 dq 控制两边同增同减（都在“各自外侧方向”上变化）
STEP_CM = 0.5
CAND = [-STEP_CM, 0.0, +STEP_CM]

# Arduino 协议：右边外侧为负指令，左边外侧为正指令
CMD_SIGN_L = +1.0
CMD_SIGN_R = -1.0

# 周期/等待
CTRL_PERIOD = 0.80      # 外环决策周期
SETTLE_S    = 0.70      # 等待滑台执行完再评估像素变化（按你电机速度调）

# 防抖/防卡死
STALL_DU_PX = 2.0       # 下了一步，但像素几乎没变：疑似卡住/打滑（只在靠近端点才触发）
STALL_MAX_HITS = 2      # 连续几次才判“真卡”
COOLDOWN_S = 2.0        # 触发卡死保护后，冻结一段时间不再往该方向下指令

# 代价权重：路线1主要让 stepper 去“舒适位置”，不追求用 stepper 居中（后续交给 PTU）
W_MID  = 1.0
W_STEP = 0.05
W_U    = 0.0           # 很小：只做轻微参考，避免你之前那种疯狂来回抖

# =========================
# Arduino helpers
# =========================
def send_stepper_delta_cm(sock, stepper_id: int, dist_cm: float):
    msg = f"2;{int(stepper_id)};{float(dist_cm):.3f};0\r"
    sock.sendall(msg.encode("ascii"))

def flush_reply(lb, sock, timeout_s=0.12):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        _ = lb.poll_lines(sock, max_reads=50)
        time.sleep(0.002)

# =========================
# Vision helpers
# =========================
def marker_u_center(corners, ids, target_id):
    if ids is None or corners is None:
        return None
    ids = ids.flatten()
    for i, mid in enumerate(ids):
        if int(mid) == int(target_id):
            pts = corners[i].reshape(-1, 2)
            c = pts.mean(axis=0)
            return float(c[0])  # u
    return None

# =========================
# Control helpers
# =========================
def clip_s(s):
    return float(np.clip(s, S_MIN, S_MAX))

def feasible_dq(sL, sR, dq):
    sL2 = sL + dq
    sR2 = sR + dq
    # 强限位 + guard：靠近端点不允许继续往端点方向推
    if dq < 0.0:
        if sL2 < (S_MIN + INNER_GUARD) or sR2 < (S_MIN + INNER_GUARD):
            return False
    if dq > 0.0:
        if sL2 > (S_MAX - OUTER_GUARD) or sR2 > (S_MAX - OUTER_GUARD):
            return False
    # 另外：绝不越界
    if (sL2 < S_MIN) or (sL2 > S_MAX) or (sR2 < S_MIN) or (sR2 > S_MAX):
        return False
    return True

def choose_dq_route1(sL, sR, uL, uR, u0, kuL, kuR):
    """
    路线1：选择 dq in {-step,0,+step}，左右都执行同样的 dq（软件外侧坐标）。
    代价：主要让 s 靠近 S_TARGET；u 只做很轻的参考（避免剧烈抖动）。
    """
    bestJ = 1e18
    bestdq = 0.0

    for dq in CAND:
        if dq != 0.0 and (not feasible_dq(sL, sR, dq)):
            continue

        sL2 = sL + dq
        sR2 = sR + dq

        # mid cost（主导）
        J_mid = (sL2 - S_TARGET) ** 2 + (sR2 - S_TARGET) ** 2
        J_step = dq * dq

        # u cost（很轻）：用在线估计的 ku 做一阶预测；没 ku 就忽略
        J_u = 0.0
        if (uL is not None) and (kuL is not None):
            uL2 = uL + kuL * dq
            eL = (uL2 - u0)
            J_u += eL * eL
        if (uR is not None) and (kuR is not None):
            uR2 = uR + kuR * dq
            eR = (uR2 - u0)
            J_u += eR * eR

        J = W_MID * J_mid + W_STEP * J_step + W_U * J_u
        if J < bestJ:
            bestJ = J
            bestdq = dq

    return bestdq, bestJ

# =========================
def main():
    # 软件位置：假设你启动时两边都在内侧端
    sL = 0.0
    sR = 0.0

    # 在线像素增益估计：ku ~ du/ds （px/cm），路线1用 dq（外侧坐标）
    kuL = None
    kuR = None
    EMA = 0.6  # 越大越“跟新数据”

    # 卡死保护：分别对“内侧方向”和“外侧方向”做冷却
    cooldown_in_until  = 0.0
    cooldown_out_until = 0.0
    stall_hits_in  = 0
    stall_hits_out = 0

    capL = open_camera(CAM_INDEX_L, 640, 480)
    capR = open_camera(CAM_INDEX_R, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    sock = connect_to_arduino(ARDUINO_IP, ARDUINO_PORT)
    lb = ArduinoLineBuffer()
    time.sleep(0.05)
    lb.drain(sock)

    frame0 = read_frame(capL)
    if frame0 is None:
        raise RuntimeError("Cannot read LEFT camera")
    h, w = frame0.shape[:2]
    u0 = w * 0.5

    print("[INFO] Route1 dual-stepper demo (no-stall) running. Press 'q' to quit.")
    print(f"[INFO] w,h={w},{h}  u0={u0:.1f}")
    print("[INFO] Assumption: both sliders start at INNER end => sL=sR=0cm")

    last_ctrl = 0.0
    pending = None  # 记录一次发送：用于 SETTLE 后更新 ku / 检测卡死

    while True:
        now = time.time()

        fL = read_frame(capL)
        fR = read_frame(capR)
        if fL is None or fR is None:
            continue

        gL = cv2.cvtColor(fL, cv2.COLOR_BGR2GRAY)
        gR = cv2.cvtColor(fR, cv2.COLOR_BGR2GRAY)

        cornersL, idsL = detect_markers(gL, detector)
        cornersR, idsR = detect_markers(gR, detector)

        uL = marker_u_center(cornersL, idsL, HUMAN_MARKER_ID)
        uR = marker_u_center(cornersR, idsR, HUMAN_MARKER_ID)

        # 可视化
        if idsL is not None:
            cv2.aruco.drawDetectedMarkers(fL, cornersL, idsL)
        if idsR is not None:
            cv2.aruco.drawDetectedMarkers(fR, cornersR, idsR)

        cv2.line(fL, (int(u0), 0), (int(u0), h-1), (0, 0, 255), 1)
        cv2.line(fR, (int(u0), 0), (int(u0), h-1), (0, 0, 255), 1)

        if uL is not None:
            cv2.circle(fL, (int(round(uL)), h//2), 6, (0, 255, 0), -1)
        if uR is not None:
            cv2.circle(fR, (int(round(uR)), h//2), 6, (0, 255, 0), -1)

        cv2.putText(fL, f"sL={sL:5.2f}cm kuL={0 if kuL is None else kuL:7.2f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(fR, f"sR={sR:5.2f}cm kuR={0 if kuR is None else kuR:7.2f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # ==========
        # 1) 如果有 pending，等 SETTLE 后更新 ku & 判断是否卡死
        # ==========
        if pending is not None and (now - pending["t_send"] >= SETTLE_S):
            dq = pending["dq"]
            uL0 = pending["uL0"]
            uR0 = pending["uR0"]

            # 更新 ku（如果两次都检测到 marker）
            if dq != 0.0:
                if (uL0 is not None) and (uL is not None):
                    k = (uL - uL0) / dq
                    kuL = k if kuL is None else (EMA * k + (1-EMA) * kuL)
                if (uR0 is not None) and (uR is not None):
                    k = (uR - uR0) / dq
                    kuR = k if kuR is None else (EMA * k + (1-EMA) * kuR)

            # 只在“靠近端点”且“像素几乎没变化”时，判定可能顶死/打滑
            duL = None if (uL0 is None or uL is None) else abs(uL - uL0)
            duR = None if (uR0 is None or uR is None) else abs(uR - uR0)
            du_ok = True
            if duL is not None and duR is not None:
                du_ok = (duL >= STALL_DU_PX) or (duR >= STALL_DU_PX)

            if not du_ok:
                if dq < 0.0 and (sL <= (S_MIN + INNER_GUARD + 0.2) or sR <= (S_MIN + INNER_GUARD + 0.2)):
                    stall_hits_in += 1
                    if stall_hits_in >= STALL_MAX_HITS:
                        print("[STALL] Suspect INNER end stall. Forcing sL=sR=0 and cooldown inward.")
                        sL = 0.0
                        sR = 0.0
                        cooldown_in_until = now + COOLDOWN_S
                        stall_hits_in = 0
                elif dq > 0.0 and (sL >= (S_MAX - OUTER_GUARD - 0.2) or sR >= (S_MAX - OUTER_GUARD - 0.2)):
                    stall_hits_out += 1
                    if stall_hits_out >= STALL_MAX_HITS:
                        print("[STALL] Suspect OUTER end stall. Forcing sL=sR=18 and cooldown outward.")
                        sL = S_MAX
                        sR = S_MAX
                        cooldown_out_until = now + COOLDOWN_S
                        stall_hits_out = 0
                else:
                    # 非端点附近就不轻易判卡死（可能这一步对像素影响本来就小）
                    stall_hits_in = 0
                    stall_hits_out = 0
            else:
                stall_hits_in = 0
                stall_hits_out = 0

            pending = None

        # ==========
        # 2) 外环控制：路线1对称 dq
        # ==========
        if (now - last_ctrl >= CTRL_PERIOD) and (pending is None):
            last_ctrl = now

            # 先 bootstrap：从内侧端先推出去 2cm，避免起步就“想往内”
            if min(sL, sR) < BOOT_OUT_CM:
                dq = +STEP_CM
                reason = "BOOT_OUT"
            else:
                dq, J = choose_dq_route1(sL, sR, uL, uR, u0, kuL, kuR)
                reason = f"MPC(J~{J:.2f})"

            # 冷却：触发过卡死保护时，冻结该方向
            if dq < 0.0 and now < cooldown_in_until:
                dq = 0.0
                reason = "COOLDOWN_IN"
            if dq > 0.0 and now < cooldown_out_until:
                dq = 0.0
                reason = "COOLDOWN_OUT"

            # 强约束：不可行就置零
            if dq != 0.0 and (not feasible_dq(sL, sR, dq)):
                dq = 0.0
                reason = "HARD_LIMIT"

            # 发送（dq 是软件外侧坐标增量）
            if dq != 0.0:
                # 更新软件位置（开环累计）
                sL2 = clip_s(sL + dq)
                sR2 = clip_s(sR + dq)
                dq = sL2 - sL  #（两边一样，取左）
                sL, sR = sL2, sR2

                cmdL = CMD_SIGN_L * dq
                cmdR = CMD_SIGN_R * dq

                # 发送前记录像素，用于 settle 后更新 ku/判卡
                pending = {"t_send": now, "dq": dq, "uL0": uL, "uR0": uR}

                send_stepper_delta_cm(sock, STEPPER_L_ID, cmdL)
                flush_reply(lb, sock)

                send_stepper_delta_cm(sock, STEPPER_R_ID, cmdR)
                flush_reply(lb, sock)

                print(f"[STEP] dq={dq:+.2f}cm  send(L={cmdL:+.2f}, R={cmdR:+.2f})  "
                      f"s=({sL:.2f},{sR:.2f})  {reason}  "
                      f"kuL={0 if kuL is None else kuL:+.2f} kuR={0 if kuR is None else kuR:+.2f}")
            else:
                # 不动也打印一行，方便看为什么不动
                #（你嫌吵可注释）
                # print(f"[HOLD] s=({sL:.2f},{sR:.2f}) {reason}")
                pass

        # ==========
        cv2.imshow("LEFT_route1_stepper", fL)
        cv2.imshow("RIGHT_route1_stepper", fR)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("h"):
            # 手动“认为在内侧端”
            sL, sR = 0.0, 0.0
            cooldown_in_until = cooldown_out_until = 0.0
            stall_hits_in = stall_hits_out = 0
            print("[KEY] Home: set sL=sR=0cm")
        elif k == ord("m"):
            # 手动回中点
            sL, sR = S_TARGET, S_TARGET
            print("[KEY] Mid: set sL=sR=S_TARGET")

    try:
        sock.close()
    except:
        pass
    capL.release()
    capR.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
