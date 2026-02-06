# # ==================== 极简版：只计算距离 ====================
# import cv2
# import numpy as np

# # 配置
# CAM_INDEX = 2
# MARKER_ID = 31
# MARKER_SIZE = 0.072  # 米

# # 内参
# K = np.array([
#     [365.87421821,   0.0,         335.81980687],
#     [0.0,            363.8453014, 231.51232353],
#     [0.0,            0.0,          1.0]
# ], dtype=np.float64)

# dist = np.array([-0.45610902,  0.61493211,  0.00273347, -0.01694385, -0.48619228], dtype=np.float64)

# # 打开相机
# cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
# aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
# detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

# # Marker 3D坐标
# obj_points = np.array([
#     [-MARKER_SIZE/2, -MARKER_SIZE/2, 0],
#     [ MARKER_SIZE/2, -MARKER_SIZE/2, 0],
#     [ MARKER_SIZE/2,  MARKER_SIZE/2, 0],
#     [-MARKER_SIZE/2,  MARKER_SIZE/2, 0]
# ], dtype=np.float32)

# print(f"检测 Marker {MARKER_ID}，按 'q' 退出\n")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
    
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     corners, ids, _ = detector.detectMarkers(gray)
    
#     if ids is not None and MARKER_ID in ids:
#         idx = np.where(ids.flatten() == MARKER_ID)[0][0]
#         marker_corners = corners[idx][0]
        
#         # solvePnP
#         success, rvec, tvec = cv2.solvePnP(obj_points, marker_corners, K, dist)
        
#         if success:
#             # 提取 marker 在相机坐标系的位置
#             x = tvec[0, 0]  # X: 横向（右为正）
#             y = tvec[1, 0]  # Y: 纵向（下为正）
#             z = tvec[2, 0]  # Z: 深度（前为正）
            
#             # 距离 = ||tvec|| = sqrt(x^2 + y^2 + z^2)
#             distance = np.linalg.norm(tvec)
            
#             # 显示
#             cv2.aruco.drawDetectedMarkers(frame, [corners[idx]], ids[idx:idx+1])
#             cv2.putText(frame, f"Distance: {distance*100:.1f} cm", (10, 30),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
#             cv2.putText(frame, f"X: {x*100:+.1f} cm (right+)", (10, 60),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
#             cv2.putText(frame, f"Y: {y*100:+.1f} cm (down+)", (10, 85),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
#             cv2.putText(frame, f"Z: {z*100:+.1f} cm (forward+)", (10, 110),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            
#             print(f"\r距离: {distance*100:6.1f}cm | "
#                   f"tvec = [{x*100:+6.1f}, {y*100:+6.1f}, {z*100:+6.1f}] cm", end='')
#     else:
#         cv2.putText(frame, "NOT DETECTED", (10, 30),
#                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
#     cv2.imshow("Distance", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
# print("\n完成！")


"""
实时显示相机在世界坐标系中的位置 Cw
Stepper 保持静止，持续测量并显示相机位置
"""
import time
import cv2
import numpy as np

from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R,
)

# =========================
# CONFIG
# =========================
CAM_INDEX = 2                       # 相机索引
INTRINSICS_NPZ = "left_intrinsics.npz"
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

WORLD_MARKER_ID = 31
WORLD_MARKER_SIZE_M = 0.072         # marker 尺寸（米）

WINDOW_NAME = "Camera Position Monitor"

# =========================

def compute_Cw_single(rvec, tvec):
    """
    从 solvePnP 的结果计算相机在世界坐标系的位置
    Cw = -Rcw.T @ tcw
    """
    Rcw = rodrigues_to_R(rvec)
    tcw = tvec.reshape(3, 1)
    Cw = (-Rcw.T @ tcw).reshape(3,)
    return Cw


def main():
    # 加载相机内参
    intr = np.load(INTRINSICS_NPZ)
    K = intr["K"].astype(np.float64)
    # K = np.array([
    # [365.87421821,   0.0,         335.81980687],
    # [0.0,            363.8453014, 231.51232353],
    # [0.0,            0.0,          1.0]
    # ], dtype=np.float64)

    # dist = np.array([-0.45610902,  0.61493211,  0.00273347, -0.01694385, -0.48619228], dtype=np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)
    
    print(f"[INFO] Camera intrinsics loaded from {INTRINSICS_NPZ}")
    print(f"[INFO] K = \n{K}")
    print(f"[INFO] dist = {dist}\n")

    # 打开相机
    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)
    
    print(f"[INFO] Camera {CAM_INDEX} opened")
    print(f"[INFO] Looking for marker ID={WORLD_MARKER_ID}, size={WORLD_MARKER_SIZE_M*100:.1f}cm")
    print(f"[INFO] Press 'q' to quit\n")

    # 用于平滑显示的历史记录
    Cw_history = []
    MAX_HISTORY = 10

    while True:
        frame = read_frame(cap)
        if frame is None:
            print("[WARN] Failed to read frame")
            time.sleep(0.1)
            continue
        
        # 复制一份用于绘制
        display_frame = frame.copy()
        
        # 转换为灰度图进行检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)
        
        # 查找目标 marker 并计算位姿
        rvec, tvec, marker_corners = find_marker_pose(
            corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M
        )

        
        if rvec is not None and tvec is not None:
            # 计算相机位置
            Cw = compute_Cw_single(rvec, tvec)
            
            # 提取 tvec（marker 原点在相机坐标系的位置）
            tvec_flat = tvec.reshape(3,)
            
            if np.all(np.isfinite(Cw)):
                # 添加到历史记录
                Cw_history.append(Cw)
                if len(Cw_history) > MAX_HISTORY:
                    Cw_history.pop(0)
                
                # 计算平滑后的 Cw（使用最近10帧的中位数）
                Cw_smooth = np.median(np.array(Cw_history), axis=0)
                
                # 绘制检测到的 marker
                cv2.aruco.drawDetectedMarkers(display_frame, [corners[0]], ids[0:1])
                
                # 绘制坐标轴
                cv2.drawFrameAxes(display_frame, K, dist, rvec, tvec, WORLD_MARKER_SIZE_M * 0.5)
                
                # 显示信息
                info_lines = [
                    f"Marker {WORLD_MARKER_ID} detected",
                    f"",
                    f"Marker Center in Camera Frame (tvec):",
                    f"  X: {tvec[0,0]*100:+7.2f} cm  (right+)",
                    f"  Y: {tvec[1,0]*100:+7.2f} cm  (down+)",
                    f"  Z: {tvec[2,0]*100:+7.2f} cm  (forward+)",
                    f"",
                    f"Camera Position in Marker Frame (Cw):",
                    f"  X: {Cw_smooth[0]*100:+7.2f} cm",
                    f"  Y: {Cw_smooth[1]*100:+7.2f} cm",
                    f"  Z: {Cw_smooth[2]*100:+7.2f} cm",
                    f"",
                    f"Distance: {np.linalg.norm(tvec)*100:.2f} cm",
                ]
                
                # 绘制文本（带黑色背景）
                y_offset = 30
                for line in info_lines:
                    # 获取文本大小
                    (text_width, text_height), _ = cv2.getTextSize(
                        line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
                    )
                    # 绘制背景矩形
                    cv2.rectangle(
                        display_frame,
                        (5, y_offset - text_height - 5),
                        (15 + text_width, y_offset + 5),
                        (0, 0, 0),
                        -1
                    )
                    # 绘制文本
                    cv2.putText(
                        display_frame, line, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1
                    )
                    y_offset += 25
                
                # 控制台输出
                print(f"\rtvec=[{tvec[0,0]*100:+6.1f}, {tvec[1,0]*100:+6.1f}, {tvec[2,0]*100:+6.1f}]cm | "
                      f"Cw=[{Cw_smooth[0]*100:+6.1f}, {Cw_smooth[1]*100:+6.1f}, {Cw_smooth[2]*100:+6.1f}]cm", end='')
            
            else:
                # Cw 包含无效值
                cv2.putText(
                    display_frame, "Invalid Cw (NaN/Inf)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )
        
        else:
            # 未检测到 marker
            Cw_history.clear()  # 清空历史
            cv2.putText(
                display_frame, f"Marker {WORLD_MARKER_ID} NOT DETECTED", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )
            print("\rWaiting for marker...      ", end='')
        
        # 显示图像
        cv2.imshow(WINDOW_NAME, display_frame)
        
        # 按 'q' 退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    # 清理
    print("\n\n[INFO] Shutting down...")
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done!")


if __name__ == "__main__":
    main()
