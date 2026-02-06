import cv2
import numpy as np
from utils_demo import open_camera, read_frame, make_aruco_detector, detect_markers

# =========================
# 配置
# =========================
CAM_INDEX = 2
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"   # 如果识别不稳定，试试 "DICT_4X4_50"
WINDOW_NAME = "aruco_check"

# 可选：如果你只想看检测，不需要内参
SHOW_FPS = True


def main():
    print("[INFO] OpenCV version:", cv2.__version__)
    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    t_prev = cv2.getTickCount()
    fps = 0.0

    while True:
        frame = read_frame(cap)
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)

        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            ids_flat = ids.flatten().tolist()
            cv2.putText(frame, f"IDs: {ids_flat}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No marker detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if SHOW_FPS:
            t_now = cv2.getTickCount()
            dt = (t_now - t_prev) / cv2.getTickFrequency()
            if dt > 1e-6:
                fps = 1.0 / dt
            t_prev = t_now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
