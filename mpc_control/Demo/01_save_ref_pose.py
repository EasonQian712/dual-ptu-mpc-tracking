import cv2
import numpy as np
from utils_demo import (
    open_camera, read_frame,
    make_aruco_detector, detect_markers, find_marker_pose,
    rodrigues_to_R, make_T, invert_T, avg_rotation
)

# =========================
# 配置
# =========================
CAM_INDEX = 1
ARUCO_DICT_NAME = "DICT_ARUCO_ORIGINAL"

# 桌面固定的 world marker
WORLD_MARKER_ID = 31
WORLD_MARKER_SIZE_M = 0.072   # 7.2cm

# 相机内参文件（这一套用于当前相机）
INTRINSICS_NPZ = "right_intrinsics.npz"

# 输出的参考位姿文件
OUT_T_WC_REF = "T_WC_R_ref.npy"

# 采样平均（降低抖动）
N_SAMPLES = 30


def main():
    intr = np.load(INTRINSICS_NPZ)     # npz
    K = intr["K"].astype(np.float64)
    dist = intr["dist"].astype(np.float64).reshape(-1)


    cap = open_camera(CAM_INDEX, 640, 480)
    detector = make_aruco_detector(ARUCO_DICT_NAME)

    print("[INFO] Press 's' to save T_WC_ref (average of samples). Press 'q' to quit.")

    while True:
        frame = read_frame(cap)
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_markers(gray, detector)

        msg = "No marker"
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            rvec, tvec, _c = find_marker_pose(corners, ids, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
            if rvec is not None:
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, WORLD_MARKER_SIZE_M * 0.5)
                msg = f"World marker {WORLD_MARKER_ID} OK. Press 's' to save."
            else:
                msg = f"World marker {WORLD_MARKER_ID} NOT found."

        cv2.putText(frame, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("save_ref_pose", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if key == ord('s'):
            print("[INFO] Collecting samples... Keep the world marker visible and steady.")
            R_list = []
            t_list = []
            got = 0

            for _ in range(N_SAMPLES * 3):
                frame2 = read_frame(cap)
                if frame2 is None:
                    continue
                gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                corners2, ids2 = detect_markers(gray2, detector)
                rvec2, tvec2, _ = find_marker_pose(corners2, ids2, WORLD_MARKER_ID, K, dist, WORLD_MARKER_SIZE_M)
                if rvec2 is None:
                    continue
                R = rodrigues_to_R(rvec2)
                t = tvec2.reshape(3,)
                R_list.append(R)
                t_list.append(t)
                got += 1
                if got >= N_SAMPLES:
                    break

            if got < max(10, N_SAMPLES // 3):
                print("[WARN] Not enough valid samples. Please try again (marker must be clearly visible).")
                continue

            t_arr = np.array(t_list)
            t_med = np.median(t_arr, axis=0)
            R_avg = avg_rotation(R_list)

            # estimatePoseSingleMarkers gives T_CW (world->camera). We want T_WC (camera->world).
            T_CW = make_T(R_avg, t_med)
            T_WC = invert_T(T_CW)

            np.save(OUT_T_WC_REF, T_WC)
            print(f"[OK] Saved {OUT_T_WC_REF}")
            print("[INFO] T_WC_ref =\n", np.array_str(T_WC, precision=4, suppress_small=True))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
