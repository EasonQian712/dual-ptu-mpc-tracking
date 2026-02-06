import os
import numpy as np
import yaml
import cv2 as cv

from calib_only_extrinsic import (
    parse_calibration_settings_file,
    load_camera_intrinsics,
    check_calibration
)

if __name__ == "__main__":
    # 1. 读 YAML
    parse_calibration_settings_file("calibration_settings.yaml")

    # 2. 读内参
    cmtx0, dist0 = load_camera_intrinsics("camera_parameters/camera0_intrinsics.dat")
    cmtx1, dist1 = load_camera_intrinsics("camera_parameters/camera1_intrinsics.dat")

    # 3. 读外参（之前保存好的 camera0_rot_trans.dat / camera1_rot_trans.dat）
    def load_RT(path):
        R, T = [], []
        mode = None
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("R:"):
                    mode = "R"
                    continue
                if line.startswith("T:"):
                    mode = "T"
                    continue
                vals = list(map(float, line.split()))
                if mode == "R":
                    R.append(vals)
                elif mode == "T":
                    T.append(vals)
        return np.array(R, dtype=np.float32), np.array(T, dtype=np.float32)

    R0, T0 = load_RT("camera_parameters/camera0_rot_trans.dat")
    R1, T1 = load_RT("camera_parameters/camera1_rot_trans.dat")

    camera0_data = [cmtx0, dist0, R0, T0]
    camera1_data = [cmtx1, dist1, R1, T1]

    # 4. 只跑 check_calibration
    check_calibration("camera0", camera0_data, "camera1", camera1_data, _zshift=60.)
