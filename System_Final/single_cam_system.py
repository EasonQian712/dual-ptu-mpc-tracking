# single_cam_system.py
import time
import numpy as np
import cv2
import cv2.aruco as aruco
from scipy.spatial.transform import Rotation as R
import torch    # <-- 新增：用于选择 GPU / CPU

from common.cv2_helper_functions import undistort_image, rescale_intrinsics, filter_markers
from common.wifi_functions import wifi
from common.control_functions4 import compute_slider_dx, compute_delta_angle2

from ultralytics import YOLO
import open3d as o3d

# ========================== 基本设置 ==========================

use_low_res = True        # False: 448x448, True: 224x224
use_metric_depth = False   # True: 用 metric depth 模型
allowed_markers = [31]    # 只跟踪 ID=31 的 ArUco
test_without_tcp = False   # 如果想只看视觉，不连 Arduino，就改成 True

# 选择全局 device：优先用 GPU
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Global torch device = {TORCH_DEVICE}")

# YOLO 实例分割模型（确保权重文件 yolo11n-seg.pt 在当前目录或能联网自动下载）
model = YOLO("yolo11n-seg.pt")
# 把 YOLO 模型搬到 GPU/CPU
model.to(TORCH_DEVICE)
print("[INFO] YOLO initiated.")
print(f"[INFO] YOLO running on: {model.device}")

# 只用一台相机（原来的左相机）
cam_index = 2   # 如果打开的是笔记本自带摄像头，就改成 0 或别的 index 试试

# 原始分辨率（你标定用的是 640x480）
W_orig, H_orig = 640, 480
if use_low_res:
    W_new, H_new = 224, 224
else:
    W_new, H_new = 448, 448

scale_x = W_new / W_orig
scale_y = H_new / H_orig

# ArUco 标定板边长（单位：米）
marker_length = 0.075  # 7.2 cm

# ============ 相机1的内参 / 畸变（这里用原作者的，你可以换成自己的标定结果） ============
#K1 = np.array([
#    [417.43362772826947,    0.,         335.55448611087127],
#    [  0.,         420.133464133327, 249.97941163333422],
#    [  0.,           0.,           1.        ]
#])
K1 = np.array([
    [391.10796630211536,   0.0,   314.711428790038],
    [0.0,    392.77400827397474,  211.21559793997724],
    [0.,           0.,           1.        ],
])
#D1 = np.array([-0.4103794041754004,  0.3053363578652487, 0.002197314014876385,
#               0.0018599586331731071, -0.15146903558859443])
D1 = np.array([-0.3638570380515595, 0.14621736784848863, 0.006432607921762189,
                0.005705616304315266, -0.019861423686488442])

# ========================== 深度模型 ==========================

if use_metric_depth:
    from common.depth_estimation_model2_metric_self16 import DepthEstimationModel
else:
    from common.depth_estimation_model2 import DepthEstimationModel
# 这里假设 DepthEstimationModel 内部用 torch.cuda.is_available() 自己决定 device
depth_estimator = DepthEstimationModel()

# ========================== ArUco 检测器 ==========================

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

# ========================== Arduino / TCP ==========================

# arduino = wifi()
if not test_without_tcp:
    # 从 Arduino 读取当前 PTU 的初始角度
    arduino = wifi()
    initial_angles = arduino.get_initial_angles()
else:
    # 不连板子时，用虚拟初始角度
    arduino = None
    initial_angles = {"pan1": 0, "tilt1": 0}

current_pan1 = initial_angles["pan2"]
current_tilt1 = initial_angles["tilt2"]

# 滑台设置（只用 slider1）
current_slider1 = 0.0               # 当前 slider1 位置（米）
slider_range1 = [-0.18, 0.0]        # slider1 机械范围
desired_angle = 30                 # 期望朝向角（deg）

epsilon = 1e-6

# solvePnP 用到的 ArUco 3D 角点
obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],  # top-left
    [ marker_length / 2,  marker_length / 2, 0],  # top-right
    [ marker_length / 2, -marker_length / 2, 0],  # bottom-right
    [-marker_length / 2, -marker_length / 2, 0]   # bottom-left
], dtype=np.float32)

# ========================== 一些工具函数 ==========================

def pose_to_matrix(rvec, tvec):
    """rvec, tvec -> 4x4 齐次变换矩阵"""
    rvec = np.asarray(rvec).reshape(3, 1)
    tvec = np.asarray(tvec).reshape(3, 1)
    Rm, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = tvec.flatten()
    return T

def get_depth_at_marker(depth_map, corners):
    """给定 depth_map 和某个 marker 的 4 个角点，返回中心像素的深度值和像素坐标"""
    center = np.mean(corners[0], axis=0).astype(int)  # (x,y)
    return depth_map[center[1], center[0]], center

def scaling_function(midas_depth_map, midas_depth, aruco_depth):
    """用 ArUco 的真实深度作为 anchor，对 MiDaS 的相对深度做分段线性标定"""
    if len(aruco_depth) == 0:
        print("[WARN] No anchor points provided. Returning original MiDaS map.")
        return midas_depth_map.copy()
    elif len(aruco_depth) == 1:
        scale = aruco_depth[0] / midas_depth[0]
        print(f"[WARN] One anchor point found. Applying uniform scaling: {scale:.3f}")
        return midas_depth_map * scale

    midas_depth = np.array(midas_depth)
    aruco_depth = np.array(aruco_depth)

    mask = (np.isfinite(midas_depth)) & (np.isfinite(aruco_depth)) \
           & (midas_depth > epsilon) & (aruco_depth > 0)
    midas_depth = midas_depth[mask]
    aruco_depth = aruco_depth[mask]

    if len(midas_depth) == 0:
        print("[WARN] All anchor points invalid. Returning original MiDaS map.")
        return midas_depth_map.copy()

    sorted_indices = np.argsort(midas_depth)
    midas_depth = midas_depth[sorted_indices]
    aruco_depth = aruco_depth[sorted_indices]

    scaled_map = np.full_like(midas_depth_map, np.nan, dtype=np.float32)
    flat_map = midas_depth_map.flatten()
    valid_pixels = np.isfinite(flat_map)

    for i in range(len(midas_depth) - 1):
        d0, d1 = midas_depth[i], midas_depth[i + 1]
        z0, z1 = aruco_depth[i], aruco_depth[i + 1]
        a = (z1 - z0) / (d1 - d0)
        b = z0 - a * d0
        seg_mask = (flat_map >= d0) & (flat_map < d1) & valid_pixels
        scaled_map.flat[seg_mask] = a * flat_map[seg_mask] + b

    low_mask = (flat_map < midas_depth[0]) & valid_pixels
    scale_low = aruco_depth[0] / midas_depth[0]
    scaled_map.flat[low_mask] = flat_map[low_mask] * scale_low

    high_mask = (flat_map >= midas_depth[-1]) & valid_pixels
    scale_high = aruco_depth[-1] / midas_depth[-1]
    scaled_map.flat[high_mask] = flat_map[high_mask] * scale_high

    return scaled_map

def calculate_iou(boxA, boxB):
    """两框 IoU 计算，box = [x1,y1,x2,y2]"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = inter_area / float(boxA_area + boxB_area - inter_area + 1e-6)
    return iou

# ========================== 主程序 ==========================

if __name__ == "__main__":

    last_detection1 = None
    last_mask1 = None

    cap1 = cv2.VideoCapture(cam_index)
    if not cap1.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {cam_index}\033[0m")
        exit(1)

    adjusted_depth_map1 = None

    # 点云 & 可视化
    pointcloud1 = o3d.geometry.PointCloud()
    print("[INFO] Initialising visualizer for camera 1...")
    vis1 = o3d.visualization.Visualizer()
    vis1.create_window("Pointcloud camera 1")
    vis1.get_render_option().background_color = np.array([0, 0, 0])
    vis1.get_render_option().point_size = 2
    vis1.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame())
    once1 = False
    print("[INFO] Visualizer initialised for camera 1.")

    try:
        while True:
            # ====== 采图 ======
            loop_start_time1 = time.time()
            ret, frame1 = cap1.read()
            if not ret:
                print("[ERROR] Failed to grab frame from camera 1.")
                break

            # ====== ArUco 检测 ======
            centers1 = []
            midas_depth = []
            aruco_depth = []

            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            corners1, ids1, rejected1 = detector.detectMarkers(gray1)

            if ids1 is not None:
                ids1, corners1 = filter_markers(ids1, corners1, allowed_markers)

            if ids1 is not None and len(ids1) > 0:
                # 这里只用第一个检测到的允许 marker（例如 ID=31）
                marker_corners = corners1[0]
                img_points = marker_corners[0].astype(np.float32)
                ret_pnp, rvec1, tvec1 = cv2.solvePnP(obj_points, img_points, K1, D1)
                rotation_matrix1, _ = cv2.Rodrigues(rvec1)
                R_y1 = R.from_matrix(rotation_matrix1).as_euler('xyz', degrees=True)[1]

                # ====== 基于 ArUco 的 PTU1 + slider1 控制 ======
                id1 = 2
                raw_delta_pan1 = compute_delta_angle2(tvec1[0, 0], tvec1[2, 0]) # tvec1[0, 0]为X坐标，表示左右偏移；tvec1[2, 0]为z坐标，前后距离
                raw_delta_tilt1 = compute_delta_angle2(tvec1[1, 0], tvec1[2, 0]) # tvec1[1,0]为y坐标，表示上下偏移

                slider_dx1, pan_compensation1 = compute_slider_dx(
                    tvec1, R_y1, raw_delta_pan1, desired_angle, current_slider1, slider_range1
                )
                current_slider1 += slider_dx1

                correction_pan1 = -0.6 * raw_delta_pan1
                correction_tilt1 = -0.6 * raw_delta_tilt1
                print(f"[INFO] ArUco PTU1 delta pan={correction_pan1:.3f}, tilt={correction_tilt1:.3f}")

                correction_pan1 += pan_compensation1
                print(f"[INFO] PTU1 pan with compensation={pan_compensation1:.3f} -> {correction_pan1:.3f}")

                current_pan1 += correction_pan1
                current_tilt1 += correction_tilt1

                if not test_without_tcp:
                    cmd = arduino.create_pan_tilt_command(id1, correction_pan1, correction_tilt1)
                    arduino.send_command(cmd)

                    if slider_dx1 != 0.0:
                        slider_dx_cm = float(slider_dx1 * 100.0)
                        cmd = arduino.create_translation_command(id1, slider_dx_cm)
                        arduino.send_command(cmd)

                print(f"[INFO] Current PTU1 angles: pan={current_pan1:.2f}, tilt={current_tilt1:.2f}")
                print(f"[INFO] Current slider1 position: {current_slider1:.3f} m")

            # ====== 去畸变 + 重采样 ======
            frame1, K1_new = undistort_image(frame1, K1, D1)
            print(f"[INFO] K1 before rescaling: fx={K1_new[0][0]}, fy={K1_new[1][1]}, "
                  f"cx={K1_new[0][2]}, cy={K1_new[1][2]}")

            K1_new = rescale_intrinsics(K1_new, (W_orig, H_orig), (W_new, H_new))
            print(f"[INFO] K1 after rescaling: fx={K1_new[0][0]}, fy={K1_new[1][1]}, "
                  f"cx={K1_new[0][2]}, cy={K1_new[1][2]}")

            frame1 = cv2.resize(frame1, (W_new, H_new))
            intrinsic1 = o3d.camera.PinholeCameraIntrinsic(
                width=W_new, height=H_new,
                fx=K1_new[0][0], fy=K1_new[1][1],
                cx=K1_new[0][2], cy=K1_new[1][2]
            )

            # ====== YOLO 目标检测 + 分割（只取 person 类：class 0） ======
            print(f"[DEBUG] frame1 shape = {frame1.shape}")
            results = model(frame1, classes=[0], imgsz=W_new, conf=0.7)[0]

            if len(results) == 0:
                print("\033[33m[WARN] No detections for camera 1.\033[0m")
                continue

            detection_info = []
            for i_det, (box, mask) in enumerate(zip(results.boxes.data, results.masks.data)):
                if len(box) == 6:
                    x1, y1, x2, y2, conf, cls = box[:6]
                    detection_info.append({
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "mask": mask,
                        "mask_index": i_det
                    })

            # 简单追踪：用 IoU 和上一帧对齐
            if last_detection1 is None:
                last_detection1 = detection_info[0]["bbox"]
                last_mask1 = detection_info[0]["mask"]
            else:
                best_iou = 0.0
                best_match = None
                for det in detection_info:
                    iou = calculate_iou(last_detection1, det["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_match = det

                if best_match is not None:
                    last_detection1 = best_match["bbox"]
                    last_mask1 = best_match["mask"]
                    print(f"[INFO] YOLO IoU match = {best_iou:.3f}")
                else:
                    print("\033[31m[ERROR] No suitable detection match found (IoU = 0)\033[0m")
                    last_detection1 = detection_info[0]["bbox"]
                    last_mask1 = detection_info[0]["mask"]

            x1, y1, x2, y2 = last_detection1
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            binary_mask1 = (last_mask1.cpu().numpy().astype("uint8")) * 255
            colored_mask1 = cv2.bitwise_and(frame1, frame1, mask=binary_mask1)

            # ====== 深度估计 ======
            pre_depth_time = time.time()
            depth_image1_pre_seg = depth_estimator.process_frame(frame=frame1)
            depth_image1 = np.where(binary_mask1 > 0, depth_image1_pre_seg, np.nan)
            depth_time = time.time() - pre_depth_time
            print(f"[TIME] Depth image created in {depth_time:.3f} s")

            if depth_image1.ndim == 3 and depth_image1.shape[2] == 3:
                depth_image1 = cv2.cvtColor(depth_image1, cv2.COLOR_BGR2GRAY)
                cv2.imshow("Depth 1", depth_image1)
                cv2.imshow("Depth 1 pre-segmentation", depth_image1_pre_seg)

            relative_depth_map1 = np.asarray(depth_image1, dtype=np.float32)
            if not use_metric_depth:
                relative_depth_map1 = 1.0 / (relative_depth_map1 + epsilon)
            print(f"[INFO] Depth map range: min={np.nanmin(depth_image1)}, max={np.nanmax(depth_image1)}")

            # ====== 用 ArUco 的真实深度对深度图做缩放标定 ======
            if ids1 is not None and len(ids1) > 0:
                print(f"ids1: {ids1}")
                print("[DEBUG] Creating adjusted depth map 1...")
                T_marker_cam1 = {}
                rvecs1 = []
                tvecs1 = []
                rescaled_corners1 = []

                for marker_corners in corners1:
                    scaled = marker_corners.copy()
                    scaled[0, :, 0] = marker_corners[0, :, 0] * scale_x
                    scaled[0, :, 1] = marker_corners[0, :, 1] * scale_y
                    rescaled_corners1.append(scaled)
                corners1 = rescaled_corners1

                for marker_id, marker_corners in zip(ids1.flatten(), corners1):
                    marker_mask = np.zeros_like(depth_image1, dtype=np.uint8)
                    rvecs1.append(rvec1)
                    tvecs1.append(tvec1)

                    cv2.fillPoly(marker_mask, [marker_corners.astype(np.int32)], 1)
                    depth_image1[marker_mask > 0] = depth_image1_pre_seg[marker_mask > 0]

                    depth1 = tvec1[2][0]
                    estimated_depth_point, center_px = get_depth_at_marker(relative_depth_map1, marker_corners)
                    print(f"Aruco depth point: {depth1:.3f} m for marker {marker_id}.")
                    scaling = depth1 / (estimated_depth_point + epsilon)
                    print(f"Scaling: {scaling:.3f}")

                    centers1.append(tuple(center_px))
                    midas_depth.append(float(estimated_depth_point))
                    aruco_depth.append(float(depth1))

                adjusted_depth_map1 = scaling_function(relative_depth_map1, midas_depth, aruco_depth)
                adjusted_depth_map1 = np.where(np.isnan(adjusted_depth_map1), 1.0, adjusted_depth_map1)

                for rvec1_tmp, tvec1_tmp, marker_id in zip(rvecs1, tvecs1, ids1.flatten()):
                    T1 = pose_to_matrix(rvec1_tmp, tvec1_tmp)
                    T_marker_cam1[marker_id] = T1
            else:
                adjusted_depth_map1 = relative_depth_map1

            cv2.imshow("ArUco Detection 1", frame1)

            # ====== 点云生成 ======
            pre_pc_time = time.time()
            adjusted_depth_map1 = np.asarray(adjusted_depth_map1, dtype=np.float32)
            depth_o3d = o3d.geometry.Image(adjusted_depth_map1)
            new_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1)
            print(f"[INFO] Point cloud generated with {len(new_pointcloud.points)} points.")

            pointcloud1.points = new_pointcloud.points
            pointcloud1.colors = new_pointcloud.colors

            pc_time = time.time() - pre_pc_time
            print(f"[TIME] pointcloud created in {pc_time:.3f} s")

            if len(pointcloud1.points) > 0:
                points = np.asarray(pointcloud1.points)
                fx, fy = intrinsic1.intrinsic_matrix[0, 0], intrinsic1.intrinsic_matrix[1, 1]
                cx_i, cy_i = intrinsic1.intrinsic_matrix[0, 2], intrinsic1.intrinsic_matrix[1, 2]

                rgb_image_normalized = np.asarray(colored_mask1, dtype=np.float32) / 255.0
                cv2.circle(rgb_image_normalized, (center_x, center_y), radius=5,
                           color=(0, 0, 255), thickness=-1)
                cv2.imshow("rgb_image_normalized", rgb_image_normalized)
                cv2.waitKey(1)

                u = (points[:, 0] * fx / points[:, 2] + cx_i).astype(int)
                v = (points[:, 1] * fy / points[:, 2] + cy_i).astype(int)

                if rgb_image_normalized is not None:
                    h, w = rgb_image_normalized.shape[:2]
                    valid_mask = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                    u, v, points = u[valid_mask], v[valid_mask], points[valid_mask]
                else:
                    print("\033[33m[WARN] rgb_image_normalized is None.\033[0m")

                colors = colored_mask1[v, u] / 255.0
                print(f"[INFO] Original pointcloud 1 has {len(points)} points.")
                pc_mask = ~np.all(colors == [0, 0, 0], axis=1)
                pointcloud1.colors = o3d.utility.Vector3dVector(colors[pc_mask])
                pointcloud1.points = o3d.utility.Vector3dVector(points[pc_mask])
                print(f"[INFO] Number of points 1 remaining {len(pointcloud1.points)}")

                # Open3D 坐标系变换
                pointcloud1.transform([[1, 0, 0, 0],
                                       [0, -1, 0, 0],
                                       [0, 0, -1, 0],
                                       [0, 0, 0, 1]])
                print("[INFO] Pointcloud 1 updated.")

                if not once1:
                    vis1.add_geometry(pointcloud1)
                    vis1.reset_view_point(True)
                    vis1.poll_events()
                    vis1.update_renderer()
                    once1 = True
                    print("[INFO] Visualizer 1 view reset.")
                else:
                    vis1.update_geometry(pointcloud1)
                    vis1.poll_events()
                    vis1.update_renderer()
                    print("[INFO] Visualizer 1 updated.")
            else:
                print("\033[33m[WARN] New point cloud is empty. Skipping visualization update.\033[0m")

            loop_time = time.time() - loop_start_time1
            print(f"[TIME] Loop took {loop_time:.3f} s\n")

    except KeyboardInterrupt:
        print("[INFO] Shutting down...")
    finally:
        cap1.release()
        cv2.destroyAllWindows()
        if 'vis1' in locals():
            vis1.destroy_window()
        if not test_without_tcp:
            arduino.close()
        print("[INFO] Shutdown completed.")
