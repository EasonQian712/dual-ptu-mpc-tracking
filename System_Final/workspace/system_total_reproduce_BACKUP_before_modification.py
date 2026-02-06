import sys
from pathlib import Path

# Add parent directory to Python path to find 'common' module
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

import numpy as np
import cv2
import cv2.aruco as aruco
import time
from ultralytics import YOLO
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from common.open3d_helper_functions import (
    create_camera_frame, create_marker_frame,
    pixel_to_3d, compute_svd_transform,
    create_corner_pointcloud, apply_transform
)
from common.cv2_helper_functions import undistort_image, rescale_intrinsics, filter_markers
from common.wifi_functions import wifi
from common.control_functions4 import compute_slider_dx, compute_delta_angle2

# =========================
# General settings
# =========================
use_low_res = False
SVD_registration = False
use_metric_depth = False  # False avoids OpenVINO dependency in your project
allowed_markers = [7]
test_without_tcp = False

model = YOLO("yolo11n-seg.pt")
CAP_BACKEND = cv2.CAP_DSHOW
cam_index_L = 2
cam_index_R = 1

debug_overlap_image = False
debug_aruco_image = False
debug_image_SVD = False
save_pointclouds = True
pcd_i = 0

W_orig, H_orig = 640, 480
W_new, H_new = (224, 224) if use_low_res else (448, 448)

# Marker size in meters
marker_length = 0.1

# Intrinsics
K1 = np.array([[528.5503037053345, 0.0, 316.5128483938095],
               [0.0, 531.0345668537574, 281.421041756765],
               [0.0, 0.0, 1.0]], dtype=np.float32)
D1 = np.array([-0.48891402227183073, 0.28033648936927885, -0.011431478390840596,
               0.006541032337104416, -0.0958998359161786], dtype=np.float32)

K2 = np.array([[457.5087232485127, 0.0, 330.18837043177524],
               [0.0, 460.1077749133046, 251.00517919303903],
               [0.0, 0.0, 1.0]], dtype=np.float32)
D2 = np.array([-0.41900551209926806, 0.24653875636628134, -0.002592209203641203,
               -0.0005699026089182314, -0.0924671629323123], dtype=np.float32)

if use_metric_depth is True:
    from common.depth_estimation_model2_metric_self16 import DepthEstimationModel
else:
    from common.depth_estimation_model2 import DepthEstimationModel

# ArUco settings
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

# Wifi
arduino = wifi()
if test_without_tcp is False:
    initial_angles = arduino.get_initial_angles()
else:
    initial_angles = {"pan1": 0, "tilt1": 0, "pan2": 0, "tilt2": 0}

current_pan1 = initial_angles["pan1"]
current_tilt1 = initial_angles["tilt1"]
current_pan2 = initial_angles["pan2"]
current_tilt2 = initial_angles["tilt2"]

# Slider control
current_slider1 = 0.0
current_slider2 = 0.0
slider_range1 = [-0.18, 0.0]
slider_range2 = [0.0, 0.18]
desired_angle = -30
desired_angle2 = 30

epsilon = 1e-6

# solvePnP object points (marker frame)
obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],
    [ marker_length / 2,  marker_length / 2, 0],
    [ marker_length / 2, -marker_length / 2, 0],
    [-marker_length / 2, -marker_length / 2, 0]
], dtype=np.float32)


# =========================
# Helper functions
# =========================
def pose_to_matrix(rvec, tvec):
    """Convert rvec/tvec to 4x4 homogeneous matrix (marker->camera, OpenCV convention)."""
    rvec = np.asarray(rvec, dtype=np.float32).reshape(3, 1)
    tvec = np.asarray(tvec, dtype=np.float32).reshape(3, 1)
    Rm, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rm
    T[:3, 3] = tvec.flatten()
    return T


def depth_median_in_polygon(depth_map, marker_corners):
    """
    depth_map: HxW float (can contain NaN)
    marker_corners: (1,4,2) float in SAME pixel coords as depth_map
    """
    poly = marker_corners[0].astype(np.int32)
    m = np.zeros(depth_map.shape[:2], dtype=np.uint8)
    cv2.fillPoly(m, [poly], 1)
    vals = depth_map[(m > 0) & np.isfinite(depth_map)]
    if vals.size == 0:
        return np.nan
    return float(np.median(vals))


def scaling_function(midas_depth_map, midas_depth, aruco_depth, eps=1e-6):
    """Piecewise-linear map from MiDaS relative depth to metric depth (meters) using anchor pairs."""
    if len(aruco_depth) == 0:
        print("[WARN] No anchor points provided. Returning original MiDaS map.")
        return midas_depth_map.copy()

    midas_depth = np.asarray(midas_depth, dtype=np.float32)
    aruco_depth = np.asarray(aruco_depth, dtype=np.float32)

    # Filter invalid anchors
    mask = np.isfinite(midas_depth) & np.isfinite(aruco_depth) & (midas_depth > eps) & (aruco_depth > 0)
    midas_depth = midas_depth[mask]
    aruco_depth = aruco_depth[mask]

    if midas_depth.size == 0:
        print("[WARN] All anchor points invalid. Returning original MiDaS map.")
        return midas_depth_map.copy()

    if midas_depth.size == 1:
        scale = float(aruco_depth[0] / (midas_depth[0] + eps))
        print(f"[WARN] One anchor point found. Applying uniform scaling: {scale:.3f}")
        return midas_depth_map * scale

    # Sort by MiDaS depth
    idx = np.argsort(midas_depth)
    midas_depth = midas_depth[idx]
    aruco_depth = aruco_depth[idx]

    flat = midas_depth_map.flatten()
    out = np.full_like(flat, np.nan, dtype=np.float32)
    valid_pix = np.isfinite(flat) & (flat > eps)

    # Segments
    for i in range(len(midas_depth) - 1):
        d0, d1 = float(midas_depth[i]), float(midas_depth[i + 1])
        z0, z1 = float(aruco_depth[i]), float(aruco_depth[i + 1])
        den = (d1 - d0)
        if abs(den) < 1e-9:
            continue
        a = (z1 - z0) / den
        b = z0 - a * d0
        seg = (flat >= d0) & (flat < d1) & valid_pix
        out[seg] = a * flat[seg] + b

    # Outside bounds (scale extrapolation)
    low = (flat < midas_depth[0]) & valid_pix
    high = (flat >= midas_depth[-1]) & valid_pix
    out[low] = flat[low] * float(aruco_depth[0] / (midas_depth[0] + eps))
    out[high] = flat[high] * float(aruco_depth[-1] / (midas_depth[-1] + eps))

    return out.reshape(midas_depth_map.shape)


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    boxA_area = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
    boxB_area = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
    return inter_area / float(boxA_area + boxB_area - inter_area + 1e-6)


def run_yolo_person_mask(frame_bgr, last_detection, last_mask, conf=0.7, imgsz=448):
    """
    Returns:
      ok, binary_mask(0/255 uint8), colored_mask(BGR), last_detection, last_mask, (center_x, center_y)
    """
    results = model(frame_bgr, classes=[0], imgsz=imgsz, conf=conf)[0]
    if results is None or len(results) == 0 or results.masks is None:
        return False, None, None, last_detection, last_mask, None

    detection_info = []
    for i, (box, mask) in enumerate(zip(results.boxes.data, results.masks.data)):
        if len(box) < 6:
            continue
        x1, y1, x2, y2, confv, cls = box[:6]
        detection_info.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "mask": mask,
            "mask_index": i
        })

    if len(detection_info) == 0:
        return False, None, None, last_detection, last_mask, None

    # init
    if last_detection is None:
        best = detection_info[0]
    else:
        best_iou = 0.0
        best = detection_info[0]
        for det in detection_info:
            iou = calculate_iou(last_detection, det["bbox"])
            if iou > best_iou:
                best_iou = iou
                best = det

    last_detection = best["bbox"]
    last_mask = best["mask"]

    binary_mask = (last_mask.cpu().numpy().astype(np.uint8)) * 255
    colored_mask = cv2.bitwise_and(frame_bgr, frame_bgr, mask=binary_mask)

    x1, y1, x2, y2 = last_detection
    center_x = int((x1 + x2) * 0.5)
    center_y = int((y1 + y2) * 0.5)

    return True, binary_mask, colored_mask, last_detection, last_mask, (center_x, center_y)


def ensure_gray_depth(depth_img):
    """DepthEstimationModel may return 3-channel; convert to gray float32."""
    d = depth_img
    if d is None:
        return None
    if isinstance(d, np.ndarray) and d.ndim == 3 and d.shape[2] == 3:
        d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    return np.asarray(d, dtype=np.float32)


def build_pointcloud_rgbd(color_bgr, depth_m, intrinsic):
    """
    color_bgr: HxWx3 uint8
    depth_m:   HxW float32, meters, invalid=0
    """
    # Open3D wants RGB
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    color_o3d = o3d.geometry.Image(color_rgb)
    depth_o3d = o3d.geometry.Image(depth_m.astype(np.float32))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, depth_o3d,
        depth_scale=1.0,       # IMPORTANT: depth is already "meters-ish"
        depth_trunc=5.0,
        convert_rgb_to_intensity=False
    )
    pc = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)

    # Remove pure-black points (background)
    if len(pc.points) > 0 and len(pc.colors) == len(pc.points):
        cols = np.asarray(pc.colors)
        keep = ~np.all(cols == 0.0, axis=1)
        pc = pc.select_by_index(np.where(keep)[0])

    return pc


# =========================
# Main
# =========================
if __name__ == '__main__':
    last_detection1 = None
    last_detection2 = None
    last_mask1 = None
    last_mask2 = None

    cap1 = cv2.VideoCapture(cam_index_L, CAP_BACKEND)
    cap2 = cv2.VideoCapture(cam_index_R, CAP_BACKEND)
    if not cap1.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {cam_index_L}\033[0m")
        sys.exit(1)
    if not cap2.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {cam_index_R}\033[0m")
        sys.exit(1)

    print("[INFO] YOLO initiated.")
    print(f"[INFO] YOLO running on: {model.device}")

    depth_estimator = DepthEstimationModel()

    # Visualizers
    pointcloud1 = o3d.geometry.PointCloud()
    pointcloud2 = o3d.geometry.PointCloud()
    pointcloud_merged = o3d.geometry.PointCloud()

    vis1 = o3d.visualization.Visualizer()
    vis1.create_window("Pointcloud camera 1")
    vis1.get_render_option().background_color = np.array([0, 0, 0])
    vis1.get_render_option().point_size = 2
    vis1.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame())
    once1 = False

    vis2 = o3d.visualization.Visualizer()
    vis2.create_window("Pointcloud camera 2")
    vis2.get_render_option().background_color = np.array([0, 0, 0])
    vis2.get_render_option().point_size = 2
    vis2.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame())
    once2 = False

    vis = o3d.visualization.Visualizer()
    vis.create_window("Merged pointcloud (marker/world frame)")
    vis.get_render_option().background_color = np.array([0, 0, 0])
    vis.get_render_option().point_size = 2
    once = False

    D_zero = np.zeros((5, 1), dtype=np.float32)

    try:
        # Control timing
        last_control_time = time.time()
        CONTROL_PERIOD = 0.1  # Send control commands every 100ms (10Hz)
        
        while True:
            loop_start = time.time()

            # =========================
            # Capture
            # =========================
            ret, frame1_raw = cap1.read()
            ret2, frame2_raw = cap2.read()
            if not ret or not ret2:
                break
            
            # =========================
            # A) CONTROL pose from RAW (640x480) + K,D
            # =========================
            ids1_ctrl, corners1_ctrl = None, None
            ids2_ctrl, corners2_ctrl = None, None
            pose1_ctrl = {}   # id -> (rvec, tvec, Ry)
            pose2_ctrl = {}

            gray1_raw = cv2.cvtColor(frame1_raw, cv2.COLOR_BGR2GRAY)
            corners1_ctrl, ids1_ctrl, _ = detector.detectMarkers(gray1_raw)
            if ids1_ctrl is not None:
                ids1_ctrl, corners1_ctrl = filter_markers(ids1_ctrl, corners1_ctrl, allowed_markers)
                for mid, mc in zip(ids1_ctrl.flatten(), corners1_ctrl):
                    ok, rvec, tvec = cv2.solvePnP(obj_points, mc[0].astype(np.float32), K1, D1)
                    if ok:
                        Ry = R.from_matrix(cv2.Rodrigues(rvec)[0]).as_euler('xyz', degrees=True)[1]
                        pose1_ctrl[int(mid)] = (rvec, tvec, Ry)

            gray2_raw = cv2.cvtColor(frame2_raw, cv2.COLOR_BGR2GRAY)
            corners2_ctrl, ids2_ctrl, _ = detector.detectMarkers(gray2_raw)
            if ids2_ctrl is not None:
                ids2_ctrl, corners2_ctrl = filter_markers(ids2_ctrl, corners2_ctrl, allowed_markers)
                for mid, mc in zip(ids2_ctrl.flatten(), corners2_ctrl):
                    ok, rvec, tvec = cv2.solvePnP(obj_points, mc[0].astype(np.float32), K2, D2)
                    if ok:
                        Ry = R.from_matrix(cv2.Rodrigues(rvec)[0]).as_euler('xyz', degrees=True)[1]
                        pose2_ctrl[int(mid)] = (rvec, tvec, Ry)
            
            # =========================
            # SEND CONTROL COMMANDS IMMEDIATELY (before heavy processing)
            # =========================
            current_time = time.time()
            if (current_time - last_control_time) >= CONTROL_PERIOD:
                mid_ctrl = allowed_markers[0]
                if (mid_ctrl in pose1_ctrl) and (mid_ctrl in pose2_ctrl):
                    # cam1
                    rvec1_c, tvec1_c, Ry1_c = pose1_ctrl[mid_ctrl]
                    raw_delta_pan1 = compute_delta_angle2(tvec1_c[0, 0], tvec1_c[2, 0])
                    raw_delta_tilt1 = compute_delta_angle2(tvec1_c[1, 0], tvec1_c[2, 0])
                    slider_dx1, pan_comp1 = compute_slider_dx(tvec1_c, Ry1_c, raw_delta_pan1, desired_angle,
                                                              current_slider1, slider_range1)
                    current_slider1 += slider_dx1
                    correction_pan1 = -0.6 * raw_delta_pan1 + pan_comp1
                    correction_tilt1 = -0.6 * raw_delta_tilt1
                    current_pan1 += correction_pan1
                    current_tilt1 += correction_tilt1

                    if not test_without_tcp:
                        cmd = arduino.create_pan_tilt_command(1, correction_pan1, correction_tilt1)
                        arduino.send_command(cmd)
                        if abs(slider_dx1) > 0.005:  # Only move slider if change > 0.5cm
                            cmd = arduino.create_translation_command(1, float(slider_dx1 * 100.0))
                            arduino.send_command(cmd)

                    # cam2
                    rvec2_c, tvec2_c, Ry2_c = pose2_ctrl[mid_ctrl]
                    raw_delta_pan2 = compute_delta_angle2(tvec2_c[0, 0], tvec2_c[2, 0])
                    raw_delta_tilt2 = compute_delta_angle2(tvec2_c[1, 0], tvec2_c[2, 0])
                    slider_dx2, pan_comp2 = compute_slider_dx(tvec2_c, Ry2_c, raw_delta_pan2, desired_angle2,
                                                              current_slider2, slider_range2)
                    current_slider2 += slider_dx2
                    correction_pan2 = -0.6 * raw_delta_pan2 + pan_comp2
                    correction_tilt2 = -0.6 * raw_delta_tilt2
                    current_pan2 += correction_pan2
                    current_tilt2 += correction_tilt2

                    if not test_without_tcp:
                        cmd = arduino.create_pan_tilt_command(2, correction_pan2, correction_tilt2)
                        arduino.send_command(cmd)
                        if abs(slider_dx2) > 0.005:  # Only move slider if change > 0.5cm
                            cmd = arduino.create_translation_command(2, float(slider_dx2 * 100.0))
                            arduino.send_command(cmd)
                    
                    last_control_time = current_time
                    print(f"[CTRL] Pan1:{correction_pan1:.2f} Tilt1:{correction_tilt1:.2f} | Pan2:{correction_pan2:.2f} Tilt2:{correction_tilt2:.2f}")

            # =========================
            # UNDISTORT + RESIZE FIRST  (FIX #3)
            # =========================
            frame1_u, K1_u = undistort_image(frame1_raw, K1, D1)
            frame2_u, K2_u = undistort_image(frame2_raw, K2, D2)

            frame1 = cv2.resize(frame1_u, (W_new, H_new))
            frame2 = cv2.resize(frame2_u, (W_new, H_new))

            K1_new = rescale_intrinsics(K1_u, (W_orig, H_orig), (W_new, H_new))
            K2_new = rescale_intrinsics(K2_u, (W_orig, H_orig), (W_new, H_new))

            intrinsic1 = o3d.camera.PinholeCameraIntrinsic(
                width=W_new, height=H_new,
                fx=float(K1_new[0, 0]), fy=float(K1_new[1, 1]),
                cx=float(K1_new[0, 2]), cy=float(K1_new[1, 2])
            )
            intrinsic2 = o3d.camera.PinholeCameraIntrinsic(
                width=W_new, height=H_new,
                fx=float(K2_new[0, 0]), fy=float(K2_new[1, 1]),
                cx=float(K2_new[0, 2]), cy=float(K2_new[1, 2])
            )

            # =========================
            # ARUCO DETECTION (ON SAME FRAME AS YOLO/DEPTH)  (FIX #3)
            # =========================
            ids1_rec, corners1_rec = None, None
            ids2_rec, corners2_rec = None, None
            
            corners1_rec, ids1_rec, _ = detector.detectMarkers(cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY))
            if ids1_rec is not None:
                ids1_rec, corners1_rec = filter_markers(ids1_rec, corners1_rec, allowed_markers)

            corners2_rec, ids2_rec, _ = detector.detectMarkers(cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY))
            if ids2_rec is not None:
                ids2_rec, corners2_rec = filter_markers(ids2_rec, corners2_rec, allowed_markers)
            
            # SolvePnP per marker (properly)
            T_cam_marker1_rec = {}
            pose1_rec = {}  # id -> (rvec,tvec,Ry)
            if ids1_rec is not None and len(ids1_rec) > 0:
                for mid, mc in zip(ids1_rec.flatten(), corners1_rec):
                    img_pts = mc[0].astype(np.float32)
                    ok, rvec, tvec = cv2.solvePnP(obj_points, img_pts, K1_new, D_zero)
                    if not ok:
                        continue
                    mid = int(mid)
                    T_cam_marker1_rec[mid] = pose_to_matrix(rvec, tvec)  # marker->cam
                    Ry = R.from_matrix(cv2.Rodrigues(rvec)[0]).as_euler('xyz', degrees=True)[1]
                    pose1_rec[mid] = (rvec, tvec, Ry)

            T_cam_marker2_rec = {}
            pose2_rec = {}
            if ids2_rec is not None and len(ids2_rec) > 0:
                for mid, mc in zip(ids2_rec.flatten(), corners2_rec):
                    img_pts = mc[0].astype(np.float32)
                    ok, rvec, tvec = cv2.solvePnP(obj_points, img_pts, K2_new, D_zero)
                    if not ok:
                        continue
                    mid = int(mid)
                    T_cam_marker2_rec[mid] = pose_to_matrix(rvec, tvec)
                    Ry = R.from_matrix(cv2.Rodrigues(rvec)[0]).as_euler('xyz', degrees=True)[1]
                    pose2_rec[mid] = (rvec, tvec, Ry)

            # =========================
            # YOLO + DEPTH + SCALING + POINTCLOUD (cam1)
            # =========================
            ok1, binmask1, colored1, last_detection1, last_mask1, center1 = run_yolo_person_mask(
                frame1, last_detection1, last_mask1, conf=0.7, imgsz=W_new
            )
            pc1_cam = None
            adjusted_depth_map1 = None

            if ok1:
                depth_pre1 = ensure_gray_depth(depth_estimator.process_frame(frame=frame1))
                if depth_pre1 is None:
                    ok1 = False
                else:
                    depth_masked1 = np.where(binmask1 > 0, depth_pre1, np.nan).astype(np.float32)

                    relative_full1 = depth_pre1.astype(np.float32)
                    relative_masked1 = depth_masked1.astype(np.float32)
                    if not use_metric_depth:
                        relative_full1 = 1.0 / (relative_full1 + epsilon)
                        relative_masked1 = 1.0 / (relative_masked1 + epsilon)

                    # anchors from marker polygon using FULL depth (avoid NaN from person mask)
                    midas_anchors1 = []
                    aruco_anchors1 = []
                    if ids1_rec is not None and len(ids1_rec) > 0:
                        for mid, mc in zip(ids1_rec.flatten(), corners1_rec):
                            mid = int(mid)
                            if mid not in pose1_rec:
                                continue
                            _, tvec, _ = pose1_rec[mid]
                            z_aruco = float(tvec[2, 0])  # meters
                            z_midas = depth_median_in_polygon(relative_full1, mc)
                            if np.isfinite(z_midas) and z_midas > epsilon and z_aruco > 0:
                                midas_anchors1.append(z_midas)
                                aruco_anchors1.append(z_aruco)

                    if len(aruco_anchors1) > 0:
                        adjusted_depth_map1 = scaling_function(relative_masked1, midas_anchors1, aruco_anchors1, eps=epsilon)
                    else:
                        adjusted_depth_map1 = relative_masked1

                    # IMPORTANT: invalid -> 0 (not 1.0)
                    adjusted_depth_map1 = np.where(np.isfinite(adjusted_depth_map1) & (adjusted_depth_map1 > 0),
                                                   adjusted_depth_map1, 0.0).astype(np.float32)

                    pc1_cam = build_pointcloud_rgbd(colored1, adjusted_depth_map1, intrinsic1)
                    pc1_cam = pc1_cam.voxel_down_sample(0.005) if len(pc1_cam.points) > 0 else pc1_cam

                    # update per-cam visualizer geometry object
                    pointcloud1.points = pc1_cam.points
                    pointcloud1.colors = pc1_cam.colors

                    if not once1:
                        vis1.add_geometry(pointcloud1)
                        vis1.reset_view_point(True)
                        once1 = True
                    vis1.update_geometry(pointcloud1)
                    vis1.poll_events()
                    vis1.update_renderer()

            # =========================
            # YOLO + DEPTH + SCALING + POINTCLOUD (cam2)
            # =========================
            ok2, binmask2, colored2, last_detection2, last_mask2, center2 = run_yolo_person_mask(
                frame2, last_detection2, last_mask2, conf=0.7, imgsz=W_new
            )
            pc2_cam = None
            adjusted_depth_map2 = None

            if ok2:
                depth_pre2 = ensure_gray_depth(depth_estimator.process_frame(frame=frame2))
                if depth_pre2 is None:
                    ok2 = False
                else:
                    depth_masked2 = np.where(binmask2 > 0, depth_pre2, np.nan).astype(np.float32)

                    relative_full2 = depth_pre2.astype(np.float32)
                    relative_masked2 = depth_masked2.astype(np.float32)
                    if not use_metric_depth:
                        relative_full2 = 1.0 / (relative_full2 + epsilon)
                        relative_masked2 = 1.0 / (relative_masked2 + epsilon)

                    midas_anchors2 = []
                    aruco_anchors2 = []
                    if ids2_rec is not None and len(ids2_rec) > 0:
                        for mid, mc in zip(ids2_rec.flatten(), corners2_rec):
                            mid = int(mid)
                            if mid not in pose2_rec:
                                continue
                            _, tvec, _ = pose2_rec[mid]
                            z_aruco = float(tvec[2, 0])
                            z_midas = depth_median_in_polygon(relative_full2, mc)
                            if np.isfinite(z_midas) and z_midas > epsilon and z_aruco > 0:
                                midas_anchors2.append(z_midas)
                                aruco_anchors2.append(z_aruco)

                    if len(aruco_anchors2) > 0:
                        adjusted_depth_map2 = scaling_function(relative_masked2, midas_anchors2, aruco_anchors2, eps=epsilon)
                    else:
                        adjusted_depth_map2 = relative_masked2

                    adjusted_depth_map2 = np.where(np.isfinite(adjusted_depth_map2) & (adjusted_depth_map2 > 0),
                                                   adjusted_depth_map2, 0.0).astype(np.float32)

                    pc2_cam = build_pointcloud_rgbd(colored2, adjusted_depth_map2, intrinsic2)
                    pc2_cam = pc2_cam.voxel_down_sample(0.005) if len(pc2_cam.points) > 0 else pc2_cam

                    pointcloud2.points = pc2_cam.points
                    pointcloud2.colors = pc2_cam.colors

                    if not once2:
                        vis2.add_geometry(pointcloud2)
                        vis2.reset_view_point(True)
                        once2 = True
                    vis2.update_geometry(pointcloud2)
                    vis2.poll_events()
                    vis2.update_renderer()

            # =========================
            # ALIGN + MERGE  (FIX #4: NO EARLY FLIP, COPY THEN TRANSFORM)
            # =========================
            if ok1 and ok2 and (pc1_cam is not None) and (pc2_cam is not None) and (ids1_rec is not None) and (ids2_rec is not None):
                common_ids = set(map(int, ids1_rec.flatten())).intersection(set(map(int, ids2_rec.flatten())))
            else:
                common_ids = set()

            if len(common_ids) > 0 and len(pointcloud1.points) > 0 and len(pointcloud2.points) > 0:
                marker_id = sorted(list(common_ids))[0]

                if (marker_id in T_cam_marker1_rec) and (marker_id in T_cam_marker2_rec):
                    # marker->cam, invert to get cam->marker (world)
                    T_marker_cam1 = np.linalg.inv(T_cam_marker1_rec[marker_id])
                    T_marker_cam2 = np.linalg.inv(T_cam_marker2_rec[marker_id])

                    # copy clouds so camera visualizers remain in camera frame
                    if hasattr(pointcloud1, "clone"):
                        pc1_world = pointcloud1.clone()
                        pc2_world = pointcloud2.clone()
                    else:
                        pc1_world = o3d.geometry.PointCloud(pointcloud1)
                        pc2_world = o3d.geometry.PointCloud(pointcloud2)

                    pc1_world.transform(T_marker_cam1)
                    pc2_world.transform(T_marker_cam2)

                    # (Optional) If you still want SVD registration, do it HERE on world clouds (not recommended with monocular depth)
                    if SVD_registration:
                        # use marker corners in pixel and depth to compute 3D corners (camera frame), then compute transform
                        # This is kept minimal; marker-based world transform already aligns.
                        pass

                    # merge in marker/world frame
                    merged = pc1_world + pc2_world
                    merged = merged.voxel_down_sample(0.005)

                    # Flip Y-axis to correct upside-down orientation
                    flip_transform = np.eye(4)
                    flip_transform[1, 1] = -1  # Flip Y-axis
                    merged.transform(flip_transform)

                    pointcloud_merged.points = merged.points
                    pointcloud_merged.colors = merged.colors

                    if not once:
                        vis.add_geometry(pointcloud_merged)
                        vis.reset_view_point(True)
                        once = True
                    vis.update_geometry(pointcloud_merged)
                    vis.poll_events()
                    vis.update_renderer()

                    # save merged pointcloud only
                    if save_pointclouds:
                        filename_merged = f"pointcloud_merged_{pcd_i:02d}.ply"
                        o3d.io.write_point_cloud(filename_merged, pointcloud_merged)
                        print(f"[INFO] Saved merged point cloud: {filename_merged}")
                        pcd_i += 1
                else:
                    print("[WARN] Common marker exists but pose dict missing entry.")
            else:
                # still update merged window (optional) or just warn
                if (ids1_rec is None) or (ids2_rec is None) or len(common_ids) == 0:
                    print("\033[33m[WARN] No common ArUco marker -> skip merge.\033[0m")
                elif (len(pointcloud1.points) == 0) or (len(pointcloud2.points) == 0):
                    print("\033[33m[WARN] One pointcloud empty -> skip merge.\033[0m")

            # =========================
            # Timing
            # =========================
            print(f"[TIME] Loop total: {time.time() - loop_start:.3f}s")

            # (optional) show debug images
            # cv2.imshow("cam1", frame1); cv2.imshow("cam2", frame2)
            cv2.waitKey(1)

    except KeyboardInterrupt:
        print("[INFO] Shutting down...")
    finally:
        cv2.destroyAllWindows()
        if vis is not None:
            vis.destroy_window()
        if vis1 is not None:
            vis1.destroy_window()
        if vis2 is not None:
            vis2.destroy_window()
        try:
            arduino.close()
        except Exception:
            pass
        print("[INFO] Shutdown completed.")
