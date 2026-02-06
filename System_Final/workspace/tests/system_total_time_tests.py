import numpy as np
import cv2
import cv2.aruco as aruco

from common.open3d_helper_functions import create_camera_frame, create_marker_frame, pixel_to_3d, compute_svd_transform, create_corner_pointcloud, apply_transform
from common.cv2_helper_functions import undistort_image, rescale_intrinsics, filter_markers, text_overlay_markers
from common.wifi_functions import wifi
from common.control_functions4 import compute_slider_dx, compute_delta_angle2
import time
from ultralytics import YOLO
import open3d as o3d

use_depth_anything = True
use_metric_depth = True
allowed_markers = [31] # Enter the aruco allowed id's

# parameters necessary for scaling from original frame marker corners to resized frame marker corners
W_orig, H_orig = 640, 480
#W_new, H_new = 448, 448
W_new, H_new = 224, 224


scale_x = W_new / W_orig
scale_y = H_new / H_orig


from common.depth_estimation_model2_metric_self16 import DepthEstimationModel

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

# Debug image flag
debug_image = False
debug_overlap_image = False 
debug_aruco_image = True
test = True

if test is False:
    arduino = wifi()
    initial_angles = arduino.get_initial_angles()
    current_pan1 = initial_angles["pan1"]
    current_tilt1 = initial_angles["tilt1"]
    current_pan2 = initial_angles["pan2"]
    current_tilt2 = initial_angles["tilt2"]
else:
    current_pan1 = 0
    current_tilt1 = 0
    current_pan2 = 0
    current_tilt2 = 0

# Initiate sliders at postion 0. 
current_slider1 = 0
current_slider2 = 0
slider_range1 = [-0.18, 0.0]
slider_range2 = [0.0, 0.18]


desired_angle = 30
desired_angle2 = -30

# Avoid division by zero
epsilon = 1e-6




# Black PTU tracker
K1 = np.array( [[430.0347491,    0.,         328.05038534],
    [  0.,         429.55207018, 255.43699665],
    [  0.,           0.,           1.        ]]) 

D1 = np.array([-3.98338570e-01,  2.24386891e-01, -3.72211839e-04, -1.56600033e-03, -8.11211055e-02])

# Red PTU tracker
K2 = np.array( [[448.52349954,   0.,         330.83512886],
    [  0.,         448.31653165, 244.11426237],
    [  0.,           0.,           1.,        ]]) 

D2 = np.array([-0.44348639,  0.28854942, -0.00124545, -0.00137335, -0.12836837])

# Marker size in meters
#marker_length = 0.03  # 3 cm in m
marker_length = 0.075  # 7.5 cm in m

# Necessary for solvePnP as in: https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html 
obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],  # top-left
    [ marker_length / 2,  marker_length / 2, 0],  # top-right
    [ marker_length / 2, -marker_length / 2, 0],  # bottom-right
    [-marker_length / 2, -marker_length / 2, 0]   # bottom-left
], dtype=np.float32)


def pose_to_matrix(rvec, tvec):
    rvec = np.asarray(rvec).reshape(3, 1)
    tvec = np.asarray(tvec).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T

def get_depth_at_marker(depth_map, corners):
    "" "Input midas depth map and marker corners. "
    "Output is the estimated midas depth at the center of the marker with the center of the marker. " ""
    center = np.mean(corners[0], axis=0).astype(int)
    return depth_map[center[1], center[0]], center

def scaling_function(midas_depth_map, midas_depth, aruco_depth):
    """ Based on the aruco anchor points, a depth scaling function is calculated which is linear over segments. """

    # Validate input
    if len(aruco_depth) == 0:
        print("[WARN] No anchor points provided. Returning original MiDaS map.")
        return midas_depth_map.copy()
    elif len(aruco_depth) == 1:
        scale = aruco_depth[0] / midas_depth[0]
        print(f"[WARN] One anchor point found. Applying uniform scaling: {scale:.3f}")
        return midas_depth_map * scale
    else:
        midas_depth = np.array(midas_depth)
        aruco_depth = np.array(aruco_depth)

        # Filter: remove NaNs, Infs, and outliers
        mask = (np.isfinite(midas_depth)) & (np.isfinite(aruco_depth)) & (midas_depth > epsilon) & (aruco_depth > 0)
        midas_depth = midas_depth[mask]
        aruco_depth = aruco_depth[mask]

        if len(midas_depth) == 0:
            print("[WARN] All anchor points invalid. Returning original MiDaS map.")
            return midas_depth_map.copy()

        # Sort anchors by MiDaS depth (important for interpolation logic)
        sorted_indices = np.argsort(midas_depth)
        midas_depth = midas_depth[sorted_indices]
        aruco_depth = aruco_depth[sorted_indices]

        # Compute piecewise linear scaling factors
        scaled_map = np.full_like(midas_depth_map, np.nan, dtype=np.float32)
        flat_map = midas_depth_map.flatten()
        valid_pixels = np.isfinite(flat_map)

        for i in range(len(midas_depth) - 1):
            d0, d1 = midas_depth[i], midas_depth[i + 1]
            z0, z1 = aruco_depth[i], aruco_depth[i + 1]

            # Linear scaling function: z = a * d + b
            a = (z1 - z0) / (d1 - d0)
            b = z0 - a * d0

            # Apply to pixels in this depth range
            mask = (flat_map >= d0) & (flat_map < d1) & valid_pixels
            scaled_map.flat[mask] = a * flat_map[mask] + b

        # Handle values outside anchor bounds
        # Below first anchor
        low_mask = flat_map < midas_depth[0] & valid_pixels
        scale_low = aruco_depth[0] / midas_depth[0]
        scaled_map.flat[low_mask] = flat_map[low_mask] * scale_low

        # Above last anchor
        high_mask = flat_map >= midas_depth[-1] & valid_pixels
        scale_high = aruco_depth[-1] / midas_depth[-1]
        scaled_map.flat[high_mask] = flat_map[high_mask] * scale_high

    return scaled_map


def calculate_iou(boxA, boxB):
    # boxA and boxB should be [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)  # Avoid division by zero
    return iou

def find_best_mask_iou(tracked_box, detection_info, iou_threshold=0.3):
    best_iou = 0
    best_index = None
    for det in detection_info:
        det_box = det['bbox']
        iou = calculate_iou(tracked_box, det_box)
        if iou > best_iou and iou > iou_threshold:
            best_iou = iou
            best_index = det['mask_index']
    return best_index

if __name__ == '__main__':
    highest_conf = 0.0
    best_box = None
    last_detection1 = None
    last_detection2 = None

    detections = []
    detection_info = []  # For IoU-matching

    cap1 = cv2.VideoCapture(1)
    cap2 = cv2.VideoCapture(0)
    if not cap1.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {0}\033[0m")

    if not cap2.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {1}\033[0m")

    #cap2 = cv2.VideoCapture(1)
    #if not cap2.isOpened():
    #    print(f"[ERROR] Could not open camera {1}")

    model = YOLO("yolo11n-seg.pt") 
    if model:
        print("[INFO] YOLO initiated.")
        #print("Torch version:", torch.__version__)
        #print("CUDA available:", torch.cuda.is_available())
        #print("CUDA version:", torch.version.cuda)
        #print("CuDNN version:", torch.backends.cudnn.version())
        #if torch.cuda.is_available():
        #    print("GPU found, try running YOLO on GPU.")
        #    #model.to("cuda")  # Move model to GPU
        #else: 
        #    print("\033[33m[WARN] No GPU found, running YOLO on CPU.\033[0m")

        print(f"[INFO] YOLO running on: {model.device}")

    depth_estimator = DepthEstimationModel()

    # Initialize visualizers
    pointcloud1 = o3d.geometry.PointCloud()
    pointcloud2 = o3d.geometry.PointCloud()
    pointcloud_merged = o3d.geometry.PointCloud()

    # Initiate the visualization for first camera. 
    #print("[INFO] Initialising visualizer for camera 1...")
    #vis1 = o3d.visualization.Visualizer()
    #vis1.create_window("Pointcloud camera 1")
    #vis1.get_render_option().background_color = np.array([0, 0, 0])  # RGB for black
    #vis1.get_render_option().point_size = 2
    #vis1.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame())
    #once1 = False
    #print("[INFO] Visualizer initialised for camera 1.")

    # Initiate the visualization for second camera. 
    #print("[INFO] Initialising visualizer for camera 2...")
    #vis2 = o3d.visualization.Visualizer()
    #vis2.create_window("Pointcloud camera 2")
    #vis2.get_render_option().background_color = np.array([0, 0, 0])  # RGB for black
    #vis2.get_render_option().point_size = 2
    #vis2.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame())
    #once2 = False
    #print("[INFO] Visualizer initialised for camera 2.")

    print("[INFO] Initialising visualizer for merged pointcloud...")
    vis = o3d.visualization.Visualizer()
    vis.create_window("Merged pointcloud")
    vis.get_render_option().background_color = np.array([0, 0, 0])  # RGB for black
    vis.get_render_option().point_size = 2
    once = False
    print("[INFO] Visualizer initialised for merged pointcloud.")


    D1_new = np.zeros((5, 1), dtype=np.float32)
    D2_new = np.zeros((5, 1), dtype=np.float32)


    try:
        while True:
            
            # Reset the lists
            centers1 = []
            midas_depth = [] 
            aruco_depth = []
            ids1 = None
            ids2 = None

            loop_start_time1 = time.time()

            # Capture frames (at semi the same time)
            ret, frame1 = cap1.read()
            if not ret:
                break
            between_captures_time = time.time()
            ret, frame2 = cap2.read()
            if not ret:
                break

            print(f"[TIME] Capture time of camera 1 {(between_captures_time - loop_start_time1)*1000} ms with frame two captured in {(time.time()-between_captures_time)*1000}ms.")
            
            original_frame1 = frame1
            original_frame2 = frame2


            pre_aruco_detection_time = time.time()

            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

            # Detect the markers
            corners1, ids1, rejected1 = detector.detectMarkers(gray1)
            if ids1 is not None:
                ids1, corners1 = filter_markers(ids1, corners1, allowed_markers)

            # Recheck if markers are none due to the deleted markers ending up with no markers left
            if ids1 is not None:
                T_marker_cam1 = {}
                # Draw the detected markers
                aruco.drawDetectedMarkers(frame1, corners1, ids1) # Draws the outline of the marker.
                
                for i in range(len(ids1)):
                    for marker_corners in corners1:
                        # Calculate pose for each marker
                        img_points = marker_corners[0].astype(np.float32)  # shape (4, 2)
                        # Solve PnP
                        ret, rvec1, tvec1 = cv2.solvePnP(obj_points, img_points, K1, D1)
                        # Draw axis for each marker
                        cv2.drawFrameAxes(frame1, K1, D1, rvec1, tvec1, 0.1)

                        # Draw text with the id and vectors on the image. 
                        frame1 = text_overlay_markers(frame1, ids1[i], corners1[i], rvec1, tvec1)

            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            # Detect the markers
            corners2, ids2, rejected2 = detector.detectMarkers(gray2)
            if ids2 is not None:
                ids2, corners2 = filter_markers(ids2, corners2, allowed_markers)

            # Recheck if markers are none due to the deleted markers ending up with no markers left
            if ids2 is not None:
                T_marker_cam2 = {}
                # Draw the detected markers
                aruco.drawDetectedMarkers(frame2, corners2, ids2) # Draws the outline of the marker.
                
                for i in range(len(ids2)):
                    for marker_corners in corners2:
                        # Calculate pose for each marker

                        img_points2 = marker_corners[0].astype(np.float32)  # shape (4, 2)

                        # Solve PnP
                        ret, rvec2, tvec2 = cv2.solvePnP(obj_points, img_points2, K2, D2)
                        #print(f"Rvec:{rvec}")
                        #print(f"Tvec:{tvec}")
                        R2, _ = cv2.Rodrigues(rvec2)
                        #print(f"Rotation matrix:{R2}")

                        ### Visualize aruco markers before inverting
                        # Draw axis for each marker
                        cv2.drawFrameAxes(frame2, K2, D2, rvec2, tvec2, 0.02)
                        # Draw text with the id and vectors on the image. 
                        frame2 = text_overlay_markers(frame2, ids2[i], corners2[i], rvec2, tvec2)

            print(f"[TIME] ArUco marker detection in {time.time() - pre_aruco_detection_time}.")
            pre_control_time = time.time()

            if ids1 is not None and ids2 is not None:
                id1 = int(1)
                # Compute PTU movement
                raw_delta_pan1 = compute_delta_angle2(tvec1[0,0], tvec1[2,0])
                raw_delta_tilt1 = compute_delta_angle2(tvec1[1,0], tvec1[2,0])
                # Compute slider movement
                slider_dx1, pan_compensation1 = compute_slider_dx(tvec1, rvec1, raw_delta_pan1, desired_angle, current_slider1 , slider_range1)
                # Update current slider
                current_slider1 = current_slider1 + slider_dx1
                # Controller output: how much to correct
                #correction_pan1 = pi_delta_pan1.update(raw_delta_pan1)
                #correction_tilt1 = pi_delta_tilt1.update(raw_delta_tilt1)
                # Simple proportional controller: 
                correction_pan1 = -0.6*raw_delta_pan1
                correction_tilt1 = -0.6*raw_delta_tilt1
                #print(f"[INFO] Delta PTU angles with ArUco method. Correction pan:{correction_pan1} Correction tilt: {correction_tilt1}")

                correction_pan1 = correction_pan1 + pan_compensation1 # Pan compenstaion before PI controller
                #print(f"[INFO] correction_pan with compensation {pan_compensation1} : The new delta pan. {correction_pan1}")

                current_pan1 += correction_pan1
                current_tilt1 += correction_tilt1

                delta_pan1 = float(correction_pan1)
                delta_tilt1 = float(correction_tilt1)
                if test is False:    
                    command = arduino.create_pan_tilt_command(id1, correction_pan1, correction_tilt1)
                    arduino.send_command(command)

                if slider_dx1 != 0.0:
                    slider_dx1 = float(slider_dx1*100) # From meters to cm for driver input
                    if test is False:
                        command = arduino.create_translation_command(id1, slider_dx1)
                        arduino.send_command(command)

                #print(f"[INFO] Current PTU angles. Pan: {current_pan1} Tilt: {current_tilt1}")
                #print(f"[INFO] Current slider: {current_slider1} ")


                ################# Second PTU tracker system.
                id2 = int(2)
                raw_delta_pan2 = compute_delta_angle2(tvec2[0,0], tvec2[2,0])
                raw_delta_tilt2 = compute_delta_angle2(tvec2[1,0], tvec2[2,0])
                #print(f"[INFO] Delta PTU angles with ArUco method. Raw delta pan:{raw_delta_pan2} Raw delta tilt: {raw_delta_tilt2}")

                # Compute slider movement
                slider_dx2, pan_compensation2 = compute_slider_dx(tvec2, rvec2, raw_delta_pan2, desired_angle2, current_slider2, slider_range2)

                # Update current slider
                current_slider2 = current_slider2 + slider_dx2

                # Controller output: how much to correct
                #correction_pan2 = pi_delta_pan2.update(raw_delta_pan2)
                #correction_tilt2 = pi_delta_tilt2.update(raw_delta_tilt2)
                # Simple proportional controller: 
                correction_pan2 = -0.6*raw_delta_pan2
                correction_tilt2 = -0.6*raw_delta_tilt2
                #print(f"[INFO] Delta PTU angles with ArUco method. Correction pan:{correction_pan2} Correction tilt: {correction_tilt2}")

                correction_pan2 = correction_pan2 + pan_compensation2 # Pan compenstaion before PI controller
                #print(f"[INFO] correction_pan with compensation {pan_compensation2} : The new delta pan. {correction_pan2}")

                current_pan2 += correction_pan2
                current_tilt2 += correction_tilt2

                delta_pan2 = float(correction_pan2)
                delta_tilt2 = float(correction_tilt2)

                if test is False:    
                    command = arduino.create_pan_tilt_command(id2, correction_pan2, correction_tilt2)
                    arduino.send_command(command)

                if slider_dx2 != 0.0:
                    slider_dx2 = float(slider_dx2*100) # From meters to cm for driver input
                    if test is False:
                        command = arduino.create_translation_command(id2, slider_dx2)
                        arduino.send_command(command)


            print(f"[TIME] Pose estimation control time  {(time.time() - pre_control_time) *1000} milliseconds.")
            pre_detection_time = time.time()

            #cv2.imshow("Distorted frame 1", frame1)
            #cv2.imshow("Distorted frame 2", frame2)

            frame1, K1_new = undistort_image(frame1, K1, D1)
            frame2, K2_new = undistort_image(frame2, K2, D2)
            
            #cv2.imshow("Undistorted frame 1", frame1)
            #cv2.imshow("Undistorted frame 2", frame2)

            #print(f"K1 before rescaling fx={K1_new[0][0]}, fy={K1_new[1][1]}, cx={K1_new[0][2]} , cy={K1_new[1][2]}")

            #K1_new = rescale_intrinsics(K1_new, (640, 480), (448, 448))
            #K2_new = rescale_intrinsics(K2_new, (640, 480), (448, 448))

            K1_new = rescale_intrinsics(K1_new, (640, 480), (224, 224))
            K2_new = rescale_intrinsics(K2_new, (640, 480), (224, 224))
            
            #print(f"K1 after rescalingfx={K1_new[0][0]}, fy={K1_new[1][1]}, cx={K1_new[0][2]} , cy={K1_new[1][2]}")

            #frame1 = cv2.resize(frame1, (448, 448))
            #frame2 = cv2.resize(frame2, (448, 448))

            frame1 = cv2.resize(frame1, (224, 224))
            frame2 = cv2.resize(frame2, (224, 224))

            #cv2.imshow("Resized frame 1", frame1)
            #cv2.imshow("Resized frame 2", frame2)


            #intrinsic1 = o3d.camera.PinholeCameraIntrinsic(width = 640, height = 480, fx=K1_new[0][0], fy=K1_new[1][1], cx=K1_new[0][2] , cy=K1_new[1][2])
            #intrinsic2 = o3d.camera.PinholeCameraIntrinsic(width = 640, height = 480, fx=K2_new[0][0], fy=K2_new[1][1], cx=K2_new[0][2] , cy=K2_new[1][2])
            #intrinsic1 = o3d.camera.PinholeCameraIntrinsic(width = 448, height = 448, fx=K1_new[0][0], fy=K1_new[1][1], cx=K1_new[0][2] , cy=K1_new[1][2])
            #intrinsic2 = o3d.camera.PinholeCameraIntrinsic(width = 448, height = 448, fx=K2_new[0][0], fy=K2_new[1][1], cx=K2_new[0][2] , cy=K2_new[1][2])
            intrinsic1 = o3d.camera.PinholeCameraIntrinsic(width = 224, height = 224, fx=K1_new[0][0], fy=K1_new[1][1], cx=K1_new[0][2] , cy=K1_new[1][2])
            intrinsic2 = o3d.camera.PinholeCameraIntrinsic(width = 224, height = 224, fx=K2_new[0][0], fy=K2_new[1][1], cx=K2_new[0][2] , cy=K2_new[1][2])
            
            # Detection on frame 1

            #frame1 = cv2.resize(frame1, (320, 320))
            print(f"Frame shape is {frame1.shape}")
            cam_id = 1

            #results = model(frame1, classes=[0], imgsz=320, conf=0.5)[0] # Run detection on frames
            #results = model(frame1, classes=[0],imgsz=448, conf=0.5)[0] # Run detection on frames
            results = model(frame1, classes=[0],imgsz=224, conf=0.5)[0] # Run detection on frames
            if len(results) == 0:
                print("\033[33m[WARN] No detections for camera 1. \033[0m")
            else:
                # Extract detections in the right format
                detections = []
                detection_info = []  # For IoU-matching
                for i, (box, mask) in enumerate(zip(results.boxes.data, results.masks.data)):
                    if len(box) == 6:
                        x1, y1, x2, y2, conf, cls = box[:6]
                        left = float(x1.item())
                        top = float(y1.item())
                        width = float(x2.item() - x1.item())
                        height = float(y2.item() - y1.item())
                        confidence = float(conf.item())
                        class_id = int(cls.item())
                        detection_info.append({
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "mask": mask,
                            "mask_index": i
                        })

                # Store the initial detection (the first frame of your object)
                if len(results) > 0 and last_detection1 is None:
                    last_detection1 = detection_info[0]["bbox"]  # Assume you are the first detection
                    last_mask1 = detection_info[0]["mask"]  # Store corresponding mask
                elif len(results) == 0: 
                    print("[WARN] No detection found in the first frame.")
                else:
                    # Find the best IoU match for the previous detection
                    best_iou = 0
                    best_match = None

                
                    for det in detection_info:
                        iou = calculate_iou(last_detection1, det["bbox"])
                        if iou > best_iou:  # Keep the detection with the highest IoU
                            best_iou = iou
                            best_match = det
                    if best_match is not None:
                        # If a match is found, update the bounding box and mask
                        if best_iou > 0.5:  # Threshold for IoU (can adjust depending on your scenario)
                            last_detection1 = best_match["bbox"]
                            last_mask1 = best_match["mask"]
                            print(f"[INFO] Found matching detection with IoU: {best_iou}")
                            # Apply the mask
                            binary_mask1 = (last_mask1.cpu().numpy().astype('uint8')) * 255
                            colored_mask1 = cv2.bitwise_and(frame1, frame1, mask=binary_mask1)
                        elif best_iou <= 0.5 and best_iou > 0.25 :
                            print(f"\033[33m[WARN] Found mediocre matching detection with IoU: {best_iou}\033[0m")
                            last_detection1 = best_match["bbox"]
                            last_mask1 = best_match["mask"]
                            # Apply the mask
                            binary_mask1 = (last_mask1.cpu().numpy().astype('uint8')) * 255
                            colored_mask1 = cv2.bitwise_and(frame1, frame1, mask=binary_mask1)
                        else: 
                            print(f"\033[31m[ERROR] Found bad matching detection with IoU: {best_iou}\033[0m")
                            last_detection1 = best_match["bbox"]
                            last_mask1 = best_match["mask"]
                            # Apply the mask
                            binary_mask1 = (last_mask1.cpu().numpy().astype('uint8')) * 255
                            colored_mask1 = cv2.bitwise_and(frame1, frame1, mask=binary_mask1)
                    else:
                        print("\033[31m[ERROR] No suitable detection match found (IoU = 0)\033[0m")

                        # Fallback: try to find a detection with similar size to the last one
                        if last_detection1 is not None:
                            last_width1 = last_detection1[2] - last_detection1[0]
                            last_height1 = last_detection1[3] - last_detection1[1]
                            last_area1 = last_width1 * last_height1

                            min_area_diff = float("inf")
                            size_match = None
                            for det in detection_info:
                                w = det["bbox"][2] - det["bbox"][0]
                                h = det["bbox"][3] - det["bbox"][1]
                                area = w * h
                                diff = abs(area - last_area1)
                                if diff < min_area_diff:
                                    min_area_diff = diff
                                    size_match = det

                            if size_match:
                                print("\033[34m[FALLBACK] Using size-based matching fallback\033[0m")
                                last_detection1 = size_match["bbox"]
                                last_mask1 = size_match["mask"]
                                binary_mask1 = (last_mask1.cpu().numpy().astype('uint8')) * 255
                                colored_mask1 = cv2.bitwise_and(frame1, frame1, mask=binary_mask1)

                    x1, y1, x2, y2 = last_detection1
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    print(f"[TIME] Detection 1 time: {time.time()-pre_detection_time}.")

                    pre_depth_time = time.time()
                    depth_image1_pre_seg = depth_estimator.process_frame(frame=frame1)
                    #depth_image1 = depth_estimator.process_frame(frame=colored_mask1)
                    #depth_image1 = cv2.bitwise_and(depth_image1, depth_image1, mask=binary_mask1)
                    depth_image1 = np.where(binary_mask1 > 0, depth_image1_pre_seg, np.nan)
                    current_time = time.time()
                    depth_time = current_time-pre_depth_time
                    print(f"[TIME] Depth image created in {depth_time} seconds after {current_time-loop_start_time1}.")
                    pre_depth_scaling_time = time.time()

                    
                    if len(depth_image1.shape) == 3 and depth_image1.shape[2] == 3:  # RGB to grayscale
                        depth_image1 = cv2.cvtColor(depth_image1, cv2.COLOR_BGR2GRAY)
                        #cv2.imshow('Depth 1', depth_image1)
                    #if use_depth_anything:
                        #cv2.imshow('Depth 1', depth_image1)
                    #relative_depth_map1 = depth_image1.astype(np.float32) / np.max(depth_image1) # Normalization
                    # Ensure Open3D-compatible format
                    #relative_depth_map1 = np.asarray(relative_depth_map1, dtype=np.float32)  # Must be float32 or uint16
                    relative_depth_map1 = np.asarray(depth_image1, dtype=np.float32)
                    if use_metric_depth is False:
                        relative_depth_map1 = 1.0 / (relative_depth_map1 + epsilon)
                    
                    
                    print(f"[INFO] Depth map range: min={np.min(depth_image1)}, max={np.max(depth_image1)}")
                    
                    print(f"ids1: {ids1}")
                    # Repeat the old ArUco segment, but now only with depth processing steps and without the actual detection. 
                    if ids1 is not None:
                        T_marker_cam1 = {}
                        rvecs1 = []
                        tvecs1 = []
                        rescaled_corners1 = []
                        for marker_corners in corners1:
                            scaled = marker_corners.copy()
                            scaled[0,:,0] = marker_corners[0,:,0] * scale_x
                            scaled[0,:,1] = marker_corners[0,:,1] * scale_y
                            rescaled_corners1.append(scaled)

                        corners1 = rescaled_corners1

                        for marker_id, marker_corners in zip(ids1.flatten(), corners1):
                            
                            marker_mask = np.zeros_like(depth_image1, dtype=np.uint8)
                            rvecs1.append(rvec1)
                            tvecs1.append(tvec1)

                            cv2.fillPoly(marker_mask, [marker_corners.astype(np.int32)], 1) # Get a patch mask from the aruco pixel coordinates
                            depth_image1[marker_mask > 0] = depth_image1_pre_seg[marker_mask > 0] # Combine this mask with the original pre segmented depth image and put in segmented depth image. 
                            # Show depth (Z value from tvec)
                            #depth1 = tvecs1[i][0][2]
                            depth1 = tvec1[2][0]

                            estimated_depth_point = get_depth_at_marker(relative_depth_map1, marker_corners) # markers are scaled accordingly to the old frame. 
                            
                            print(f"Estimated depth point: {estimated_depth_point} normalized for marker {ids1[i][0]}.")
                            print(f"Aruco depth point: {depth1} in meters for marker {ids1[i][0]}.")
                            scaling = depth1 / estimated_depth_point[0] 
                            print(f"Scaling: {scaling}")

                            centers1.append(tuple(estimated_depth_point[1]))  # center is a (x, y) tuple
                            midas_depth.append(float(estimated_depth_point[0]))  # make sure it's a float
                            aruco_depth.append(float(depth1))

                        adjusted_depth_map1 = scaling_function(relative_depth_map1, midas_depth, aruco_depth)
                        adjusted_depth_map1 = np.where(np.isnan(adjusted_depth_map1), 1.0, adjusted_depth_map1)
                        
                        # Calculate transformation matrix:
                        for rvec1, tvec1, marker_id in zip(rvecs1, tvecs1, ids1.flatten()):
                            T1 = pose_to_matrix(rvec1, tvec1)
                            T_marker_cam1[marker_id] = T1
                    else:
                        adjusted_depth_map1 = relative_depth_map1
                    
                    print(f"[TIME] Depth image 1 scaled in {(time.time() - pre_depth_scaling_time)*1000} milliseconds")

                    #cv2.imshow('ArUco Detection 1', frame1)
                    
                    pre_pointcloud_time = time.time()    
                    # Reset the lists
                    centers2 = []
                    midas_depth = [] 
                    aruco_depth = []

                    # Ensure Open3D-compatible format
                    adjusted_depth_map1 = np.asarray(adjusted_depth_map1, dtype=np.float32)  # Must be float32 or uint16
                    # Convert depth image to Open3D format
                    depth_o3d = o3d.geometry.Image(adjusted_depth_map1)
                    #pointcloud1 = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1)
                    new_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1) # Use new_pointcloud, as otherwise a new object is created and referencing for updating is lost with visualization.
                    print(f"[INFO] Point cloud generated with {len(new_pointcloud.points)} points.")
                    # Downsample the pointcloud. 
                    
                    #if len(new_pointcloud.points) > 20000:
                        #new_pointcloud = new_pointcloud.voxel_down_sample(voxel_size=0.01)
                        #print(f"[IFNO] Pointcloud 1 downsampled to {len(new_pointcloud.points)} points.")
                    
                    # Only update existing geometry instead of replacing the object
                    pointcloud1.points = new_pointcloud.points
                    pointcloud1.colors = new_pointcloud.colors
                    
                    current_time = time.time()
                    pointcloud_time = current_time-pre_pointcloud_time
                    print(f"[TIME] pointcloud created in {pointcloud_time*1000} milliseconds.")

                    # Update visualizer:
                    if len(pointcloud1.points) == 0:
                        print("\033[33m[WARN] New point cloud is empty. Skipping visualization update.\033[0m")
                    else:
                        points = np.asarray(pointcloud1.points)
                        if len(points) > 0:
                            fx, fy = intrinsic1.intrinsic_matrix[0, 0], intrinsic1.intrinsic_matrix[1, 1]
                            cx, cy = intrinsic1.intrinsic_matrix[0, 2], intrinsic1.intrinsic_matrix[1, 2]
                            rgb_image_normalized = np.asarray(colored_mask1, dtype=np.float32) / 255.0
                            #cv2.circle(rgb_image_normalized, (center_x, center_y), radius=5, color=(0, 0, 255), thickness=-1)
                            #cv2.imshow("rgb_image_normalized", rgb_image_normalized)
                            #cv2.waitKey(1)

                            u = (points[:, 0] * fx / points[:, 2] + cx).astype(int)
                            v = (points[:, 1] * fy / points[:, 2] + cy).astype(int)

                            # Clamp to valid image coordinates
                            if rgb_image_normalized is not None:
                                    
                                height, width = rgb_image_normalized.shape[:2]
                                valid_mask = (u >= 0) & (u < width) & (v >= 0) & (v < height)
                                u, v, points = u[valid_mask], v[valid_mask], points[valid_mask]
                            else:
                                print("\033[33m[WARN]rgb_image_normalized is none.\033[0m")

                            #self.get_logger().info(f"Point cloud downsampled to {rgb_image_normalized} points.")
                            # Fetch colors from the RGB image

                            # Assign colors to the point cloud
                            colors = colored_mask1[v, u] / 255.0
                            # Debugging: Print the number of original points
                            print(f"[INFO] Original pointcloud 1 has {len(points)} points.")
                            # Identify non-black points (keep points that are NOT [0, 0, 0])
                            pointcloud_mask = ~np.all(colors == [0, 0, 0], axis=1)
                            pointcloud1.colors = o3d.utility.Vector3dVector(colors[pointcloud_mask])
                            # Assign points to the point cloud geometry 
                            #points[:, 2] = -points[:, 2]  # Invert the Z-direction

                            pointcloud1.points = o3d.utility.Vector3dVector(points[pointcloud_mask])
                            print(f"[INFO] Number of points 1 remaining {len(pointcloud1.points)}")
                            # Flip to Open3D's coordinate system
                            #pointcloud1.transform([[1, 0, 0, 0],
                            #                    [0, -1, 0, 0],
                            #                    [0, 0, -1, 0],
                            #                    [0, 0, 0, 1]])
                            # Center the point cloud around its mean
                            #pointcloud1 = pointcloud1.translate(-pointcloud1.get_center())
                            #print(f"[INFO] Point cloud centered at origin.")
                            #print("[INFO] Pointcloud updated.")

                        else:
                            print("\033[31m[ERROR] Point cloud has no valid points.\033[0m")


                        # Update the geometry poll the event and render.
                        
                        #self.vis1.reset_view_point(True)
                        # Reset the view once as the first cycle the arrows will be centered, but the object needs to be centered.
                        #if once1 is False:
                        #    vis1.add_geometry(pointcloud1) 
                        #    vis1.reset_view_point(True)
                        #    vis1.poll_events()
                        #    vis1.update_renderer()
                            #print("[INFO] Reset the view of visualizer 1")
                        #    once1 = True
                        #else:
                        #    vis1.update_geometry(pointcloud1)
                        #    vis1.poll_events()
                        #    vis1.update_renderer()

                        #print("[INFO] Visualizer 1 updated.")
                        # End of visualizer updated.
            end_loop_time = time.time()
            loop_time = end_loop_time-loop_start_time1
            print(f"Loop took {loop_time} seconds")
            
            
            pre_detection_time = time.time()
            # Second camera
            loop_start_time2 = time.time()
            #frame2 = cv2.resize(frame2, (320, 320))
            print(f"Frame shape is {frame2.shape}")
            cam_id = 2 
            #results = model(frame2, classes=[0], imgsz=320, conf=0.5)[0] # Run detection on frames
            #results = model(frame2, classes=[0],imgsz=448, conf=0.5)[0] # Run detection on frames
            results = model(frame2, classes=[0],imgsz=224, conf=0.5)[0] # Run detection on frames
            if len(results) == 0:
                print("\033[33m[WARN] No detections for camera 2.\033[0m")
            else:
                detections = []
                detection_info = []  # For IoU-matching
                for i, (box, mask) in enumerate(zip(results.boxes.data, results.masks.data)):
                    if len(box) == 6:
                        x1, y1, x2, y2, conf, cls = box[:6]
                        left = float(x1.item())
                        top = float(y1.item())
                        width = float(x2.item() - x1.item())
                        height = float(y2.item() - y1.item())
                        confidence = float(conf.item())
                        class_id = int(cls.item())
                        detection_info.append({
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "mask": mask,
                            "mask_index": i
                        })

                # Store the initial detection (the first frame of your object)
                if len(results) > 0 and last_detection2 is None:
                    last_detection2 = detection_info[0]["bbox"]  # Assume you are the first detection
                    last_mask2 = detection_info[0]["mask"]  # Store corresponding mask
                elif len(results) == 0: 
                    print("[WARN] No detection found in the second frame.")
                else:
                    # Find the best IoU match for the previous detection
                    best_iou = 0
                    best_match = None

                    for det in detection_info:
                        iou = calculate_iou(last_detection2, det["bbox"])
                        print(f"[INFO] Found matching detection with IoU: {best_iou}")
                        if iou > best_iou:  # Keep the detection with the highest IoU
                            best_iou = iou
                            best_match = det
                    if best_match is not None:
                        # If a match is found, update the bounding box and mask
                        if best_iou > 0.5:  # Threshold for IoU (can adjust depending on your scenario)
                            last_detection2 = best_match["bbox"]
                            last_mask2 = best_match["mask"]
                            print(f"[INFO] Found matching detection with IoU: {best_iou}")
                            # Apply the mask
                            binary_mask2 = (last_mask2.cpu().numpy().astype('uint8')) * 255
                            colored_mask2 = cv2.bitwise_and(frame2, frame2, mask=binary_mask2)
                        elif best_iou <= 0.5 and best_iou > 0.25 :
                            print(f"\033[33m[WARN] Found mediocre matching detection with IoU: {best_iou}\033[0m")
                            last_detection2 = best_match["bbox"]
                            last_mask2 = best_match["mask"]
                            # Apply the mask
                            binary_mask2 = (last_mask2.cpu().numpy().astype('uint8')) * 255
                            colored_mask2 = cv2.bitwise_and(frame2, frame2, mask=binary_mask2)
                        else: 
                            print(f"\033[31m[ERROR] Found bad matching detection with IoU: {best_iou}\033[0m")
                            last_detection2 = best_match["bbox"]
                            last_mask2 = best_match["mask"]
                            # Apply the mask
                            binary_mask2 = (last_mask2.cpu().numpy().astype('uint8')) * 255
                            colored_mask2 = cv2.bitwise_and(frame2, frame2, mask=binary_mask2)
                    else:
                        print("\033[31m[ERROR] No suitable detection match found (IoU = 0)\033[0m")

                        # Fallback: try to find a detection with similar size to the last one
                        if last_detection2 is not None:
                            last_width2 = last_detection2[2] - last_detection2[0]
                            last_height2 = last_detection2[3] - last_detection2[1]
                            last_area2 = last_width2 * last_height2

                            min_area_diff = float("inf")
                            size_match = None
                            for det in detection_info:
                                w = det["bbox"][2] - det["bbox"][0]
                                h = det["bbox"][3] - det["bbox"][1]
                                area = w * h
                                diff = abs(area - last_area2)
                                if diff < min_area_diff:
                                    min_area_diff = diff
                                    size_match = det

                            if size_match:
                                print("\033[34m[FALLBACK] Using size-based matching fallback\033[0m")
                                last_detection2 = size_match["bbox"]
                                last_mask2 = size_match["mask"]
                                binary_mask2 = (last_mask2.cpu().numpy().astype('uint8')) * 255
                                colored_mask2 = cv2.bitwise_and(frame2, frame2, mask=binary_mask2)





                    x1, y1, x2, y2 = last_detection2
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)


                    print(f"[TIME] Detection 2 time: {time.time()-pre_detection_time}.")

                    
                    

                    pre_depth_time = time.time()
                    depth_image2_pre_seg = depth_estimator.process_frame(frame=frame2)
                    #depth_image2 = cv2.bitwise_and(depth_image2, depth_image2, mask=binary_mask2)
                    depth_image2 = np.where(binary_mask2 > 0, depth_image2_pre_seg, np.nan)
                    current_time = time.time()
                    depth_time = current_time-pre_depth_time
                    print(f"[TIME] Depth image 2 created in {depth_time} seconds.")
                    pre_depth_scaling_time = time.time()

                    if len(depth_image2.shape) == 3 and depth_image2.shape[2] == 3:  # RGB to grayscale
                        depth_image2 = cv2.cvtColor(depth_image2, cv2.COLOR_BGR2GRAY)
                        #cv2.imshow('Depth 2', depth_image2)
                    
                    #if use_depth_anything:
                        #cv2.imshow('Depth 2', depth_image2)

                    # Ensure Open3D-compatible format
                    relative_depth_map2 = np.asarray(depth_image2, dtype=np.float32)
                    if use_metric_depth is False:
                        relative_depth_map2 = 1.0 / (relative_depth_map2 + epsilon)
                    
                    #relative_depth_map2 = depth_image2.astype(np.float32) / np.max(depth_image2)
                    #relative_depth_map2 = np.asarray(relative_depth_map2, dtype=np.float32)  # Must be float32 or uint16
                    #relative_depth_map2 = 1.0 / (relative_depth_map2 + epsilon)

                    #print(f"[INFO] Depth map range: min={np.min(depth_image2)}, max={np.max(depth_image2)}")


                    #print(f"ids2: {ids2}")
                    # Recheck if markers are none due to the deleted markers ending up with no markers left
                    if ids2 is not None:
                        T_marker_cam2 = {}
                        rvecs2 = []
                        tvecs2 = []
                        rescaled_corners2 = []
                        for marker_corners in corners2:
                            scaled = marker_corners.copy()
                            scaled[0,:,0] = marker_corners[0,:,0] * scale_x
                            scaled[0,:,1] = marker_corners[0,:,1] * scale_y
                            rescaled_corners2.append(scaled)

                        corners2 = rescaled_corners2

                        for marker_id, marker_corners in zip(ids2.flatten(), corners2):
                            # Calculate pose for each marker
                            
                            marker_mask = np.zeros_like(depth_image2, dtype=np.uint8)
                            rvecs2.append(rvec2)
                            tvecs2.append(tvec2)

                            cv2.fillPoly(marker_mask, [marker_corners.astype(np.int32)], 1) # Get a patch mask from the aruco pixel coordinates
                            depth_image2[marker_mask > 0] = depth_image2_pre_seg[marker_mask > 0] # Combine this mask with the original pre segmented depth image and put in segmented depth image. 

                            # Show depth (Z value from tvec)
                            depth2 = tvec2[2][0]
                            estimated_depth_point = get_depth_at_marker(relative_depth_map2, marker_corners)# markers are scaled accordingly to the old frame. 
                            print(f"Estimated depth point: {estimated_depth_point} normalized for marker {ids2[i][0]}.")
                            print(f"Aruco depth point: {depth2} in meters for marker {ids2[i][0]}.")
                            scaling = depth2 / estimated_depth_point[0] 
                            print(f"Scaling: {scaling}")
                            centers2.append(tuple(estimated_depth_point[1]))  # center is a (x, y) tuple
                            midas_depth.append(float(estimated_depth_point[0]))  # make sure it's a float
                            aruco_depth.append(float(depth2))
                        
                        adjusted_depth_map2 = scaling_function(relative_depth_map2, midas_depth, aruco_depth)
                        adjusted_depth_map2 = np.where(np.isnan(adjusted_depth_map2), 1.0, adjusted_depth_map2) # Fill the nans back for a number, these will be filtered out anyway later in the pointcloud as they are black. 
                        
                        # Calculate transformation matrix:
                        for rvec2, tvec2, marker_id in zip(rvecs2, tvecs2, ids2.flatten()):
                            T2 = pose_to_matrix(rvec2, tvec2)
                            T_marker_cam2[marker_id] = T2
                    else:
                        adjusted_depth_map2 = relative_depth_map2

                    #print(f"[INFO] Depth map range adjusted: min={np.min(adjusted_depth_map2)}, max={np.max(adjusted_depth_map2)}")

                    print(f"[TIME] Depth image 2 scaled in {(time.time() - pre_depth_scaling_time)*1000} milliseconds.")
                    
                    #cv2.imshow('ArUco Detection 2', frame2)
                    pre_pointcloud_time = time.time()
                    # Ensure Open3D-compatible format
                    adjusted_depth_map2 = np.asarray(adjusted_depth_map2, dtype=np.float32)  # Must be float32 or uint16
                    # Convert depth image to Open3D format
                    depth_o3d = o3d.geometry.Image(adjusted_depth_map2)
                    #pointcloud1 = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1)
                    new_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic2) # Use new_pointcloud, as otherwise a new object is created and referencing for updating is lost with visualization.
                    print(f"[INFO] Point cloud 2 generated with {len(new_pointcloud.points)} points.")
                    # Downsample the pointcloud. 
                    #if len(new_pointcloud.points) > 20000:
                        #new_pointcloud = new_pointcloud.voxel_down_sample(voxel_size=0.01)
                        #print(f"[IFNO] Pointcloud 2 downsampled to {len(new_pointcloud.points)} points.")
                    
                    # Only update existing geometry instead of replacing the object
                    pointcloud2.points = new_pointcloud.points
                    pointcloud2.colors = new_pointcloud.colors
                    
                    current_time = time.time()
                    pointcloud_time = current_time-pre_pointcloud_time
                    print(f"[TIME] pointcloud 2 created in {pointcloud_time*1000} milliseconds.")

                    # Update visualizer:
                    if len(pointcloud2.points) == 0:
                        print("\033[33m[WARN] New point cloud is empty. Skipping visualization update.\033[0m")
                    else:
                        points = np.asarray(pointcloud2.points)
                        if len(points) > 0:
                            fx, fy = intrinsic2.intrinsic_matrix[0, 0], intrinsic2.intrinsic_matrix[1, 1]
                            cx, cy = intrinsic2.intrinsic_matrix[0, 2], intrinsic2.intrinsic_matrix[1, 2]
                            rgb_image_normalized = np.asarray(colored_mask2, dtype=np.float32) / 255.0
                            #cv2.circle(rgb_image_normalized, (center_x, center_y), radius=5, color=(0, 0, 255), thickness=-1)
                            #cv2.imshow("rgb_image_normalized 2", rgb_image_normalized)
                            #cv2.waitKey(1)

                            u = (points[:, 0] * fx / points[:, 2] + cx).astype(int)
                            v = (points[:, 1] * fy / points[:, 2] + cy).astype(int)

                            # Clamp to valid image coordinates
                            if rgb_image_normalized is not None:
                                    
                                #valid_mask = (u >= 0) & (u < len(rgb_image_normalized[1])) & (v >= 0) & (v < len(rgb_image_normalized[0]))
                                height, width = rgb_image_normalized.shape[:2]
                                valid_mask = (u >= 0) & (u < width) & (v >= 0) & (v < height)
                                u, v, points = u[valid_mask], v[valid_mask], points[valid_mask]
                            else:
                                print("\033[33m[WARN]rgb_image_normalized is none.\033[0m")

                            #self.get_logger().info(f"Point cloud downsampled to {rgb_image_normalized} points.")
                            # Fetch colors from the RGB image

                            # Assign colors to the point cloud
                            colors = colored_mask2[v, u] / 255.0
                            # Debugging: Print the number of original points
                            print(f"[INFO] Original pointcloud 2 has {len(points)} points.")
                            # Identify non-black points (keep points that are NOT [0, 0, 0])
                            pointcloud_mask = ~np.all(colors == [0, 0, 0], axis=1)
                            pointcloud2.colors = o3d.utility.Vector3dVector(colors[pointcloud_mask])
                            # Assign points to the point cloud geometry 
                            #points[:, 2] = -points[:, 2]  # Invert the Z-direction

                            pointcloud2.points = o3d.utility.Vector3dVector(points[pointcloud_mask])
                            print(f"[INFO] Number of points 2 remaining {len(pointcloud2.points)}")
                            # Flip to Open3D's coordinate system
                            #pointcloud2.transform([[1, 0, 0, 0],
                            #                    [0, -1, 0, 0],
                            #                    [0, 0, -1, 0],
                            #                    [0, 0, 0, 1]])
                            # Center the point cloud around its mean
                            #pointcloud2 = pointcloud2.translate(-pointcloud2.get_center())
                            #print(f"[INFO] Point cloud 2 centered at origin.")
                            #print("[INFO] Pointcloud 2 updated.")

                        else:
                            print("\033[31m[ERROR] Point cloud has no valid points.\033[0m")


                        # Update the geometry poll the event and render.
                        
                        #self.vis1.reset_view_point(True)
                        # Reset the view once as the first cycle the arrows will be centered, but the object needs to be centered.
                        #if once2 is False:
                        #    vis2.add_geometry(pointcloud2) 
                        #    vis2.reset_view_point(True)
                        #    vis2.poll_events()
                        #    vis2.update_renderer()
                        #    #print("[INFO] Reset the view of visualizer 2")
                        #    once2 = True
                        #else:
                        #    vis2.update_geometry(pointcloud2)
                        #    vis2.poll_events()
                        #    vis2.update_renderer()

                        #print("[INFO] Visualizer 2 updated.")
                        # End of visualizer updated.
            end_loop_time = time.time()
            loop_time = end_loop_time-loop_start_time2
            print(f"Loop 2 took {loop_time} seconds")



            pre_merge_time = time.time()
            # Combining both pointclouds:
            # Check for common aruco markers and check the transformation matrix for each marker.
            
            if ids1 is not None and ids2 is not None:
                common_ids = set(ids1.flatten()).intersection(set(ids2.flatten()))
                if common_ids:
                    all_corners_3d_1 = []
                    all_corners_3d_2 = []

                    for marker_id in common_ids:
                        idx1 = np.where(ids1 == marker_id)[0][0]
                        idx2 = np.where(ids2 == marker_id)[0][0]

                        marker_corners_1 = np.squeeze(corners1[idx1])  # shape (4, 2)
                        marker_corners_2 = np.squeeze(corners2[idx2])  # shape (4, 2)

                        corners_3d_1 = pixel_to_3d(marker_corners_1, adjusted_depth_map1, intrinsic1)
                        corners_3d_2 = pixel_to_3d(marker_corners_2, adjusted_depth_map2, intrinsic2)

                        if len(corners_3d_1) == 4 and len(corners_3d_2) == 4:
                            all_corners_3d_1.append(corners_3d_1)
                            all_corners_3d_2.append(corners_3d_2)

                    # Stack all corner points from all markers
                    dst_points = np.vstack(all_corners_3d_1)  # Cam1
                    src_points = np.vstack(all_corners_3d_2)  # Cam2

                    #print("[INFO] Target points:\n", dst_points)
                    #print("[INFO] Source points:\n", src_points)

                    #flip_transform = np.array([
                    #    [1, 0, 0, 0],
                    #    [0, -1, 0, 0],
                    #    [0, 0, -1, 0],
                    #    [0, 0, 0, 1]
                    #])

                    #dst_points = apply_transform(dst_points, flip_transform)
                    #src_points = apply_transform(src_points, flip_transform)

                    #print("[INFO] Target points:\n", dst_points)
                    #print("[INFO] Source points:\n", src_points)


                    # Compute transformation
                    T_cam2_to_cam1 = compute_svd_transform(src_points, dst_points)
                    #print("[INFO] Multi-marker SVD Transformation:\n", T_cam2_to_cam1)

                    # Visualize corners
                    pc_corners1 = create_corner_pointcloud(dst_points, color=[0, 1, 0])
                    pc_corners2 = create_corner_pointcloud(src_points, color=[1, 0, 0])

                    if debug_image is True:
                        o3d.visualization.draw_geometries([pc_corners1, pc_corners2])

                    pc_corners2.transform(T_cam2_to_cam1)
                    if debug_image is True:
                        o3d.visualization.draw_geometries([pc_corners1, pc_corners2])

                    #print(f"[INFO] Center of marker 1: {pc_corners1.get_center()}")
                    #print(f"[INFO] Center of marker 2: {pc_corners2.get_center()}")

                    

                    #pointcloud2.transform(T_cam2_to_cam1)



                    marker_id = list(common_ids)[0]  # Just pick the first common marker for now, this is also the world origin.
                    T1 = T_marker_cam1[marker_id]
                    T2 = T_marker_cam2[marker_id]
                    # Invert to get cam poses in marker/world space
                    T_world_cam1 = np.linalg.inv(T1)
                    T_world_cam2 = np.linalg.inv(T2)

                    pointcloud1.transform(T_world_cam1)
                    pointcloud2.transform(T_world_cam2)
         
                    # Build marker frame (identity: origin)
                    T_marker_world = np.eye(4)
                    marker_frame = create_marker_frame(T_marker_world, size=0.1)
                    # Build camera frames in world space
                    camera1_frame = create_camera_frame(T_world_cam1, size=0.2)
                    camera2_frame = create_camera_frame(T_world_cam2, size=0.2)

                
                    T_world_cam2 = np.linalg.inv(T1) @ T2  # if cam1 is the world frame
                    #print(f"[INFO] Common marker IDs: {common_ids} found between cam1 and cam2. Transformation matrix for marker {marker_id}: {T_world_cam2}")
                else:
                    print("[WARN] No common marker IDs found between cam1 and cam2")
                    T_world_cam2 = None
                    # Just center the pointclouds:
                    #pointcloud1 = pointcloud1.translate(-pointcloud1.get_center())
                    #pointcloud2 = pointcloud2.translate(-pointcloud2.get_center())

                

            # Merge point clouds
            if len(pointcloud1.points) > 0 and len(pointcloud2.points) > 0:
                #pointcloud1.paint_uniform_color((0,0,1)) # Blue
                #pointcloud2.paint_uniform_color((0,1,0)) # Green
                #pointcloud_merged.points, pointcloud_merged.colors, overlap = remove_overlap(pointcloud1, pointcloud2)
                #print(f"[INFO] Overlapping points: {overlap}")

                if debug_overlap_image is True:
                    o3d.visualization.draw_geometries([
                            pointcloud1
                        ])
                    o3d.visualization.draw_geometries([
                            pointcloud2,  
                        ])
                    o3d.visualization.draw_geometries([
                            pointcloud1, pointcloud2,  
                        ])
                
                new_pointcloud = pointcloud1 + pointcloud2
                #print("[INFO] Merged pointclouds")
                pointcloud_merged.points = new_pointcloud.points
                pointcloud_merged.colors = new_pointcloud.colors

                min_bound = pointcloud1.get_min_bound()
                max_bound = pointcloud1.get_max_bound()
                extent = max_bound - min_bound
                points = np.asarray(pointcloud1.points)  # Convert to NumPy array
                #print("Centroid 1:", points.mean(axis=0))
                #print("Min bound 1:", min_bound)
                #print("Max bound 1:", max_bound)
                #print("Extent 1 (size):", extent)

                min_bound = pointcloud2.get_min_bound()
                max_bound = pointcloud2.get_max_bound()
                extent = max_bound - min_bound
                points = np.asarray(pointcloud2.points)  # Convert to NumPy array
                #print("Centroid:", points.mean(axis=0))
                #print("Min bound:", min_bound)
                #print("Max bound:", max_bound)
                #print("Extent (size):", extent)

                print(f"[INFO] Merged pointcloud points: {len(pointcloud_merged.points)}")
                # Visualize the merged point cloud
                if once is False:
                        vis.add_geometry(pointcloud_merged) 
                        vis.reset_view_point(True)
                        vis.poll_events()
                        vis.update_renderer()
                        #print("[INFO] Reset the view of merged visualizer")
                        once = True
                else:
                    vis.update_geometry(pointcloud_merged)
                    vis.poll_events()
                    vis.update_renderer()
                    #print("[INFO] Merged pointcloud updated.")

                current_time = time.time()
                print(f"[TIME] The merge time was {current_time-pre_merge_time}")
                print(f"[TIME] Total time for this loop took {current_time-loop_start_time1}")
                # Visualize all
                if ids1 is not None and ids2 is not None and camera1_frame is not None:
                    if debug_aruco_image is True:
                        o3d.visualization.draw_geometries([
                            pointcloud1, pointcloud2,  # Now in world space
                            camera1_frame, camera2_frame,
                            marker_frame
                        ])

            else:
                print(f"\033[33m[WARN] Merged pointcloud not created due to one or more detections missing.\033[0m")

            
                    
            
            time.sleep(0.100) # 100 ms sleep



    except KeyboardInterrupt:
        print("[INFO] Shutting down...")
        cv2.destroyAllWindows()
        if vis is not None:
            vis.destroy_window()
        #if vis1 is not None:
        #    vis1.destroy_window()
        #if vis2 is not None:
        #    vis2.destroy_window()

    finally:
        print("[INFO] Shutdown completed.")            










    

