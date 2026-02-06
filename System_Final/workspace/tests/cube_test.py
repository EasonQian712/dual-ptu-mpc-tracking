import numpy as np
import cv2
import cv2.aruco as aruco
from common.depth_estimation_model2_metric_self16 import DepthEstimationModel

import matplotlib.pyplot as plt
import open3d as o3d

from common.cv2_helper_functions import undistort_image, rescale_intrinsics, filter_markers
depth_estimator = DepthEstimationModel()

W_orig, H_orig = 640, 480
W_new, H_new = 448, 448
#W_new, H_new = 224, 224

scale_x = W_new / W_orig
scale_y = H_new / H_orig

# Avoid division by zero
epsilon = 1e-6

# Initialize point cloud objects.
pointcloud1 = o3d.geometry.PointCloud()
pointcloud2 = o3d.geometry.PointCloud()
pointcloud_merged = o3d.geometry.PointCloud()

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

def get_depth_at_marker(depth_map, corners):
    "" "Input midas depth map and marker corners. "
    "Output is the estimated midas depth at the center of the marker with the center of the marker. " ""
    center = np.mean(corners[0], axis=0).astype(int)
    return depth_map[center[1], center[0]], center

def scaling_function(midas_depth_map, midas_depth, aruco_depth):
    """ Based on the aruco anchor points, a depth scaling function is calculated which is linear over segments. """

    # --- 1. Validate input ---
    if len(aruco_depth) == 0:
        print("[WARN] No anchor points provided. Returning original MiDaS map.")
        return midas_depth_map.copy()
    elif len(aruco_depth) == 1:
        scale = aruco_depth[0] / midas_depth[0]
        print(f"[WARN] One anchor point found. Applying uniform scaling: {scale:.3f}")
        return midas_depth_map * scale
    else:
        # --- 2. Convert to arrays and filter out bad points ---
        midas_depth = np.array(midas_depth)
        aruco_depth = np.array(aruco_depth)

        # Filter: remove NaNs, Infs, and outliers
        mask = (np.isfinite(midas_depth)) & (np.isfinite(aruco_depth)) & (midas_depth > epsilon) & (aruco_depth > 0)
        midas_depth = midas_depth[mask]
        aruco_depth = aruco_depth[mask]

        if len(midas_depth) == 0:
            print("[WARN] All anchor points invalid. Returning original MiDaS map.")
            return midas_depth_map.copy()

        # --- 3. Sort anchors by MiDaS depth (important for interpolation logic) ---
        sorted_indices = np.argsort(midas_depth)
        midas_depth = midas_depth[sorted_indices]
        aruco_depth = aruco_depth[sorted_indices]

        # --- 4. Compute piecewise linear scaling factors ---
        #scaled_map = np.zeros_like(midas_depth_map, dtype=np.float32)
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

        # --- 5. Handle values outside anchor bounds ---
        # Below first anchor
        low_mask = flat_map < midas_depth[0] & valid_pixels
        scale_low = aruco_depth[0] / midas_depth[0]
        scaled_map.flat[low_mask] = flat_map[low_mask] * scale_low

        # Above last anchor
        high_mask = flat_map >= midas_depth[-1] & valid_pixels
        scale_high = aruco_depth[-1] / midas_depth[-1]
        scaled_map.flat[high_mask] = flat_map[high_mask] * scale_high

    return scaled_map

# Marker size in meters
#marker_length = 0.03  # 3 cm in m
marker_length = 0.075  # 7.5 cm in m
allowed_markers = [40] # Enter the aruco allowed id's

# Necessary for solvePnP as in: https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html 
obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],  # top-left
    [ marker_length / 2,  marker_length / 2, 0],  # top-right
    [ marker_length / 2, -marker_length / 2, 0],  # bottom-right
    [-marker_length / 2, -marker_length / 2, 0]   # bottom-left
], dtype=np.float32)

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

cap1 = cv2.VideoCapture(1)
cap2 = cv2.VideoCapture(0)


ret, frame2 = cap2.read()
ret, frame1 = cap1.read()
centers1 = []
midas_depth = [] 
aruco_depth = []
ids1 = None
ids2 = None
adjusted_depth_map1 = None


# Optionally apply a colormap for better visualization
#depth_colored = cv2.applyColorMap(depth_map, cv2.COLORMAP_INFERNO)
original_frame1 = frame1
original_frame2 = frame2


gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
# Detect the markers
corners1, ids1, rejected1 = detector.detectMarkers(gray1)
if ids1 is not None:
    ids1, corners1 = filter_markers(ids1, corners1, allowed_markers)

# Recheck if markers are none due to the deleted markers ending up with no markers left
if ids1 is not None:
    T_marker_cam1 = {}
    # Draw the detected markers
    #aruco.drawDetectedMarkers(frame1, corners1, ids1) # Draws the outline of the marker.
                
    for i in range(len(ids1)):
        for marker_corners in corners1:
            # Calculate pose for each marker
            img_points = marker_corners[0].astype(np.float32)  # shape (4, 2)
            # Solve PnP
            ret, rvec1, tvec1 = cv2.solvePnP(obj_points, img_points, K1, D1)

gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
# Detect the markers
corners2, ids2, rejected2 = detector.detectMarkers(gray2)
if ids2 is not None:
    ids2, corners2 = filter_markers(ids2, corners2, allowed_markers)

# Recheck if markers are none due to the deleted markers ending up with no markers left
if ids2 is not None:
    T_marker_cam2 = {}
     
    for i in range(len(ids2)):
        for marker_corners in corners2:
            # Calculate pose for each marker
            img_points2 = marker_corners[0].astype(np.float32)  # shape (4, 2)

            # Solve PnP
            ret, rvec2, tvec2 = cv2.solvePnP(obj_points, img_points2, K2, D2)
            R2, _ = cv2.Rodrigues(rvec2)

frame1, K1_new = undistort_image(frame1, K1, D1)
frame2, K2_new = undistort_image(frame2, K2, D2)
            

K1_new = rescale_intrinsics(K1_new, (640, 480), (448, 448))
K2_new = rescale_intrinsics(K2_new, (640, 480), (448, 448))
            

frame1 = cv2.resize(frame1, (448, 448))
frame2 = cv2.resize(frame2, (448, 448))
#frame = cv2.imread('workspace\\left_img_improved6.png')
depth_image2 = depth_estimator.process_frame(frame=frame2)
depth_image1 = depth_estimator.process_frame(frame=frame1)

intrinsic1 = o3d.camera.PinholeCameraIntrinsic(width = 448, height = 448, fx=K1_new[0][0], fy=K1_new[1][1], cx=K1_new[0][2] , cy=K1_new[1][2])
intrinsic2 = o3d.camera.PinholeCameraIntrinsic(width = 448, height = 448, fx=K2_new[0][0], fy=K2_new[1][1], cx=K2_new[0][2] , cy=K2_new[1][2])


relative_depth_map1 = np.asarray(depth_image1, dtype=np.float32)

                    
                    
print(f"[INFO] Depth map range: min={np.min(depth_image1)}, max={np.max(depth_image1)}")
                    
print(f"ids1: {ids1}")
# Repeat the old ArUco segment, but now only with depth processing steps and without the actual detection. 
if ids1 is not None:
    print("[DEBUG] You entered the adjusted depth map 1 creation!")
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
 
            # Show depth (Z value from tvec)
            #depth1 = tvecs1[i][0][2]
            depth1 = tvec1[2][0]

            estimated_depth_point = get_depth_at_marker(relative_depth_map1, marker_corners) # markers are scaled accordingly to the old frame. 
                            
            print(f"Aruco depth point: {depth1} in meters for marker {ids1[i][0]}.")
            scaling = depth1 / estimated_depth_point[0] 
            print(f"Scaling: {scaling}")

            centers1.append(tuple(estimated_depth_point[1]))  # center is a (x, y) tuple
            midas_depth.append(float(estimated_depth_point[0]))  # make sure it's a float
            aruco_depth.append(float(depth1))

        adjusted_depth_map1 = scaling_function(relative_depth_map1, midas_depth, aruco_depth)
        adjusted_depth_map1 = np.where(np.isnan(adjusted_depth_map1), 1.0, adjusted_depth_map1)
                        
    else:
        adjusted_depth_map1 = relative_depth_map1

# Ensure Open3D-compatible format
adjusted_depth_map1 = np.asarray(adjusted_depth_map1, dtype=np.float32)  # Must be float32 or uint16
# Convert depth image to Open3D format
depth_o3d = o3d.geometry.Image(adjusted_depth_map1)
#pointcloud1 = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1)
new_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, intrinsic1) # Use new_pointcloud, as otherwise a new object is created and referencing for updating is lost with visualization.
print(f"[INFO] Point cloud generated with {len(new_pointcloud.points)} points.")
                    
# Only update existing geometry instead of replacing the object
pointcloud1.points = new_pointcloud.points
pointcloud1.colors = new_pointcloud.colors

if len(pointcloud1.points) == 0:
    print("\033[33m[WARN] New point cloud is empty. Skipping visualization update.\033[0m")
else:
    points = np.asarray(pointcloud1.points)
    if len(points) > 0:
        fx, fy = intrinsic1.intrinsic_matrix[0, 0], intrinsic1.intrinsic_matrix[1, 1]
        cx, cy = intrinsic1.intrinsic_matrix[0, 2], intrinsic1.intrinsic_matrix[1, 2]
        rgb_image_normalized = np.asarray(frame1, dtype=np.float32) / 255.0

        u = (points[:, 0] * fx / points[:, 2] + cx).astype(int)
        v = (points[:, 1] * fy / points[:, 2] + cy).astype(int)

        # Clamp to valid image coordinates
        if rgb_image_normalized is not None:
                                    
            height, width = rgb_image_normalized.shape[:2]
            valid_mask = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            u, v, points = u[valid_mask], v[valid_mask], points[valid_mask]
        else:
            print("\033[33m[WARN]rgb_image_normalized is none.\033[0m")

        # Assign colors to the point cloud
        colors = frame1[v, u] / 255.0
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
        pointcloud1.transform([[1, 0, 0, 0],
                            [0, -1, 0, 0],
                            [0, 0, -1, 0],
                            [0, 0, 0, 1]])
        # Center the point cloud around its mean
        #pointcloud1 = pointcloud1.translate(-pointcloud1.get_center())
        print(f"[INFO] Point cloud centered at origin.")
        print("[INFO] Pointcloud updated.")

    else:
        print("\033[31m[ERROR] Point cloud has no valid points.\033[0m")

o3d.visualization.draw_geometries([
    pointcloud1  # Now in world space
    ])



cv2.destroyAllWindows()

