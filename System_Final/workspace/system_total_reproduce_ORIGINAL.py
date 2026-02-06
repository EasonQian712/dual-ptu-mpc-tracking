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

from common.open3d_helper_functions import create_camera_frame, create_marker_frame, pixel_to_3d, compute_svd_transform, create_corner_pointcloud, apply_transform
from common.cv2_helper_functions import undistort_image, rescale_intrinsics, filter_markers
from common.wifi_functions import wifi
from common.control_functions4 import compute_slider_dx, compute_delta_angle2
from scipy.spatial.transform import Rotation as R
import time
from ultralytics import YOLO 
import open3d as o3d

# General settings 
use_low_res = False # Decide if you want to run the system in 448px at False or 224px at True.
SVD_registration = False # Check True if you want to use SVD registration instead of just using the marker location.
use_metric_depth = True # If you want to use metric depth. 
allowed_markers = [7] # Enter the aruco allowed id's
test_without_tcp = False # If you want to run the system without the tcp connection, set this to True. 
model = YOLO("yolo11n-seg.pt") # This is the yolo detection model being used. 
# 和标定脚本保持一致，强制用 DSHOW backend
CAP_BACKEND = cv2.CAP_DSHOW  
cam_index_L = 1 # Choose the camera index that is associated with the left camera
cam_index_R = 2 # Choose the camera index that is associated with the right camera

# Debug image settings:
debug_overlap_image = False 
debug_aruco_image = False  # True if you want to see the aruco detection image.
debug_image_SVD = False # check if you want to have debug images when using SVD registration
save_pointclouds = True # If you want to save the point clouds for CloudCompare. (Be aware! If you run this  continuously you will also save many point clouds!)
pcd_i = 0 # For saving point clouds 

# parameters necessary for scaling from original frame marker corners to resized frame marker corners
W_orig, H_orig = 640, 480
if use_low_res is True:
    W_new, H_new = 224, 224 # New width is used for the YOLO model!
else:
    W_new, H_new = 448, 448

scale_x = W_new / W_orig
scale_y = H_new / H_orig

# Marker size in meters
#marker_length = 0.03  # 3 cm in m
marker_length = 0.1  # 7.5 cm in m

# Intrinsic parameters
# Black PTU tracker
K1 = np.array( [[528.5503037053345, 0.0, 316.5128483938095],
    [  0.0,      531.0345668537574,      281.421041756765],
    [  0.,           0.,           1.        ]]) 

D1 = np.array([-0.48891402227183073, 0.28033648936927885, -0.011431478390840596, 0.006541032337104416, -0.0958998359161786])

# Red PTU tracker
K2 = np.array( [[457.5087232485127, 0.0, 330.18837043177524],
    [  0.0,      460.1077749133046,      251.00517919303903],
    [  0.,           0.,           1.,        ]]) 

D2 = np.array([-0.41900551209926806, 0.24653875636628134, -0.002592209203641203, -0.0005699026089182314, -0.0924671629323123])


if use_metric_depth is True:
    from common.depth_estimation_model2_metric_self16 import DepthEstimationModel
else:
    from common.depth_estimation_model2 import DepthEstimationModel

# ArUco detection settings
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

# Wifi settings
arduino = wifi()
if test_without_tcp is False:
    initial_angles = arduino.get_initial_angles()
elif test_without_tcp is True:
    initial_angles = {} # Initiate the dictionary (instead of a list for ease of debugging, which I learned later on during the project) 
    initial_angles["pan1"] = 0
    initial_angles["tilt1"] = 0
    initial_angles["pan2"] = 0
    initial_angles["tilt2"] = 0

current_pan1 = initial_angles["pan1"]
current_tilt1 = initial_angles["tilt1"]
current_pan2 = initial_angles["pan2"]
current_tilt2 = initial_angles["tilt2"]

# Slider control settings
current_slider1 = 0 # Initiate sliders at postion 0. 
current_slider2 = 0
slider_range1 = [-0.18, 0.0] # Range of sliders
slider_range2 = [0.0, 0.18]

desired_angle = -30 # Orientation that is desired.
desired_angle2 = 30

# Avoid division by zero
epsilon = 1e-6

# Necessary for solvePnP as in: https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html 
obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],  # top-left
    [ marker_length / 2,  marker_length / 2, 0],  # top-right
    [ marker_length / 2, -marker_length / 2, 0],  # bottom-right
    [-marker_length / 2, -marker_length / 2, 0]   # bottom-left
], dtype=np.float32)


def pose_to_matrix(rvec, tvec):
    "" "Transform the (input) rotational vector and translational vector to the (output) homogeneous transformation matrix. " ""
    rvec = np.asarray(rvec).reshape(3, 1)
    tvec = np.asarray(tvec).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec) # Create the rotation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T

def get_depth_at_marker(depth_map, corners):
    "" "Input estimated depth map and marker corners. "
    "Output is the estimated depth at the center of the marker and the coordinates of the center of the marker. " ""
    center = np.mean(corners[0], axis=0).astype(int)
    return depth_map[center[1], center[0]], center

# ... [其余部分省略，使用原始文件内容]
# 这是修改前的原始版本，保存use_metric_depth = True，并且pointcloud有flip和center操作
