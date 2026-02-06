import numpy as np
import cv2
import cv2.aruco as aruco
import time

import matplotlib.pyplot as plt
from common.cv2_helper_functions import filter_markers, text_overlay_markers

from common.wifi_functions import wifi
from common.control_functions4 import compute_slider_dx, compute_delta_angle2
from common.kalman_filter import KalmanFilter1D
from scipy.spatial.transform import Rotation as R

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, parameters)

arduino = wifi()
initial_angles = arduino.get_initial_angles()
current_pan1 = initial_angles["pan1"]
current_tilt1 = initial_angles["tilt1"]
current_pan2 = initial_angles["pan2"]
current_tilt2 = initial_angles["tilt2"]
#current_pan1 = 0
#current_tilt1 = 0
#current_pan2 = 0
#current_tilt2 = 0

# Initiate sliders at postion 0. 
current_slider1 = 0
current_slider2 = 0
slider_range1 = [-0.18, 0.0]
slider_range2 = [0.0, 0.18]


desired_angle = -30
desired_angle2 = 30
PTU_angles_initiated = True

allowed_markers = [31] # Enter the aruco allowed id's

# Marker size in meters
#marker_length = 0.03  # 3 cm in m
marker_length = 0.075  # 7.5 cm in m

obj_points = np.array([
    [-marker_length / 2,  marker_length / 2, 0],  # top-left
    [ marker_length / 2,  marker_length / 2, 0],  # top-right
    [ marker_length / 2, -marker_length / 2, 0],  # bottom-right
    [-marker_length / 2, -marker_length / 2, 0]   # bottom-left
], dtype=np.float32)

# Filtering stuff
process_var = process_var = 1e-3
measurement_var = 1e-2
kf_x1 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)
kf_y1 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)
kf_z1 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)

kf_x2 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)
kf_y2 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)
kf_z2 = KalmanFilter1D(process_var, measurement_var, initial_estimate=0.5)

# A bit more filtering for the rotational input. 
kf_ry1 = KalmanFilter1D(1e-3, 1e-3, initial_estimate=0.5)

kf_ry2 = KalmanFilter1D(1e-3, 1e-3, initial_estimate=0.5)



# Plot stuff
# Initialize figure
plt.ion()  # Interactive mode ON
fig1, axes1 = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

t = 0
time_list = []
x1 = []
y1 = []
z1 = []
ry1 = []

x_filt1 =[]
y_filt1 = []
z_filt1 = []
ry_filt1 = []


# X axis subplot
line_x1, = axes1[0].plot([], [], 'r-', label='X (raw)')
line_x_filt1, = axes1[0].plot([], [], 'b-', label='X (filtered)')
axes1[0].set_ylabel('X (m)')
axes1[0].legend()
axes1[0].grid(True)

# Y axis subplot
line_y1, = axes1[1].plot([], [], 'r-', label='Y (raw)')
line_y_filt1, = axes1[1].plot([], [], 'b-', label='Y (filtered)')
axes1[1].set_ylabel('Y (m)')
axes1[1].legend()
axes1[1].grid(True)

# Z axis subplot
line_z1, = axes1[2].plot([], [], 'r-', label='Z (raw)')
line_z_filt1, = axes1[2].plot([], [], 'b-', label='Z (filtered)')
axes1[2].set_ylabel('Z (m)')
axes1[2].set_xlabel('Time step')
axes1[2].legend()
axes1[2].grid(True)

fig2, axes2 = plt.subplots(4, 1, figsize=(10, 6), sharex=True)

# Lists to store data
pan_commands1 = []
pan_pi_outputs1 = []
tilt_commands1 = []
tilt_pi_outputs1 = []
slider_commands1 = []
current_slider_pos1 = []
pan_ref1 = []
tilt_ref1 = []
orientation_ref1 = []
desired_anlge_ref1 = []

# Create empty line handles
# Pan subplot
line_pan_cmd1, = axes2[0].plot([], [], 'g-', label='Current pan angle')
line_pan_pi1, = axes2[0].plot([], [], 'k--', label='Pan Control output')
line_pan_ref1, = axes2[0].plot([], [], 'r--', label='Reference error')
axes2[0].set_ylabel('Pan angle (deg)')
axes2[0].set_title('Pan Control')
axes2[0].legend()
axes2[0].grid(True)

# Tilt subplot
line_tilt_cmd1, = axes2[1].plot([], [], 'g-', label='Current tilt angle')
line_tilt_pi1, = axes2[1].plot([], [], 'k--', label='Tilt control output')
line_tilt_ref1, = axes2[1].plot([], [], 'r--', label='Reference error')
axes2[1].set_ylabel('Tilt angle (deg)')
axes2[1].set_title('Tilt Control')
axes2[1].legend()
axes2[1].grid(True)

# Slider subplot
line_slider_cmd1, = axes2[2].plot([], [], 'g-', label='Slider control output')
line_slider_current1, = axes2[2].plot([], [], 'k--', label='Current slider position')
axes2[2].set_ylabel('Distance (m)')
axes2[2].set_title('Slider control')
axes2[2].legend()
axes2[2].grid(True)

# Slider reference angel subplot
line_slider_ref1, = axes2[3].plot([], [], 'r--', label='Reference orientation')
line_slider_desired_ref1, = axes2[3].plot([], [], 'b--', label='Desired angle')
axes2[3].set_ylabel('Marker-Camera orientation (deg)')
axes2[3].set_xlabel('Time step')
axes2[3].set_title('Orientation w.r.t. ArUco marker of the left PTU tracker')
axes2[3].legend()
axes2[3].grid(True)



####
# PTU tracker 2 plots
####
fig3, axes3 = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

x2 = []
y2 = []
z2 = []
ry2 = []

x_filt2 =[]
y_filt2 = []
z_filt2 = []
ry_filt2 = []



# X axis subplot
line_x2, = axes3[0].plot([], [], 'r-', label='X (raw)')
line_x_filt2, = axes3[0].plot([], [], 'b-', label='X (filtered)')
axes3[0].set_ylabel('X (m)')
axes3[0].legend()
axes3[0].grid(True)

# Y axis subplot
line_y2, = axes3[1].plot([], [], 'r-', label='Y (raw)')
line_y_filt2, = axes3[1].plot([], [], 'b-', label='Y (filtered)')
axes3[1].set_ylabel('Y (m)')
axes3[1].legend()
axes3[1].grid(True)

# Z axis subplot
line_z2, = axes3[2].plot([], [], 'r-', label='Z (raw)')
line_z_filt2, = axes3[2].plot([], [], 'b-', label='Z (filtered)')
axes3[2].set_ylabel('Z (m)')
axes3[2].set_xlabel('Time step')
axes3[2].legend()
axes3[2].grid(True)

fig4, axes4 = plt.subplots(4, 1, figsize=(10, 6), sharex=True)

# Lists to store data
pan_commands2 = []
pan_pi_outputs2 = []
tilt_commands2 = []
tilt_pi_outputs2 = []
slider_commands2 = []
current_slider_pos2 = []
pan_ref2 = []
tilt_ref2 = []
orientation_ref2 = []
desired_anlge_ref2 = []

# Create empty line handles
# Pan subplot
line_pan_cmd2, = axes4[0].plot([], [], 'g-', label='Current pan angle')
line_pan_pi2, = axes4[0].plot([], [], 'k--', label='Pan control output')
line_pan_ref2, = axes4[0].plot([], [], 'r--', label='Reference error')
axes4[0].set_ylabel('Pan angle (deg)')
axes4[0].set_title('Pan Control')
axes4[0].legend()
axes4[0].grid(True)

# Tilt subplot
line_tilt_cmd2, = axes4[1].plot([], [], 'g-', label='Current tilt angle')
line_tilt_pi2, = axes4[1].plot([], [], 'k--', label='Tilt control output')
line_tilt_ref2, = axes4[1].plot([], [], 'r--', label='Reference error')
axes4[1].set_ylabel('Tilt angle (deg)')
axes4[1].set_title('Tilt Control')
axes4[1].legend()
axes4[1].grid(True)

# Slider subplot
line_slider_cmd2, = axes4[2].plot([], [], 'g-', label='Slider control output')
line_slider_current2, = axes4[2].plot([], [], 'k--', label='Current slider position')
axes4[2].set_ylabel('Distance (m)')
axes4[2].set_title('Slider control')
axes4[2].legend()
axes4[2].grid(True)

# Slider reference angel subplot
line_slider_ref2, = axes4[3].plot([], [], 'r--', label='Reference orientation')
line_slider_desired_ref2, = axes4[3].plot([], [], 'b--', label='Desired angle')
axes4[3].set_ylabel('Marker-Camera orientation (deg)')
axes4[3].set_xlabel('Time step')
axes4[3].set_title('Orientation w.r.t. ArUco marker of the right PTU tracker')
axes4[3].legend()
axes4[3].grid(True)

# New figure for the rotation input
fig5, axes5 = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
# First subplot for raw and filtered input to left PTU tracker
line_ry1, = axes5[0].plot([], [], 'r--', label='Ry1 raw')
line_ry1_filtered, = axes5[0].plot([], [], 'b--', label='Ry1 filtered')
axes5[0].set_ylabel('Rotation around y (deg)')
axes5[0].set_title('Left PTU tracker rotation input')
axes5[0].legend()
axes5[0].grid(True)

# Second subplot for raw and filtered input to right PTU tracker
line_ry2, = axes5[1].plot([], [], 'r--', label='Ry2 raw')
line_ry2_filtered, = axes5[1].plot([], [], 'b--', label='Ry2 filtered')
axes5[1].set_ylabel('Rotation around y (deg)')
axes5[1].set_xlabel('Time step')
axes5[1].set_title('Right PTU tracker rotation input')
axes5[1].legend()
axes5[1].grid(True)


# Black PTU tracker
K1 = np.array([
    [ 419.6522617467306, 0.0, 329.9325374400903],
    [0.0, 419.6573901483616, 238.1278250087459],
    [0.0, 0.0, 1.0]]) 

D1 = np.array([-0.37726879734817126, 0.20292964162881694, 0.001404655942839016, 0.00029272902895428334, -0.07159908652397534 ])

# Red PTU tracker
K2 = np.array([
    [439.6197242141356, 0.0, 329.15072643356575],
    [0.0, 439.0728635714518, 254.5897707761937],
    [0.0, 0.0, 1.0]]) 

D2 = np.array([-0.40607084535461674, 0.20747478614229475, -0.0016638601347647279, -0.0004091397744431882, -0.05814551763617896])

if __name__ == '__main__':
# Main functionality

    #arduino.connect()
    cap1 = cv2.VideoCapture(1)
    cap2 = cv2.VideoCapture(0)
    if not cap1.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {0}\033[0m")

    if not cap2.isOpened():
        print(f"\033[31m[ERROR] Could not open camera {1}\033[0m")


    cam1_pos = np.array([0, 0]) # Camera one is the origin of the world frame. 
    baseline = 0.686 # (Let us assume the system is in this configuration, but extrinsics could also be used for mode modularity.)
    cam2_pos = np.array([baseline, 0]) # Assuming it the setup is in a horizontal line. 

    cam1_pos_3d = np.array([0.0, 0.0, 0.0])
    cam2_pos_3d = np.array([baseline, 0.0, 0.0])


    try:
        while True:
            time.sleep(0.2)
            start_time = time.time()
            print(f"[TIME] Start_time:{time.time()}")
            ret, frame1 = cap1.read()
            ret, frame2 = cap2.read()

            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) # For larger markers that are seen as occlusions of the detected object.
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                                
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

                        rotation_matrix1, _ = cv2.Rodrigues(rvec1)

                        R_y1 = R.from_matrix(rotation_matrix1).as_euler('xyz', degrees=True)[1]

                        # Draw text with the id and vectors on the image. 
                        frame1 = text_overlay_markers(frame1, ids1[i], corners1[i], rvec1, tvec1)
                        

                        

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
                        ### Visualize aruco markers before inverting
                        # Draw axis for each marker
                        cv2.drawFrameAxes(frame2, K2, D2, rvec2, tvec2, 0.1)

                        # Compute rotation matrix and find euler angle z. 
                        rotation_matrix2, _ = cv2.Rodrigues(rvec2)

                        R_y2 = R.from_matrix(rotation_matrix2).as_euler('xyz', degrees=True)[1]

                        # Draw text with the id and vectors on the image. 
                        frame2 = text_overlay_markers(frame2, ids2[i], corners2[i], rvec2, tvec2)
                        

            
            print(f"[TIME] Detection took:{time.time()-start_time }")            

            cv2.imshow('ArUco Detection 1', frame1)
            cv2.imshow('ArUco Detection 2', frame2)
                        
            if ids1 is not None and ids2 is not None: # Both cameras should see ID if I want to take them both into consideration. Can be separated though, depends what is easier later on. 
                if PTU_angles_initiated is False:
                    PTU_angles_initiated = True
                else:   
                    id1 = int(1)
                    desired_anlge_ref1.append(desired_angle)

                    # Put in a list before filtering
                    x1.append(tvec1[0,0])
                    y1.append(tvec1[1,0])
                    z1.append(tvec1[2,0])
                    ry1.append(R_y1)

                    tvec1[0,0] = kf_x1.update(tvec1[0,0]) # Smooth X
                    tvec1[1,0] = kf_y1.update(tvec1[1,0]) # Smooth Y 
                    tvec1[2,0] = kf_z1.update(tvec1[2,0]) # Smooth Z

                    R_y1 = kf_ry1.update(R_y1) # Smooth rotation z

                    pan_ref1.append(np.rad2deg(np.arctan(tvec1[0,0]/tvec1[2,0])))
                    tilt_ref1.append(np.rad2deg(np.arctan(tvec1[1,0]/tvec1[2,0])))
                    
                    raw_delta_pan1 = compute_delta_angle2(tvec1[0,0], tvec1[2,0])
                    raw_delta_tilt1 = compute_delta_angle2(tvec1[1,0], tvec1[2,0])
                    print(f"[INFO] Delta PTU angles with ArUco method. Raw delta pan:{raw_delta_pan1} Raw delta tilt: {raw_delta_tilt1}")

                    orientation_ref1.append(raw_delta_pan1 + R_y1)

                    # Compute slider movement
                    slider_dx1, pan_compensation1 = compute_slider_dx(tvec1, R_y1, raw_delta_pan1, desired_angle, current_slider1 , slider_range1)

                    # Update current slider
                    current_slider1 = current_slider1 + slider_dx1

                    # Store for plotting
                    current_slider_pos1.append(current_slider1)
                    slider_commands1.append(slider_dx1)

                    # Controller output: how much to correct
                    correction_pan1 = -0.6*raw_delta_pan1
                    correction_tilt1 = -0.6*raw_delta_tilt1

                    print(f"[INFO] Delta PTU angles proportional gain. Correction pan:{correction_pan1} Correction tilt: {correction_tilt1}")

                    correction_pan1 = correction_pan1 + pan_compensation1 
                    print(f"[INFO] correction_pan with compensation {pan_compensation1} : The new delta pan. {correction_pan1}")

                    current_pan1 += correction_pan1
                    current_tilt1 += correction_tilt1

                    # Store for plotting
                    pan_commands1.append(current_pan1)
                    pan_pi_outputs1.append(correction_pan1)
                    tilt_commands1.append(current_tilt1)
                    tilt_pi_outputs1.append(correction_tilt1)

                    delta_pan1 = float(correction_pan1)
                    delta_tilt1 = float(correction_tilt1)
                    
                    command = arduino.create_pan_tilt_command(id1, correction_pan1, correction_tilt1)
                    arduino.send_command(command)

                    if slider_dx1 != 0.0:
                        slider_dx1 = float(slider_dx1*100) # From meters to cm for driver input
                        command = arduino.create_translation_command(id1, slider_dx1)
                        arduino.send_command(command)

                    print(f"[INFO] Current PTU angles. Pan: {current_pan1} Tilt: {current_tilt1}")
                    print(f"[INFO] Current slider: {current_slider1} ")


                    ################# Second PTU tracker system.

                    id2 = int(2)
                    desired_anlge_ref2.append(desired_angle2)

                    # Put in a list before filtering
                    x2.append(tvec2[0,0])
                    y2.append(tvec2[1,0])
                    z2.append(tvec2[2,0])
                    ry2.append(R_y2)

                    tvec2[0,0] = kf_x2.update(tvec2[0,0]) # Smooth X
                    tvec2[1,0] = kf_y2.update(tvec2[1,0]) # Smooth Y 
                    tvec2[2,0] = kf_z2.update(tvec2[2,0]) # Smooth Z

                    R_y2 = kf_ry2.update(R_y2) # Smooth rotation z

                    pan_ref2.append(np.rad2deg(np.arctan(tvec2[0,0]/tvec2[2,0])))
                    tilt_ref2.append(np.rad2deg(np.arctan(tvec2[1,0]/tvec2[2,0])))
                    
                    raw_delta_pan2 = compute_delta_angle2(tvec2[0,0], tvec2[2,0])
                    raw_delta_tilt2 = compute_delta_angle2(tvec2[1,0], tvec2[2,0])
                    print(f"[INFO] Delta PTU angles with ArUco method. Raw delta pan:{raw_delta_pan2} Raw delta tilt: {raw_delta_tilt2}")

                    orientation_ref2.append(raw_delta_pan2 + R_y2)

                    # Compute slider movement
                    slider_dx2, pan_compensation2 = compute_slider_dx(tvec2, R_y2, raw_delta_pan2, desired_angle2, current_slider2, slider_range2) 

                    # Update current slider
                    current_slider2 = current_slider2 + slider_dx2

                    # Store for plotting
                    current_slider_pos2.append(current_slider2)
                    slider_commands2.append(slider_dx2)

                    # Controller output: how much to correct
                    correction_pan2 = -0.6*raw_delta_pan2
                    correction_tilt2 = -0.6*raw_delta_tilt2
                    print(f"[INFO] Delta PTU angles with ArUco method. Correction pan:{correction_pan2} Correction tilt: {correction_tilt2}")

                    correction_pan2 = correction_pan2 + pan_compensation2 # Pan compenstaion before PI controller
                    print(f"[INFO] correction_pan with compensation {pan_compensation2} : The new delta pan. {correction_pan2}")

                    current_pan2 += correction_pan2
                    current_tilt2 += correction_tilt2

                    # Store for plotting
                    pan_commands2.append(current_pan2)
                    pan_pi_outputs2.append(correction_pan2)
                    tilt_commands2.append(current_tilt2)
                    tilt_pi_outputs2.append(correction_tilt2)

                    delta_pan2 = float(correction_pan2)
                    delta_tilt2 = float(correction_tilt2)
                    
                    command = arduino.create_pan_tilt_command(id2, correction_pan2, correction_tilt2)
                    arduino.send_command(command)

                    if slider_dx2 != 0.0:
                        slider_dx2 = float(slider_dx2*100) # From meters to cm for driver input
                        command = arduino.create_translation_command(id2, slider_dx2)
                        arduino.send_command(command)

                    print(f"[TIME] Time up to sending commands took:{time.time()-start_time }")  





                    print(f"[INFO] Current PTU angles. Pan: {current_pan2} Tilt: {current_tilt2}")
                    print(f"[INFO] Current slider: {current_slider2} ")


                    #draw_camera_marker_scene(rvec1, tvec1)
                    # Store
                    t += 1
                    print(f"[TIME] Time step: {time.time()} ")
                    time_list.append(t)
                    

                    x_filt1.append(tvec1[0,0])
                    y_filt1.append(tvec1[1,0])
                    z_filt1.append(tvec1[2,0]) # For orientation check. Put back to tvec1 for filtered translational z
                    ry_filt1.append(R_y1)

                    # Update plot
                    line_x1.set_data(time_list, x1)
                    line_y1.set_data(time_list, y1)
                    line_z1.set_data(time_list, z1)
                    line_x_filt1.set_data(time_list, x_filt1)
                    line_y_filt1.set_data(time_list, y_filt1)
                    line_z_filt1.set_data(time_list, z_filt1)

                    for ax in axes1:
                        ax.relim()
                        ax.autoscale_view()
                    
                    # Update Pan subplot
                    line_pan_cmd1.set_data(time_list, pan_commands1)
                    line_pan_pi1.set_data(time_list, pan_pi_outputs1)
                    line_pan_ref1.set_data(time_list, pan_ref1)

                    # Update Tilt subplot
                    line_tilt_cmd1.set_data(time_list, tilt_commands1)
                    line_tilt_pi1.set_data(time_list, tilt_pi_outputs1)
                    line_tilt_ref1.set_data(time_list, tilt_ref1)

                    # Update slider subplot
                    line_slider_cmd1.set_data(time_list, slider_commands1)
                    line_slider_current1.set_data(time_list, current_slider_pos1)
                    line_slider_desired_ref1.set_data(time_list, desired_anlge_ref1)
                    line_slider_ref1.set_data(time_list, orientation_ref1)

                    # Autoscale
                    for ax in axes2:
                        ax.relim()
                        ax.autoscale_view()

                    x_filt2.append(tvec2[0,0])
                    y_filt2.append(tvec2[1,0])
                    z_filt2.append(tvec2[2,0])
                    ry_filt2.append(R_y2)

                    # Update plot
                    line_x2.set_data(time_list, x2)
                    line_y2.set_data(time_list, y2)
                    line_z2.set_data(time_list, z2)
                    line_x_filt2.set_data(time_list, x_filt2)
                    line_y_filt2.set_data(time_list, y_filt2)
                    line_z_filt2.set_data(time_list, z_filt2)

                    for ax in axes3:
                        ax.relim()
                        ax.autoscale_view()
                    
                    # Update Pan subplot
                    line_pan_cmd2.set_data(time_list, pan_commands2)
                    line_pan_pi2.set_data(time_list, pan_pi_outputs2)
                    line_pan_ref2.set_data(time_list, pan_ref2)

                    # Update Tilt subplot
                    line_tilt_cmd2.set_data(time_list, tilt_commands2)
                    line_tilt_pi2.set_data(time_list, tilt_pi_outputs2)
                    line_tilt_ref2.set_data(time_list, tilt_ref2)

                    # Update slider subplot
                    line_slider_cmd2.set_data(time_list, slider_commands2)
                    line_slider_current2.set_data(time_list, current_slider_pos2)
                    line_slider_desired_ref2.set_data(time_list, desired_anlge_ref2)
                    line_slider_ref2.set_data(time_list, orientation_ref2)

                    # Autoscale
                    for ax in axes4:
                        ax.relim()
                        ax.autoscale_view()

                    # Update figure 5 
                    # with rotational input 1 (unfiltered and filtered)
                    line_ry1.set_data(time_list, ry1)
                    line_ry1_filtered.set_data(time_list, ry_filt1)
                    # with rotational input 2 (unfiltered and filtered)
                    line_ry2.set_data(time_list, ry2)
                    line_ry2_filtered.set_data(time_list, ry_filt2)

                    # Autoscale
                    for ax in axes5:
                        ax.relim()
                        ax.autoscale_view()
                    

                    plt.pause(0.05)
                    initial_angles = arduino.get_initial_angles()
                    current_pan1 = initial_angles["pan1"]
                    current_tilt1 = initial_angles["tilt1"]
                    current_pan2 = initial_angles["pan2"]
                    current_tilt2 = initial_angles["tilt2"]
                    cv2.waitKey(1)

                    
            else:
                print("[INFO] Not every camera detects an Aruco marker.")
                plt.pause(0.1)  # short delay for live update
            print(f"[TIME] Total loop took:{time.time()-start_time }")  
            
    

    except KeyboardInterrupt:
        print("[INFO] Shutting down...")
        cv2.destroyAllWindows()
        plt.close('all')
        arduino.close()

    finally:
        print("[INFO] Shutdown completed.")  
