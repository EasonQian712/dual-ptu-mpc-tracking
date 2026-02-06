# Testing readme. 

## Cube_test 

This file is the cube test for ground truth objects. It creates a segment around an ArUco marker and estimates the depth of it. 

INPUT: 2 camera input images captured by two usb cameras.
OUTPUT: open3D visualization of reconstructed ArUco marker inlcuding a segmented object around it. 

The cubes are not aligned as that is not the goal of this ground truth test. 

The YOLO v11 model is also not used as a cube didn't exist within the COCO dataset. 

## System_pose_estimationV3

This file is the testing of the motion tracking control algorithm with Kalman filters and without the computer vision pipeline. This is a separated test from the system_total file to really test the control loop without immense delays of the computer vision pipeline. 

INPUT: 2 camera input images captured by two usb cameras.
OUTPUT: Matplot.lib plot graphs as can be seen in the report. 

### To run:

- First power the Arduino by plugging in the cable and connect it to the internet (for the TCP server)
- Add to the top of the document the ID of the ArUco marker that you want to be allowed to be tracked. (Only one in the current program)
- Read the IP address from the serial monitor.
- Run the system_pose_estimationV3 by moving to the Python project folder (cd System_Final) and then typing:
python -m workspace.tests.system_pose_estimationV3.py
- Then state that you don't want to use the default IP and type in the IP address shown by the Arduino.
- It will then automatically connect.
- The system will afterwards create control outputs to center the ArUco marker, but only when both cameras detect it.

## System_total_time_tests

This file works exactly the same as the system_total file, but it contains all the timing debug loggers by default. 


