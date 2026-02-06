# system_total

This is the readme for the system_total code. System_total is basically the whole pipeline and main software code to run two cameras sequentially. It uses multiple helper classes and functions from the common folder. The system loops sequentially through the following steps:

- Image capturing
- ArUco detection and control left camera
- ArUco detection and control right camera
- YOLO v11 detection and segmentation left camera
- Depth estimation left camera
- Point cloud construction left camera
- YOLO v11 detection and segmentation right camera
- Depth estimation right camera
- Point cloud construction right camera
- Point cloud alignment 

At start up it will request the IP to connect to the Arduino such that it can send the control commands and request the current angles. 

This pipeline does not contain kalman filtering for the input control, due to to the large delays of the computer vision pipeline.

## Requirements
Make sure all requirements from the import list are installed. Furthermore, install the YOLO11n-seg model. 

## Running
To run: 
- First adjust the settings at the start of the system_total for your specific needs
- Make sure to connect two cameras.
- Go to the python project folder, which is above the workspace. 
- Type in: python -m workspace.system_total
- Then fill in IP address of Arduino in the terminal.
- Now it will run, have fun and good luck!