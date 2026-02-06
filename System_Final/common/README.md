# Common folder readme

In this readme there are several helper functions and classes that are necessary for the system_total to run. 

## depth_anything_v2 and checkpoints
This can be found at https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth, and is necessary for the depth estimation model from Depth Anything V2.

## control_functions4

These contain the pose calculations depending on ArUco input and give a delta angles or delta slider position. 

## cv2_helper_functions
Some CV2 helper functions.

## open3d_helper_functions
Some Open3d helper functions.

## wifi_functions
Basically contains everything necessary for the TCP connection.

## kalman_filter
This is just a simple kalman filter class.

## Depth_estimation_model2
This is the relative depth estimation model class which can run the existing Depth Anything V2 model over an input image.

## Depth_estimation_model2_metric_self16
This is the semi-absolute depth estiation model class. Here a model can be trained on some input resolution. A flag can be set in this file to train a new model or use an existing model.

Inference is a little bit trickier, but this works. It is trained with FP16 and the self stands for self trained.
