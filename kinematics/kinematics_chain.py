import numpy as np

PAN_ZERO_2, TILT_ZERO_2 = 90.0, 0.0
PAN_SIGN_2, TILT_SIGN_2 = +1.0, +1.0  

def servo_to_theta_2(servo_pan2_deg, servo_tilt2_deg):
    theta_pan2  = PAN_SIGN_2  * np.deg2rad(servo_pan2_deg  - PAN_ZERO_2)
    theta_tilt2 = TILT_SIGN_2 * np.deg2rad(servo_tilt2_deg - TILT_ZERO_2)
    return theta_pan2, theta_tilt2

def T_translate(tx, ty, tz):
    T = np.eye(4)
    T[0, 3] = tx
    T[1, 3] = ty
    T[2, 3] = tz
    return T

def T_rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[0, 0], T[0, 1] =  c, -s
    T[1, 0], T[1, 1] =  s,  c
    return T

def T_rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[1, 1], T[1, 2] =  c, -s
    T[2, 1], T[2, 2] =  s,  c
    return T

X_RAIL_2 = -0.247   # 左轨道基点在 x = -24.7 cm
Y_RAIL_2 = -0.009   # 左轨道基点在 y = -0.9 cm 
Z_RAIL_2 =  0.043   # 左轨道基点在 z =  4.3 cm 
H_yaw2 = 0.067 # 黑色旋转方块最上层中心距离轨道 6.7 cm
H_tilt2 = 0.036 # 蓝色tilt转轴螺丝中心距离黑色旋转方块最上层 3.6 cm

def T_world_to_sliderbase2():
    return T_translate(X_RAIL_2, Y_RAIL_2, Z_RAIL_2)

def T_sliderbase_to_slider2(s2):
    # s: slider 在该轨道上的位置（沿 x 负方向）
    return T_translate(-s2 - 0.04, 0, 0)

def T_slider_to_pan2(theta_pan2):
    T_height2 = T_translate(0, 0, H_yaw2)
    R_pan2 = T_rot_z(theta_pan2)
    return T_height2 @ R_pan2

def T_pan_to_tilt2(theta_tilt2):
    T_off2 = T_translate(0, 0, H_tilt2)
    R_tilt2 = T_rot_x(theta_tilt2)
    return T_off2 @ R_tilt2

# T_tilt_cam: 相机光心在 tilt 轴坐标系 T' 下的位置与姿态
DX_TC, DY_TC, DZ_TC = 0.0, 0.032, 0.004

def T_tilt_to_cam2():
    T_off2 = T_translate(DX_TC, DY_TC, DZ_TC)
    # 如果相机坐标与 T' 轴向平行，就不用额外旋转
    return T_off2

def T_world_to_cam_2(s2, theta_pan2, theta_tilt2):
    T_WSb = T_world_to_sliderbase2()
    T_SbS = T_sliderbase_to_slider2(s2)
    T_SP  = T_slider_to_pan2(theta_pan2)
    T_PT  = T_pan_to_tilt2(theta_tilt2)
    T_TC  = T_tilt_to_cam2()
    return T_WSb @ T_SbS @ T_SP @ T_PT @ T_TC

if __name__ == "__main__":
    # 假设 slider 在 s2=0, 舵机在零点 (120,0)
    servo_pan = 120.0
    servo_tilt = 0.0
    s2 = 0.0

    theta_pan, theta_tilt = servo_to_theta_2(servo_pan, servo_tilt)
    T_WC = T_world_to_cam_2(s2, theta_pan, theta_tilt)

    print("T_WC =\n", T_WC)

    # 假定世界里有一个点 p_W 在相机前方 0.1 m、高度 0.1 m
    p_W = np.array([0.0, 0.1, 0.1, 1.0])
    p_C = np.linalg.inv(T_WC) @ p_W
    print("p_C =", p_C)


# PAN_ZERO_2, TILT_ZERO_2 = 48.0, 14.0
# PAN_SIGN_2, TILT_SIGN_2 = +1.0, +1.0  

# def servo_to_theta_2(servo_pan2_deg, servo_tilt2_deg):
#     theta_pan2  = PAN_SIGN_2  * np.deg2rad(servo_pan2_deg  - PAN_ZERO_2)
#     theta_tilt2 = TILT_SIGN_2 * np.deg2rad(servo_tilt2_deg - TILT_ZERO_2)
#     return theta_pan2, theta_tilt2

# def T_translate(tx, ty, tz):
#     T = np.eye(4)
#     T[0, 3] = tx
#     T[1, 3] = ty
#     T[2, 3] = tz
#     return T

# def T_rot_z(theta):
#     c, s = np.cos(theta), np.sin(theta)
#     T = np.eye(4)
#     T[0, 0], T[0, 1] =  c, -s
#     T[1, 0], T[1, 1] =  s,  c
#     return T

# def T_rot_x(theta):
#     c, s = np.cos(theta), np.sin(theta)
#     T = np.eye(4)
#     T[1, 1], T[1, 2] =  c, -s
#     T[2, 1], T[2, 2] =  s,  c
#     return T

# X_RAIL_2 = -0.247   # 左轨道基点在 x = -24.7 cm
# Y_RAIL_2 = -0.009   # 左轨道基点在 y = -0.9 cm 
# Z_RAIL_2 =  0.043   # 左轨道基点在 z =  4.3 cm 
# H_yaw2 = 0.067 # 黑色旋转方块最上层中心距离轨道 6.7 cm
# H_tilt2 = 0.036 # 蓝色tilt转轴螺丝中心距离黑色旋转方块最上层 3.6 cm

# def T_world_to_sliderbase2():
#     return T_translate(X_RAIL_2, Y_RAIL_2, Z_RAIL_2)

# def T_sliderbase_to_slider2(s2):
#     # s: slider 在该轨道上的位置（沿 x 负方向）
#     return T_translate(-s2 - 0.04, 0, 0)

# def T_slider_to_pan2(theta_pan2):
#     T_height2 = T_translate(0, 0, H_yaw2)
#     R_pan2 = T_rot_z(theta_pan2)
#     return T_height2 @ R_pan2

# def T_pan_to_tilt2(theta_tilt2):
#     T_off2 = T_translate(0, 0, H_tilt2)
#     R_tilt2 = T_rot_x(theta_tilt2)
#     return T_off2 @ R_tilt2

# # T_tilt_cam: 相机光心在 tilt 轴坐标系 T' 下的位置与姿态
# DX_TC, DY_TC, DZ_TC = 0.0, 0.032, 0.004

# def T_tilt_to_cam2():
#     T_off2 = T_translate(DX_TC, DY_TC, DZ_TC)
#     # 如果相机坐标与 T' 轴向平行，就不用额外旋转
#     return T_off2

# def T_world_to_cam_2(s2, theta_pan2, theta_tilt2):
#     T_WSb = T_world_to_sliderbase2()
#     T_SbS = T_sliderbase_to_slider2(s2)
#     T_SP  = T_slider_to_pan2(theta_pan2)
#     T_PT  = T_pan_to_tilt2(theta_tilt2)
#     T_TC  = T_tilt_to_cam2()
#     return T_WSb @ T_SbS @ T_SP @ T_PT @ T_TC
