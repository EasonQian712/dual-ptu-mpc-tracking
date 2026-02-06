import numpy as np

def compute_slider_dx(tvec, R_y, delta_pan, desired_angle, current_slider, slider_range):
    """
    Compute how much the slider needs to move in world frame.
    Input: The delta pan can be added to the current orientation to know the final orientation after movement. 
           So that orientation should be 30 degrees. The delta x can then be found by just taking tan(angle)*distance as a triangle can be made with a 90 degree angle between distance and slider. 
    Output: delta x, orientation error to later substract from the pan as it has to pan less as the slider takes this partially over. 
    """

    slider_min = slider_range[0]
    slider_max = slider_range[1]

    final_orientation = delta_pan + R_y 
    print(f"[INFO] final_orientation {final_orientation} delta_pan {delta_pan} r_y deg: {R_y}")
    orientation_error = final_orientation-desired_angle
    print(f"[INFO] orientation_error {orientation_error} desired_angle {desired_angle}")

    distance = tvec[2,0]
    print(f"[INFO] distance {distance} tvec {tvec[2,0]}")

    orientation_error_rad = np.deg2rad(orientation_error)
    print(f"[INFO] orientation_error {orientation_error_rad}")
    dx = np.tan(orientation_error_rad)*distance

    new_slider = current_slider - dx
    print(f"[INFO] Current slider {current_slider}.")
    print(f"[INFO] Delta slider before clamping. {dx}.")

    clamped_slider = np.clip(new_slider, slider_min, slider_max) # Clamp to slider limits

    dx_clamped_slider = clamped_slider - current_slider # Compute how much movement this clamping actually allows

    
    print(f"[INFO] Requested dx: {dx}, Clamped dx: {dx_clamped_slider}, New slider pos: {clamped_slider}")

    dx_clamped_slider = dx_clamped_slider * 0.5 # Proportional gain.
    if dx_clamped_slider > 0 and dx_clamped_slider < 0.005: # But a threshold box, if slider wants to move less than half a cm then don't move at all. 
        dx_clamped_slider = 0
    elif dx_clamped_slider < 0 and dx_clamped_slider > -0.005:
        dx_clamped_slider = 0

    print(f"[INFO] Clamped dx with proportional gain: {dx_clamped_slider}")

    orientation_error_rad = np.arctan2(dx_clamped_slider,distance) # Then calculate actual pan compensation

    print(f"[INFO] orientation_error_rad with arctan2: {np.arctan2(dx_clamped_slider,distance)}, With normal arctan: {np.arctan(dx_clamped_slider/distance)}")
    print(f"[INFO] orientation_error_rad: {orientation_error_rad}")

    orientation_error = np.rad2deg(orientation_error_rad)

    return dx_clamped_slider, orientation_error

def compute_delta_angle2(x, y):
        # Calculate offset
        delta_angle = np.rad2deg(np.arctan(x/y))
        return delta_angle

