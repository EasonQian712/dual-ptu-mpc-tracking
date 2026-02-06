import numpy as np
import cv2

def undistort_image(image, K, D):
    h, w = image.shape[:2]
    # Get optimal new camera matrix (crop or zoom factor alpha = 0 or 1)
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=0)
    # Undistort
    undistorted = cv2.undistort(image, K, D, None, new_K)
    return undistorted, new_K

def rescale_intrinsics(K, original_size, new_size):
    scale_x = new_size[0] / original_size[0]
    scale_y = new_size[1] / original_size[1]

    K_rescaled = K.copy()
    K_rescaled[0, 0] *= scale_x  # fx
    K_rescaled[0, 2] *= scale_x  # cx
    K_rescaled[1, 1] *= scale_y  # fy
    K_rescaled[1, 2] *= scale_y  # cy

    return K_rescaled

def filter_markers(ids,corners,allowed_markers):
    ids = ids.flatten()

    # Filter only allowed markers
    filtered_corners = []
    filtered_ids = []

    for corner, marker_id in zip(corners, ids):
        if marker_id in allowed_markers:
            filtered_corners.append(corner)
            filtered_ids.append(marker_id)

    # Return the allowed markers otherwise, return none
    if filtered_ids:
        corners = filtered_corners
        ids = np.array(filtered_ids).reshape(-1, 1)  # match original shape
        return ids, corners
    else:
        return None, None
    
def text_overlay_markers(frame, ids, corners, rvec, tvec):
    # Compute marker center for overlay text
    c = tuple(np.mean(corners[0], axis=0).astype(int))
    cv2.putText(frame, f"ID: {ids[0]}", (c[0], c[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    cv2.putText(frame, f"rvec: {np.round(rvec, 2)}", (c[0], c[1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    cv2.putText(frame, f"tvec: {np.round(tvec, 2)}", (c[0], c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    # Show depth (Z value from tvec)
    depth = tvec[2][0]
    cv2.putText(frame, f"Depth: {depth:.2f}m", (c[0], c[1]+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 0, 128), 1)

    return frame






