import open3d as o3d
import numpy as np



def create_camera_frame(T, size=0.1):
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    frame.transform(T)
    return frame

def create_marker_frame(T, size=0.05):
    marker = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    marker.transform(T)
    return marker

def pixel_to_3d(points_2d, depth_map, intrinsics):
    fx, fy = o3d.camera.PinholeCameraIntrinsic.get_focal_length(intrinsics)
    cx, cy = o3d.camera.PinholeCameraIntrinsic.get_principal_point(intrinsics)

    points_3d = []
    for u, v in points_2d:
        z = depth_map[int(v), int(u)]
        if z == 0:
            continue
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        points_3d.append([x, y, z])
    return np.array(points_3d)

def compute_svd_transform(src_pts, dst_pts):
    assert src_pts.shape == dst_pts.shape

    src_mean = np.mean(src_pts, axis=0)
    dst_mean = np.mean(dst_pts, axis=0)

    src_centered = src_pts - src_mean
    dst_centered = dst_pts - dst_mean

    H = src_centered.T @ dst_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = dst_mean - R @ src_mean

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def create_corner_pointcloud(points_3d, color=[1, 0, 0]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)
    pcd.paint_uniform_color(color)
    return pcd

def apply_transform(points, transform):
    N = points.shape[0]
    # Convert to homogeneous coordinates
    points_h = np.hstack((points, np.ones((N, 1))))  # shape (N, 4)
    # Apply the transform
    transformed_h = (transform @ points_h.T).T  # shape (N, 4)
    # Return the XYZ only
    return transformed_h[:, :3]




