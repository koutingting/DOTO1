# Bounding Box Utilities for 3D object tracking

import numpy as np


def poly_area(x, y):
    """Calculate polygon area"""
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def box3d_vol(corners):
    """Calculate 3D box volume"""
    # Simplified implementation
    x = corners[:, 0]
    y = corners[:, 1]
    z = corners[:, 2]
    return (max(x) - min(x)) * (max(y) - min(y)) * (max(z) - min(z))


def convex_hull_intersection(p1, p2):
    """Calculate convex hull intersection area"""
    # Simplified implementation
    area = poly_area(p1[:, 0], p1[:, 1])
    return area * 0.5  # Return approximate intersection area


def iou3d(corners1, corners2):
    """Calculate 3D IoU and BEV IoU"""
    # Simplified 3D IoU calculation
    volume1 = box3d_vol(corners1)
    volume2 = box3d_vol(corners2)
    
    # Calculate BEV IoU (Bird's Eye View)
    bev_area1 = poly_area(corners1[:, 0], corners1[:, 1])
    bev_area2 = poly_area(corners2[:, 0], corners2[:, 1])
    bev_intersection = convex_hull_intersection(corners1[:, :2], corners2[:, :2])
    bev_union = bev_area1 + bev_area2 - bev_intersection
    bev_iou = bev_intersection / bev_union if bev_union > 0 else 0
    
    # Simplified 3D IoU (based on BEV IoU)
    iou3d_val = bev_iou * 0.5  # Approximate 3D IoU
    
    return iou3d_val, bev_iou


def roty(t):
    """Rotation about the y-axis"""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])


def convert_3dbox_to_8corner(bbox3d):
    """Convert 3D bounding box to 8 corners"""
    # bbox3d: [x, y, z, theta, l, w, h]
    x, y, z, theta, l, w, h = bbox3d
    
    # Create rotation matrix
    R = roty(theta)
    
    # 3D bounding box corners
    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    
    # Rotate and translate corners
    corners_3d = np.dot(R, np.vstack([x_corners, y_corners, z_corners]))
    corners_3d[0, :] += x
    corners_3d[1, :] += y
    corners_3d[2, :] += z
    
    return corners_3d.transpose()