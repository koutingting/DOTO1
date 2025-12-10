# Visualization for DOTO Tracker Results

import os
import numpy as np
import cv2
import random
import argparse
from utils.file_utils import mkdir_if_missing


def compute_box_3d(bbox3d, Tr):
    """Compute 3D box corners"""
    # Simplified implementation
    x, y, z, theta, l, w, h = bbox3d
    corners = np.array([
        [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2],
        [0, 0, 0, 0, -h, -h, -h, -h],
        [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    ])
    
    # Rotate about y-axis
    R = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    
    # Transform to world coordinates
    corners = R @ corners
    corners[0, :] += x
    corners[1, :] += y
    corners[2, :] += z
    
    return corners


def draw_projected_box3d(image, qs, color=(255, 0, 0), thickness=2):
    """Draw 3D box on image"""
    # Define box edges
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    
    for edge in edges:
        p1 = (int(qs[edge[0], 0]), int(qs[edge[0], 1]))
        p2 = (int(qs[edge[1], 0]), int(qs[edge[1], 1]))
        cv2.line(image, p1, p2, color, thickness)
    
    return image


def random_colors(n):
    """Generate n random colors"""
    colors = []
    for _ in range(n):
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        colors.append(color)
    return colors


def project_to_image(pts_3d, P):
    """Project 3D points to image"""
    # pts_3d has shape (3, 8) for 8 corners of a 3D box
    # Add homogeneous coordinate as a row of ones
    pts_3d_homo = np.concatenate([pts_3d, np.ones((1, pts_3d.shape[1]))], axis=0)
    pts_2d = P @ pts_3d_homo
    pts_2d = pts_2d[:2, :] / pts_2d[2, :]
    return pts_2d.T


class Visualization:
    """Visualization for DOTO tracker results"""
    
    def __init__(self, dataset='kitti'):
        """Initialize visualization
        
        Args:
            dataset: Dataset to use, either 'kitti' or 'nuscenes'
        """
        self.dataset = dataset.lower()
        self.results_dir = './results'
        
        # Dataset-specific configurations
        if self.dataset == 'kitti':
            self.dataset_root = './data/KITTI'
            self.seqs = ['0000', '0001', '0002', '0003', '0004', '0005', '0006', '0007', '0008', '0009', '0010']
            self.categories = ['Pedestrian', 'Car', 'Cyclist']
        elif self.dataset == 'nuscenes':
            self.dataset_root = './data/nuScenes'
            self.seqs = ['scene-0001', 'scene-0002', 'scene-0003', 'scene-0004', 'scene-0005']  # Example scene IDs
            self.categories = ['pedestrian', 'car', 'bicycle', 'motorcycle', 'truck']
        else:
            raise ValueError(f"Unsupported dataset: {dataset}. Please use 'kitti' or 'nuscenes'.")
        
        # Generate random colors for track IDs
        self.colors = random_colors(1000)
    
    def visualize(self, cat='Pedestrian'):
        """Visualize tracking results"""
        print(f"Visualizing {cat} tracking results...")
        
        for seq in self.seqs:
            print(f"Visualizing sequence {seq}...")
            
            # Create visualization output directory
            vis_output_dir = os.path.join(self.results_dir, 'trk_image_vis', seq)
            mkdir_if_missing(vis_output_dir)
            
            # Load tracking results
            trk_file = os.path.join(self.results_dir, seq, f"{cat}.txt")
            
            if not os.path.exists(trk_file):
                print(f"Tracking results not found for sequence {seq}, skipping...")
                continue
            
            # Read tracking results
            trk_results = {}
            with open(trk_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 17:
                        continue
                    
                    frame_id = int(parts[0])
                    track_id = int(parts[1])
                    bbox3d = list(map(float, parts[10:17]))
                    
                    if frame_id not in trk_results:
                        trk_results[frame_id] = []
                    trk_results[frame_id].append((bbox3d, track_id))
            
            # Simulate visualization for each frame
            for frame_id in sorted(trk_results.keys()):
                # In real implementation, load image from KITTI dataset
                # Here we create a blank image for demonstration
                image = np.zeros((375, 1242, 3), dtype=np.uint8)
                
                # Draw 3D boxes on image
                for bbox3d, track_id in trk_results[frame_id]:
                    # In real implementation, use actual projection matrix
                    # Here we use a 3x4 projection matrix for demonstration
                    P = np.eye(3, 4)
                    P[0, 2] = 621  # Principal point x
                    P[1, 2] = 186  # Principal point y
                    P[0, 0] = 700  # Focal length x
                    P[1, 1] = 700  # Focal length y
                    
                    # Compute 3D box corners
                    box3d_corners = compute_box_3d(bbox3d, np.eye(3))
                    
                    # Project to image plane
                    projected_corners = project_to_image(box3d_corners, P)
                    
                    # Draw box and track ID
                    color = self.colors[track_id % 1000]
                    draw_projected_box3d(image, projected_corners, color)
                    
                    # Draw track ID
                    text_pos = (int(projected_corners[0, 0]), int(projected_corners[0, 1]))
                    cv2.putText(image, str(track_id), text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Save visualization
                vis_output_file = os.path.join(vis_output_dir, f"{frame_id:06d}.png")
                cv2.imwrite(vis_output_file, image)
            
            print(f"Visualization completed for sequence {seq}.")
        
        print("All visualizations completed.")


if __name__ == '__main__':
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Visualize DOTO Tracker Results on KITTI or nuScenes dataset')
    parser.add_argument('--dataset', type=str, default='kitti', choices=['kitti', 'nuscenes'],
                        help='Dataset to use (default: kitti)')
    args = parser.parse_args()
    
    # Create visualization instance
    vis = Visualization(dataset=args.dataset)
    
    # Visualize results for all categories
    print(f"Visualizing tracking results on {args.dataset} dataset...")
    for cat in vis.categories:
        vis.visualize(cat)
    
    print(f"Visualization completed on {args.dataset} dataset.")