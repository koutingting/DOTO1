# Main Entry Point for DOTO Tracker

import os
import numpy as np
import argparse
from DOTO_tracker import DOTOTracker
from utils.file_utils import mkdir_if_missing


class KTT:
    """KITTI Tracking Toolkit Main Class"""
    
    def __init__(self, dataset='kitti'):
        """Initialize KTT
        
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
        
        # Initialize tracker
        self.tracker = DOTOTracker(max_age=10, min_hits=3)
        
        # Create results directory
        mkdir_if_missing(self.results_dir)
    
    def run(self, cat='Pedestrian'):
        """Run tracking on specified category"""
        print(f"Running DOTO tracker on {cat} category...")
        
        for seq in self.seqs:
            print(f"Processing sequence {seq}...")
            
            # Create sequence results directory
            seq_results_dir = os.path.join(self.results_dir, seq)
            mkdir_if_missing(seq_results_dir)
            
            # Open output file
            output_file = os.path.join(seq_results_dir, f"{cat}.txt")
            
            with open(output_file, 'w') as f:
                # Simulate processing each frame
                for frame_id in range(100):  # Simulate 100 frames
                    # In real implementation, load detections from KITTI dataset
                    # Here we generate random detections for demonstration
                    dets = self._generate_random_detections(frame_id)
                    info = np.random.random((len(dets), 1))  # Random confidence scores
                    
                    # Update tracker
                    tracks = self.tracker.update(dets, info)
                    
                    # Write results
                    for track in tracks:
                        bbox3d, track_id = track
                        # Write to file in KITTI format
                        line = f"{frame_id} {track_id} {cat} 0 0 0 0 0 0 0 {bbox3d[0]} {bbox3d[1]} {bbox3d[2]} {bbox3d[3]} {bbox3d[4]} {bbox3d[5]} {bbox3d[6]} 1.0\n"
                        f.write(line)
            
            print(f"Sequence {seq} completed.")
        
        print("All sequences processed.")
    
    def _generate_random_detections(self, frame_id):
        """Generate random detections for demonstration"""
        # Simulate a few detections per frame
        num_dets = np.random.randint(0, 5)
        dets = []
        
        for _ in range(num_dets):
            # Random 3D bounding box [x, y, z, theta, l, w, h]
            x = np.random.uniform(0, 100)
            y = np.random.uniform(-2, 2)
            z = np.random.uniform(0, 50)
            theta = np.random.uniform(-np.pi, np.pi)
            l = np.random.uniform(0.5, 2.0)
            w = np.random.uniform(0.5, 2.0)
            h = np.random.uniform(0.5, 2.0)
            
            dets.append([x, y, z, theta, l, w, h])
        
        return np.array(dets)


if __name__ == '__main__':
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Run DOTO Tracker on KITTI or nuScenes dataset')
    parser.add_argument('--dataset', type=str, default='kitti', choices=['kitti', 'nuscenes'],
                        help='Dataset to use (default: kitti)')
    args = parser.parse_args()
    
    # Create KTT instance
    ktt = KTT(dataset=args.dataset)
    
    # Run tracking on different categories
    print(f"Running DOTO tracker on {args.dataset} dataset...")
    for cat in ktt.categories:
        ktt.run(cat)
    
    print(f"DOTO tracking completed on {args.dataset} dataset.")