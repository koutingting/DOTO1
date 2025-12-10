# DOTO-Tracker: Distance and Overlap based Tracking Optimization

import numpy as np
from scipy.optimize import linear_sum_assignment
from DOTO_kalman_filter import DOTOKalmanFilter

class DOTOTracker:
    """
    DOTO-Tracker implementation for 3D multi-object tracking
    Based on Distance and Overlap based Tracking Optimization
    """
    
    def __init__(self, max_age=10, min_hits=3):
        """
        Initialize DOTO tracker
        
        Args:
            max_age: Maximum number of frames to keep a track without updates
            min_hits: Minimum number of hits to start a new track
        """
        self.trackers = []
        self.max_age = max_age
        self.min_hits = min_hits
        self.track_count = 0
        
        # DOTO data association parameters
        self.weight_iou = 1.0
        self.weight_euclidean = 4.0
        self.weight_mahalanobis = 4.0
        
    def update(self, detections, info):
        """
        Update tracks with new detections
        
        Args:
            detections: List of 3D bounding boxes [N, 7]
            info: Detection confidence information [N, 1]
        """
        # Predict next state for all trackers
        for tracker in self.trackers:
            tracker.predict()
        
        # Data association
        matched, unmatched_detections, unmatched_trackers = self._doto_association(detections, info)
        
        # Update matched trackers
        for t, d in matched:
            self.trackers[t].update(detections[d], info[d])
        
        # Create new tracks for unmatched detections
        for d in unmatched_detections:
            self._initiate_track(detections[d], info[d])
        
        # Mark unmatched trackers as missed
        for t in unmatched_trackers:
            self.trackers[t].age += 1
        
        # Remove old tracks
        self.trackers = [t for t in self.trackers if t.age <= self.max_age]
        
        # Return active tracks
        return [(t.get_state(), t.track_id) for t in self.trackers if t.hits >= self.min_hits]
    
    def _doto_association(self, detections, info):
        """
        DOTO data association algorithm
        
        Args:
            detections: List of 3D bounding boxes
            info: Detection confidence information
        """
        if len(self.trackers) == 0:
            return [], list(range(len(detections))), []
        
        # Initialize cost matrix
        cost_matrix = np.zeros((len(self.trackers), len(detections)), dtype=np.float32)
        
        # Calculate distance metrics
        for i, tracker in enumerate(self.trackers):
            for j, detection in enumerate(detections):
                # BEV-IOU (simplified version)
                iou = self._calculate_bev_iou(tracker.get_state(), detection)
                
                # Euclidean distance between centers
                euclidean_dist = self._calculate_euclidean_distance(tracker.get_state(), detection)
                
                # Mahalanobis distance based on state uncertainty
                mahalanobis_dist = self._calculate_mahalanobis_distance(tracker, detection)
                
                # DOTO cost function: weighted combination
                cost_matrix[i, j] = (self.weight_euclidean * euclidean_dist + 
                                    self.weight_mahalanobis * mahalanobis_dist) / (self.weight_iou * iou + 1e-6)
        
        # Hungarian algorithm for optimal matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Create matched pairs and unmatched lists
        matched = []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 100:  # Threshold for valid matches
                matched.append((r, c))
        
        # Find unmatched tracks and detections
        unmatched_trackers = [i for i in range(len(self.trackers)) if i not in row_ind]
        unmatched_detections = [j for j in range(len(detections)) if j not in col_ind]
        
        return matched, unmatched_detections, unmatched_trackers
    
    def _calculate_bev_iou(self, track_box, det_box):
        """Calculate BEV-IOU between two 3D bounding boxes"""
        # Simplified BEV-IOU calculation (omits full implementation)
        return max(0.0, 1.0 - np.linalg.norm(track_box[:2] - det_box[:2]) / 10.0)
    
    def _calculate_euclidean_distance(self, track_box, det_box):
        """Calculate Euclidean distance between box centers"""
        return np.linalg.norm(track_box[:3] - det_box[:3])
    
    def _calculate_mahalanobis_distance(self, tracker, detection):
        """Calculate Mahalanobis distance between tracker state and detection"""
        # Simplified Mahalanobis distance calculation
        return np.linalg.norm(tracker.get_state()[:3] - detection[:3])
    
    def _initiate_track(self, bbox3D, info):
        """Create a new track from detection"""
        self.track_count += 1
        tracker = KalmanBoxTracker(bbox3D, info, self.track_count)
        self.trackers.append(tracker)


class KalmanBoxTracker:
    """Kalman Filter tracker for individual bounding boxes"""
    
    def __init__(self, bbox3D, info, track_id):
        self.kf = DOTOKalmanFilter(bbox3D, info)
        self.track_id = track_id
        self.hits = 1
        self.age = 0
    
    def predict(self):
        self.kf.predict()
        self.age += 1
    
    def update(self, bbox3D, info):
        self.kf.update(bbox3D, info)
        self.hits += 1
        self.age = 0
    
    def get_state(self):
        return self.kf.get_state()