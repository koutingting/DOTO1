# Tracking Model implementation

import numpy as np
from scipy.optimize import linear_sum_assignment
from .kalman_filter import KalmanBoxTracker


class AB3DMOT:
    """
    3D Multi-Object Tracker based on Kalman Filter
    """
    
    def __init__(self, max_age=2, min_hits=3):
        """
        Initialize 3D MOT tracker
        
        Args:
            max_age: Maximum number of frames to keep a track without updates
            min_hits: Minimum number of hits to start a new track
        """
        self.trackers = []
        self.max_age = max_age
        self.min_hits = min_hits
        self.track_count = 0
        
    def update(self, dets_all):
        """
        Update tracks with new detections
        
        Args:
            dets_all: List of detections [x, y, z, theta, l, w, h, score]
        """
        if len(dets_all) == 0:
            # No detections, update all trackers as missed
            for tracker in self.trackers:
                tracker.age += 1
            # Remove old tracks
            self.trackers = [t for t in self.trackers if t.age <= self.max_age]
            return []
        
        # Extract detections and confidence scores
        dets = dets_all[:, :7]
        scores = dets_all[:, 7:8]
        
        # Predict next state for all trackers
        for tracker in self.trackers:
            tracker.predict()
        
        # Data association
        matched, unmatched_dets, unmatched_tracks = self._associate_detections_to_trackers(dets, scores)
        
        # Update matched trackers
        for t, d in matched:
            self.trackers[t].update(dets[d], scores[d])
        
        # Create new tracks for unmatched detections
        for d in unmatched_dets:
            self._initiate_track(dets[d], scores[d])
        
        # Mark unmatched trackers as missed
        for t in unmatched_tracks:
            self.trackers[t].age += 1
        
        # Remove old tracks
        self.trackers = [t for t in self.trackers if t.age <= self.max_age]
        
        # Return active tracks
        ret = []
        for tracker in self.trackers:
            if tracker.hits >= self.min_hits:
                ret.append([*tracker.get_state(), tracker.track_id])
        
        return ret
    
    def _associate_detections_to_trackers(self, detections, scores):
        """
        Associate detections to trackers using multiple distance metrics
        """
        if len(self.trackers) == 0:
            return [], list(range(len(detections))), []
        
        # Initialize cost matrix
        cost_matrix = np.zeros((len(self.trackers), len(detections)), dtype=np.float32)
        
        # Calculate distance metrics
        for i, tracker in enumerate(self.trackers):
            for j, detection in enumerate(detections):
                # Simplified distance calculation
                dist = self._calculate_combined_distance(tracker, detection)
                cost_matrix[i, j] = dist
        
        # Hungarian algorithm for optimal matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Create matched pairs
        matched = []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 100:  # Threshold for valid matches
                matched.append((r, c))
        
        # Find unmatched tracks and detections
        unmatched_tracks = [i for i in range(len(self.trackers)) if i not in row_ind]
        unmatched_dets = [j for j in range(len(detections)) if j not in col_ind]
        
        return matched, unmatched_dets, unmatched_tracks
    
    def _calculate_combined_distance(self, tracker, detection):
        """Calculate combined distance metric"""
        # Simplified distance calculation
        return np.linalg.norm(tracker.get_state()[:3] - detection[:3])
    
    def _initiate_track(self, det, score):
        """Create a new track from detection"""
        self.track_count += 1
        tracker = EnhancedKalmanBoxTracker(det, score, self.track_count)
        self.trackers.append(tracker)


class EnhancedKalmanBoxTracker(KalmanBoxTracker):
    """Enhanced Kalman Filter tracker with age and hits counter"""
    
    def __init__(self, bbox3D, info, track_id):
        super().__init__(bbox3D, info)
        self.track_id = track_id
        self.hits = 1
        self.age = 0
    
    def update(self, bbox3D, info):
        """Update with new measurement"""
        super().update(bbox3D, info)
        self.hits += 1
        self.age = 0