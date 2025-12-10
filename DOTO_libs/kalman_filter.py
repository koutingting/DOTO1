# Kalman Filter implementation for bounding box tracking

import numpy as np
from filterpy.kalman import KalmanFilter


class KalmanBoxTracker:
    """Kalman Filter tracker for bounding boxes"""
    
    def __init__(self, bbox3D, info):
        """
        Initialize Kalman Box Tracker
        
        Args:
            bbox3D: 3D bounding box [x, y, z, theta, l, w, h]
            info: Detection confidence information
        """
        self.kf = KalmanFilter(dim_x=11, dim_z=7)
        self.dt = 0.1
        
        # State transition matrix
        self.kf.F = np.eye(11)
        self.kf.F[:7, 7:] = self.dt * np.eye(7)
        
        # Measurement matrix
        self.kf.H = np.eye(7, 11)
        
        # Initialize state
        self.kf.x[:7] = bbox3D.reshape((7, 1))
        
        # Measurement noise covariance
        self.kf.R = np.diag([1.0, 1.0, 1.0, 0.1, 0.01, 0.01, 0.01])
        
        # Process noise covariance
        self.kf.Q = np.eye(11) * 0.1
        self.kf.Q[7:, 7:] *= 0.01
        
        # Initial covariance matrix
        self.kf.P = np.eye(11) * 10.0
        
    def predict(self):
        """Predict next state"""
        self.kf.predict()
        # Normalize theta
        self.kf.x[3] = self._normalize_angle(self.kf.x[3])
        return self.kf.x
    
    def update(self, bbox3D, info):
        """Update state with new measurement"""
        self.kf.update(bbox3D)
        # Normalize theta
        self.kf.x[3] = self._normalize_angle(self.kf.x[3])
        return self.kf.x
    
    def get_state(self):
        """Get current state"""
        return self.kf.x[:7].flatten()
    
    def _normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]"""
        return angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi))