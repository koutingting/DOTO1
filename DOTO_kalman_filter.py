# DOTO Kalman Filter with Noise Scale Adaptive (NSA) feature

import numpy as np
from filterpy.kalman import KalmanFilter

class DOTOKalmanFilter:
    """
    Noise Scale Adaptive Kalman Filter for 3D object tracking
    Based on DOTO-Tracker algorithm
    """
    
    def __init__(self, bbox3D, info):
        """
        Initialize the Kalman filter with 3D bounding box and detection confidence
        
        Args:
            bbox3D: 3D bounding box [x, y, z, theta, l, w, h]
            info: Detection confidence information
        """
        self.kf = KalmanFilter(dim_x=11, dim_z=7)
        self.dt = 0.1
        
        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 0, 0, 0, self.dt, 0, 0, 0],  # x
            [0, 1, 0, 0, 0, 0, 0, 0, self.dt, 0, 0],  # y
            [0, 0, 1, 0, 0, 0, 0, 0, 0, self.dt, 0],  # z
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, self.dt],  # theta
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],         # l
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],         # w
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],         # h
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],         # vx
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],         # vy
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],         # vz
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],         # w (angular velocity)
        ])
        
        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        ])
        
        # Initialize state vector [x,y,z,theta,l,w,h,vx,vy,vz,w]
        self.kf.x[:7] = bbox3D.reshape((7, 1))
        
        # Get confidence from info
        confidence = info[0] if len(info) > 0 else 0.5
        
        # Measurement noise covariance (NSA feature - adaptive to confidence)
        noise_scale = max(0.1, 1.0 - confidence) * 10.0
        self.kf.R = np.diag([noise_scale, noise_scale, noise_scale, 0.1, 0.01, 0.01, 0.01])
        
        # Process noise covariance
        self.kf.Q = np.eye(11) * 0.1
        self.kf.Q[7:, 7:] *= 0.01  # Lower noise for velocities
        
        # Initial covariance matrix
        self.kf.P[7:, 7:] *= 10.0  # Higher uncertainty for velocities
        
    def predict(self):
        """Predict next state"""
        self.kf.predict()
        # Normalize theta
        self.kf.x[3] = self._normalize_angle(self.kf.x[3])
        return self.kf.x
    
    def update(self, bbox3D, info):
        """Update state with new measurement"""
        # Get confidence from info
        confidence = info[0] if len(info) > 0 else 0.5
        
        # Update measurement noise based on confidence (NSA feature)
        noise_scale = max(0.1, 1.0 - confidence) * 10.0
        self.kf.R = np.diag([noise_scale, noise_scale, noise_scale, 0.1, 0.01, 0.01, 0.01])
        
        # Update with measurement
        self.kf.update(bbox3D)
        # Normalize theta
        self.kf.x[3] = self._normalize_angle(self.kf.x[3])
        return self.kf.x
    
    def get_state(self):
        """Get current state as 3D bounding box"""
        return self.kf.x[:7].flatten()
    
    def _normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]"""
        return angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi))