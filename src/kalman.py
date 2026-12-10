"""Lightweight NumPy 2D constant-velocity Kalman filters for ball and pitch smoothing."""

import numpy as np


class KalmanFilter2D:
    """Constant-velocity 2D Kalman filter with state [x, y, vx, vy]."""

    def __init__(
        self,
        init_x: float,
        init_y: float,
        process_noise: float = 4.0,
        measurement_noise: float = 9.0,
    ):
        self.x = np.array([init_x, init_y, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 100.0, 100.0]).astype(np.float64)
        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.Q = np.diag(
            [process_noise * 0.25, process_noise * 0.25, process_noise, process_noise]
        ).astype(np.float64)
        self.R = np.diag([measurement_noise, measurement_noise]).astype(np.float64)
        self._I = np.eye(4, dtype=np.float64)

    def shift_position(self, dx: float, dy: float):
        """Shift position state without disturbing pitch-relative velocity (for camera pan)."""
        self.x[0] += dx
        self.x[1] += dy

    def transform_3x3(self, M: np.ndarray):
        """Apply a 3x3 image-space camera transform M to position and linear part to velocity."""
        p = M @ np.array([self.x[0], self.x[1], 1.0], dtype=np.float64)
        w = p[2] if abs(p[2]) > 1e-8 else 1.0
        self.x[0] = p[0] / w
        self.x[1] = p[1] / w

        # Rotate/scale velocity vector by the 2x2 upper-left Jacobian (assuming weak perspective)
        A = M[:2, :2] / w
        v = A @ np.array([self.x[2], self.x[3]], dtype=np.float64)
        self.x[2] = v[0]
        self.x[3] = v[1]

    def predict(self, dt: float = 1.0, damping: float = 0.96) -> tuple[float, float]:
        """Advance state by dt frame steps and return predicted (x, y)."""
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        self.x = self.F @ self.x
        self.x[2] *= damping
        self.x[3] *= damping
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, meas_x: float, meas_y: float) -> tuple[float, float]:
        """Update state with observed (meas_x, meas_y) and return smoothed (x, y)."""
        z = np.array([meas_x, meas_y], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.P = (self._I - (K @ self.H)) @ self.P
        return float(self.x[0]), float(self.x[1])

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])
